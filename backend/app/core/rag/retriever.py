"""检索链路：keyword / vector / hybrid 召回 + 加权融合 + 后处理（只读 + hit_count 累计）。"""
import json

from fastapi import HTTPException
from sqlmodel import Session, select

from ...models import Dataset, DatasetDocument, DocumentSegment, KeywordIndex, Provider
from .embeddings import build_cache_embedding
from .keyword import bm25_score, extract_keywords
from .store import cosine_search

DEFAULT_RETRIEVE_CONFIG = {
    "search_method": "hybrid",
    "top_k": 5,
    "score_threshold": 0.3,
    "rerank": {"enabled": False, "provider_id": None, "model_name": None},
}


def _minmax_norm(scores: dict[int, float]) -> dict[int, float]:
    lo = min(scores.values())
    hi = max(scores.values())
    if hi > lo:
        return {sid: (v - lo) / (hi - lo) for sid, v in scores.items()}
    return dict.fromkeys(scores, 1.0)


def _keyword_scores(
    session: Session,
    dataset: Dataset,
    query: str,
    top_k: int,
) -> dict[int, float]:
    """jieba → SQL 倒排命中段集合 → 命中集内 BM25，返回 {segment_id: score}（限 top_k）。"""
    keywords = extract_keywords(query, top_k=20)
    if not keywords:
        return {}
    rows = session.exec(
        select(KeywordIndex.segment_id, KeywordIndex.keyword, KeywordIndex.tf)
        .join(DatasetDocument, DatasetDocument.id == KeywordIndex.document_id)
        .where(
            KeywordIndex.dataset_id == dataset.id,
            KeywordIndex.keyword.in_(keywords),
            DatasetDocument.enabled.is_(True),
        )
    ).all()
    if not rows:
        return {}
    seg_keywords: dict[int, dict[str, int]] = {}
    for row in rows:
        seg_keywords.setdefault(row.segment_id, {})[row.keyword] = row.tf
    seg_len = {
        row.id: row.token_count
        for row in session.exec(
            select(DocumentSegment.id, DocumentSegment.token_count).where(
                DocumentSegment.id.in_(list(seg_keywords))
            )
        ).all()
    }
    hits = [
        {"segment_id": sid, "keywords": kwd, "token_count": seg_len.get(sid, 0)}
        for sid, kwd in seg_keywords.items()
    ]
    scores = bm25_score(keywords, hits)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return dict(ranked)


def _vector_scores(
    session: Session,
    dataset: Dataset,
    query: str,
    top_k: int,
) -> dict[int, float]:
    """embed_query → numpy 余弦全表扫描，返回 {segment_id: score}（限 top_k）。"""
    if dataset.embedding_dim <= 0:
        raise HTTPException(
            status_code=400,
            detail="该知识库尚未建立向量索引，请先上传文档并完成索引",
        )
    provider = session.get(Provider, dataset.provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    model_name = dataset.embedding_model or provider.model_name
    cache = build_cache_embedding(provider.base_url, provider.api_key, model_name)
    query_vector = cache.embed_query(query)
    if len(query_vector) != dataset.embedding_dim:
        raise HTTPException(
            status_code=400,
            detail=f"embedding 维度不一致（库 {dataset.embedding_dim} vs 模型 {len(query_vector)}），请重建索引",
        )
    rows = session.exec(
        select(DocumentSegment.id, DocumentSegment.embedding)
        .join(DatasetDocument, DatasetDocument.id == DocumentSegment.document_id)
        .where(
            DocumentSegment.dataset_id == dataset.id,
            DocumentSegment.embedding.is_not(None),
            DatasetDocument.enabled.is_(True),
        )
    ).all()
    result = cosine_search([row.embedding for row in rows], query_vector, top_k)
    return {rows[i].id: score for i, score in result}


def _hybrid_scores(
    vector_scores: dict[int, float],
    keyword_scores: dict[int, float],
) -> dict[int, float]:
    """双路按 segment_id 并集；均有结果时 min-max 归一化后 0.5/0.5 加权融合；
    仅一路有结果时用该路原始分。"""
    if not vector_scores and not keyword_scores:
        return {}
    if vector_scores and keyword_scores:
        vn = _minmax_norm(vector_scores)
        kn = _minmax_norm(keyword_scores)
        return {
            sid: 0.5 * vn.get(sid, 0.0) + 0.5 * kn.get(sid, 0.0)
            for sid in set(vn) | set(kn)
        }
    return {
        sid: (vector_scores[sid] if sid in vector_scores else keyword_scores[sid])
        for sid in set(vector_scores) | set(keyword_scores)
    }


def retrieve(
    session: Session,
    dataset: Dataset,
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    search_method: str | None = None,
) -> list[dict]:
    """检索入口。search_method 缺省用 dataset.retrieve_config；score_threshold=None 用配置值。

    返回 [{segment_id, document_id, document_name, chunk_index, content, score, source}]，
    按 score 降序、限 top_k（默认 5）；阈值过滤（None 不过滤）。
    """
    cfg = json.loads(dataset.retrieve_config or "{}")
    method = search_method or cfg.get("search_method") or "hybrid"
    if method not in ("keyword", "vector", "hybrid"):
        raise HTTPException(
            status_code=400,
            detail=f"未知检索方式「{method}」，可选 keyword / vector / hybrid",
        )
    if method in ("vector", "hybrid") and dataset.indexing_technique != "high_quality":
        raise HTTPException(
            status_code=400,
            detail="economy 库仅支持 keyword 检索，如需向量检索请重建为 high_quality",
        )
    try:
        k = int(top_k if top_k else cfg.get("top_k") or 5)
    except (TypeError, ValueError):
        k = 5
    k = max(1, k)   # 负数/0 收敛到 1，防非法值
    threshold = cfg.get("score_threshold") if score_threshold is None else score_threshold
    recall = max(2 * k, 1)   # 双路召回放大 top_k×2

    if method == "keyword":
        scores = _keyword_scores(session, dataset, query, recall)
    elif method == "vector":
        scores = _vector_scores(session, dataset, query, recall)
    else:
        scores = _hybrid_scores(
            _vector_scores(session, dataset, query, recall),
            _keyword_scores(session, dataset, query, recall),
        )
    if not scores:
        return []

    rows = session.exec(
        select(DocumentSegment, DatasetDocument.name)
        .join(DatasetDocument, DatasetDocument.id == DocumentSegment.document_id)
        .where(DocumentSegment.id.in_(list(scores.keys())))
    ).all()
    items = []
    for seg, name in rows:
        score = scores[seg.id]
        if threshold is not None and score < threshold:
            continue
        items.append(
            {
                "segment_id": seg.id,
                "document_id": seg.document_id,
                "document_name": name,
                "chunk_index": seg.position,
                "content": seg.content,
                "score": score,
                "source": method,
            }
        )
    items.sort(key=lambda x: x["score"], reverse=True)
    items = items[:k]

    # hit_count 累计（独立短会话，避免把调用方会话中未提交的写操作一并提交）
    if items:
        with Session(bind=session.get_bind()) as count_session:
            segs = count_session.exec(
                select(DocumentSegment).where(
                    DocumentSegment.id.in_([it["segment_id"] for it in items])
                )
            ).all()
            for seg in segs:
                seg.hit_count += 1
            count_session.commit()
    return items
