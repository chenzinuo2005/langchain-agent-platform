"""检索链路：keyword / vector / hybrid 召回 + RRF/加权融合 + 父子块回填 + rerank + 后处理（只读 + hit_count 累计）。"""
import json
import logging

from fastapi import HTTPException
from sqlmodel import Session, select, update

from ...models import Dataset, DatasetDocument, DocumentSegment, KeywordIndex, Provider
from .embeddings import build_cache_embedding
from .keyword import bm25_score, extract_keywords
from .reranker import DEFAULT_RERANKER_MODEL, rerank
from .store import cosine_search

logger = logging.getLogger("app.rag.retriever")


def _minmax_norm(scores: dict[int, float]) -> dict[int, float]:
    lo = min(scores.values())
    hi = max(scores.values())
    if hi > lo:
        return {sid: (v - lo) / (hi - lo) for sid, v in scores.items()}
    return dict.fromkeys(scores, 1.0)


def _rrf_scores(
    vector_scores: dict[int, float],
    keyword_scores: dict[int, float],
    k: int = 60,
) -> dict[int, float]:
    """P0-4 RRF 融合：每路按分数降序取 rank（从 1 起），score = Σ 1/(k+rank)，并集返回。

    只依赖排名不依赖绝对分值，两路量纲/尺度差异不影响结果。
    """
    if not vector_scores and not keyword_scores:
        return {}
    fused: dict[int, float] = {}
    for scores in (vector_scores, keyword_scores):
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for rank, (sid, _score) in enumerate(ranked, start=1):
            fused[sid] = fused.get(sid, 0.0) + 1.0 / (k + rank)
    return fused


def _keyword_scores(
    session: Session,
    dataset: Dataset,
    query: str,
    top_k: int,
) -> dict[int, float]:
    """jieba → SQL 倒排命中段集合（join 段表 + enabled 过滤）→ 命中集内 BM25，返回 {segment_id: score}（限 top_k）。"""
    keywords = extract_keywords(query, top_k=20)
    if not keywords:
        return {}
    rows = session.exec(
        select(KeywordIndex.segment_id, KeywordIndex.keyword, KeywordIndex.tf)
        .join(DatasetDocument, DatasetDocument.id == KeywordIndex.document_id)
        .join(DocumentSegment, DocumentSegment.id == KeywordIndex.segment_id)
        .where(
            KeywordIndex.dataset_id == dataset.id,
            KeywordIndex.keyword.in_(keywords),
            DatasetDocument.enabled.is_(True),
            DocumentSegment.enabled.is_(True),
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
            DocumentSegment.enabled.is_(True),
        )
    ).all()
    result = cosine_search([row.embedding for row in rows], query_vector, top_k)
    return {rows[i].id: score for i, score in result}


def _hybrid_scores(
    vector_scores: dict[int, float],
    keyword_scores: dict[int, float],
    method: str = "rrf",
) -> dict[int, float]:
    """双路按 segment_id 并集融合。

    - method == "minmax"：min-max 归一化后 0.5/0.5 加权；
    - 其余（默认 rrf）：走 _rrf_scores 按排名融合，再 min-max 归一化到 [0,1]，
      与 score_threshold 语义对齐（RRF 原始分 ~1/(k+rank) 远低于默认阈值 0.3）；
    - 仅一路有结果时用该路原始分。
    """
    if not vector_scores and not keyword_scores:
        return {}
    if vector_scores and keyword_scores:
        if method == "minmax":
            vn = _minmax_norm(vector_scores)
            kn = _minmax_norm(keyword_scores)
            return {
                sid: 0.5 * vn.get(sid, 0.0) + 0.5 * kn.get(sid, 0.0)
                for sid in set(vn) | set(kn)
            }
        return _minmax_norm(_rrf_scores(vector_scores, keyword_scores))
    return {
        sid: (vector_scores[sid] if sid in vector_scores else keyword_scores[sid])
        for sid in set(vector_scores) | set(keyword_scores)
    }


def _apply_parent_backfill(session: Session, items: list[dict], cfg: dict) -> list[dict]:
    """P1-2 父块回填：先截 top_n → 按 parent_id 分组 → 组内命中 ≥ min_hits 的组
    用父块 content 替换（segment_id 保留组内最高分子段 id、chunk_index=组内最小 position、
    score=组内最高、source 追加 "+parent"）；父块 content 按 parent_id 集合一次拉取。"""
    pb = cfg.get("parent_backfill") or {}
    if not pb.get("enabled") or not items:
        return items
    try:
        min_hits = max(1, int(pb.get("min_hits") or 1))
        top_n = max(1, int(pb.get("top_n") or 30))
    except (TypeError, ValueError):
        min_hits, top_n = 2, 30
    ranked = sorted(items, key=lambda x: x["score"], reverse=True)
    top, rest = ranked[:top_n], ranked[top_n:]

    groups: dict[int, list[dict]] = {}
    kept: list[dict] = []
    for it in top:
        pid = it.get("parent_id")
        if pid:
            groups.setdefault(pid, []).append(it)
        else:
            kept.append(it)

    replace_ids = [pid for pid, its in groups.items() if len(its) >= min_hits]
    if not replace_ids:
        return ranked
    parents = {
        p.id: p.content
        for p in session.exec(
            select(DocumentSegment).where(
                DocumentSegment.id.in_(replace_ids), DocumentSegment.level == 0
            )
        ).all()
    }
    result = list(kept)
    for pid, its in groups.items():
        if pid not in parents:
            result.extend(its)   # 父块缺失（如已被删）→ 保留子段原样
            continue
        if len(its) < min_hits:
            result.extend(its)
            continue
        best = max(its, key=lambda x: x["score"])
        result.append(
            {
                "segment_id": best["segment_id"],
                "document_id": best["document_id"],
                "document_name": best["document_name"],
                "chunk_index": min(it["chunk_index"] for it in its),
                "content": parents[pid],
                "score": best["score"],
                "source": f"{best['source']}+parent",
                "parent_id": pid,
            }
        )
    return result + rest


def _rerank_items(query: str, items: list[dict], cfg: dict, top_k: int) -> list[dict]:
    """P1-3 rerank：enabled 时对前 rerank.top_n 条打分，keep=top_k 目标；
    reranker 加载失败等异常降级跳过（不阻塞检索）。"""
    rc = cfg.get("rerank") or {}
    if not rc.get("enabled") or not items:
        return items
    try:
        rr_top_n = max(1, int(rc.get("top_n") or 30))
    except (TypeError, ValueError):
        rr_top_n = 30
    # P1-2 模型名透传：新结构 model 键优先，旧结构 model_name 兜底，空值用默认模型
    model = rc.get("model") or rc.get("model_name") or DEFAULT_RERANKER_MODEL
    try:
        return rerank(query, items, top_n=rr_top_n, keep=top_k, model=model)
    except Exception as exc:
        logger.warning("rerank 不可用，已降级跳过：%s", exc)
        return items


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
    # economy 库建库默认检索配置为 hybrid：调用方未显式指定方法时不传 → 强制降级 keyword，
    # 避免默认配置下的直接检索 400；显式传 hybrid/vector 仍按现状报错
    if (
        search_method is None
        and dataset.indexing_technique == "economy"
        and method == "hybrid"
    ):
        method = "keyword"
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
    if threshold is not None:
        # P2 配置容错：字符串/非法阈值强转 float，转换失败视为未配置（不过滤），避免检索 500
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            threshold = None
    recall = max(2 * k, 1)   # 双路召回放大 top_k×2

    if method == "keyword":
        scores = _keyword_scores(session, dataset, query, recall)
    elif method == "vector":
        scores = _vector_scores(session, dataset, query, recall)
    else:
        # P0-4 融合方式：rrf（默认）| minmax
        fusion = cfg.get("fusion", "rrf")
        fusion = fusion if fusion == "minmax" else "rrf"
        scores = _hybrid_scores(
            _vector_scores(session, dataset, query, recall),
            _keyword_scores(session, dataset, query, recall),
            method=fusion,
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
        items.append(
            {
                "segment_id": seg.id,
                "document_id": seg.document_id,
                "document_name": name,
                "chunk_index": seg.position,
                "content": seg.content,
                "score": scores[seg.id],
                "source": method,
                "parent_id": seg.parent_id,
            }
        )
    # 顺序：融合 → 父块回填 → rerank → 阈值 → sort → top_k
    items = _apply_parent_backfill(session, items, cfg)
    items = _rerank_items(query, items, cfg, k)
    filtered = []
    for it in items:
        score = it["score"]
        if threshold is not None and score < threshold:
            continue
        filtered.append(it)
    filtered.sort(key=lambda x: x["score"], reverse=True)
    items = filtered[:k]
    for it in items:
        it.pop("parent_id", None)

    # hit_count 原子累计（独立短会话，避免把调用方会话中未提交的写操作一并提交；
    # 单条 UPDATE 参数化一次执行，替代读-改-写，避免并发检索互相覆盖）
    if items:
        try:
            with Session(bind=session.get_bind()) as count_session:
                count_session.execute(
                    update(DocumentSegment)
                    .where(DocumentSegment.id.in_([it["segment_id"] for it in items]))
                    .values(hit_count=DocumentSegment.hit_count + 1)
                )
                count_session.commit()
        except Exception as exc:
            # P1-3 命中统计失败绝不拖垮检索：仅记 warning，命中数丢几次可接受
            logger.warning("hit_count 累计失败，已忽略（不影响检索结果）：%s", exc)
    return items
