"""文档索引流水线：清洗 → 切分 → embedding/关键词 → 原子替换入库（同步函数，Session 由调用方管理）。"""
import hashlib
import json
import logging
import uuid

from sqlmodel import Session, delete, func, select

from ..exc import exc_message
from ...models import Dataset, DatasetDocument, DocumentSegment, KeywordIndex, Provider
from .embeddings import build_cache_embedding
from .keyword import index_segment_keywords
from .splitter import split_text
from .store import vectorize

logger = logging.getLogger("app.rag.indexer")

EMBEDDING_BATCH = 32
TOKEN_PER_CHAR = 1.3
ERROR_MAX_LEN = 500
LEADING_SYMBOLS = " \t#*+->·•‣–—　"


def clean_text(text: str) -> str:
    """去首尾空白与行首符号。"""
    text = "\n".join(line.lstrip(LEADING_SYMBOLS) for line in (text or "").split("\n"))
    return text.strip()


def estimate_tokens(text: str) -> int:
    return int(round(len(text) * TOKEN_PER_CHAR))


def _index_config(dataset: Dataset) -> dict:
    cfg = json.loads(dataset.index_config or "{}")
    return {
        "chunk_size": int(cfg.get("chunk_size", 600)),
        "chunk_overlap": int(cfg.get("chunk_overlap", 60)),
        "separators": cfg.get("separators"),
    }


def _parent_chunk_config(dataset: Dataset) -> dict:
    """P1-2 父块配置：index_config.parent_chunk（默认关闭，保证既有行为不变）。"""
    cfg = (json.loads(dataset.index_config or "{}").get("parent_chunk") or {})
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "chunk_size": int(cfg.get("chunk_size", 1200)),
        "separators": cfg.get("separators") or ["\n\n", "\n"],
    }


def _embed_chunks(
    session: Session,
    dataset: Dataset,
    segments: list[DocumentSegment],
) -> list[bytes]:
    """批量调 embedding（批 32），返回归一化 BLOB 列表。网络调用在写事务外执行。"""
    provider = session.get(Provider, dataset.provider_id)
    if not provider:
        raise RuntimeError(f"provider 不存在（id={dataset.provider_id}）")
    model_name = dataset.embedding_model or provider.model_name
    cache = build_cache_embedding(provider.base_url, provider.api_key, model_name)
    blobs: list[bytes] = []
    dim = 0
    for i in range(0, len(segments), EMBEDDING_BATCH):
        batch = segments[i : i + EMBEDDING_BATCH]
        try:
            vecs = cache.embed_documents([s.content for s in batch])
        except Exception as exc:
            raise RuntimeError(f"embedding 调用失败：{exc_message(exc)}") from exc
        if not vecs:
            raise RuntimeError("embedding 返回空结果，请检查 embedding 服务配置")
        if not dim:
            dim = len(vecs[0])
        if dataset.embedding_dim and dataset.embedding_dim != dim:
            raise RuntimeError(
                f"embedding 维度不一致（库 {dataset.embedding_dim} vs 模型 {dim}），请重建全库索引"
            )
        try:
            blobs.extend(vectorize(vecs, dim))
        except ValueError as exc:
            raise RuntimeError(
                f"embedding 维度校验失败：{exc_message(exc)}"
                f"（库维度 {dataset.embedding_dim or '未设置'}，模型维度 {dim}）"
            ) from exc
    if dim:
        dataset.embedding_dim = dim   # 首建后回填（随事务提交）
    return blobs


def _split_doc_segments(
    session: Session,
    doc: DatasetDocument,
    cfg: dict,
    parent_cfg: dict,
) -> tuple[list[DocumentSegment], int]:
    """切分文档为 segment 行。返回 (全部行[父块在前], 子块数)。

    - parent_chunk 关闭：单层，全部段 level=1、parent_id=None（与现有一致）；
    - parent_chunk 开启：两级切分——父块按父级 chunk_size/overlap=0/段落级 separators 切，
      每父块内再按库级配置切子块（父块无有效内容则整体跳过）。
      父块行 level=0、embedding NULL、不写关键词、doc_hash 照算、position=父块序号；
      子块行 level=1、parent_id=父块行 id、position=全局序号。
    """
    rows: list[DocumentSegment] = []
    if not parent_cfg["enabled"]:
        chunks = split_text(
            doc.content,
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
            separators=cfg["separators"],
        )
        for i, text in enumerate(chunks):
            text = clean_text(text)
            if not text:
                continue
            rows.append(
                DocumentSegment(
                    dataset_id=doc.dataset_id,
                    document_id=doc.id,
                    index_node_id=str(uuid.uuid4()),
                    doc_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    content=text,
                    position=i,
                    token_count=estimate_tokens(text),
                    level=1,
                    parent_id=None,
                )
            )
        return rows, len(rows)

    # 父块 → 子块两级切分；父块无有效子块则整块跳过
    pairs: list[tuple[str, list[str]]] = []
    parent_chunks = split_text(
        doc.content,
        chunk_size=parent_cfg["chunk_size"],
        chunk_overlap=0,
        separators=parent_cfg["separators"],
    )
    for ptext in parent_chunks:
        ptext = clean_text(ptext)
        if not ptext:
            continue
        children = [
            c for c in (clean_text(c) for c in split_text(
                ptext,
                chunk_size=cfg["chunk_size"],
                chunk_overlap=cfg["chunk_overlap"],
                separators=cfg["separators"],
            )) if c
        ]
        if not children:
            continue
        pairs.append((ptext, children))
    if not pairs:
        return [], 0

    parents = [
        DocumentSegment(
            dataset_id=doc.dataset_id,
            document_id=doc.id,
            index_node_id=str(uuid.uuid4()),
            doc_hash=hashlib.sha256(ptext.encode("utf-8")).hexdigest(),
            content=ptext,
            position=pi,
            token_count=estimate_tokens(ptext),
            level=0,
            parent_id=None,
        )
        for pi, (ptext, _) in enumerate(pairs)
    ]
    session.add_all(parents)
    session.flush()   # 先取父块 id，子块才能挂 parent_id
    rows.extend(parents)
    child_count = 0
    for parent, (_, children) in zip(parents, pairs):
        for ctext in children:
            rows.append(
                DocumentSegment(
                    dataset_id=doc.dataset_id,
                    document_id=doc.id,
                    index_node_id=str(uuid.uuid4()),
                    doc_hash=hashlib.sha256(ctext.encode("utf-8")).hexdigest(),
                    content=ctext,
                    position=child_count,
                    token_count=estimate_tokens(ctext),
                    level=1,
                    parent_id=parent.id,
                )
            )
            child_count += 1
    return rows, child_count


def _do_index(session: Session, dataset: Dataset, doc: DatasetDocument) -> int:
    cfg = _index_config(dataset)
    parent_cfg = _parent_chunk_config(dataset)
    # 先清旧数据（同一事务内，失败回滚可恢复旧索引），再切分新行
    session.exec(delete(DocumentSegment).where(DocumentSegment.document_id == doc.id))
    session.exec(delete(KeywordIndex).where(KeywordIndex.document_id == doc.id))
    session.flush()
    rows, child_count = _split_doc_segments(session, doc, cfg, parent_cfg)
    if not rows:
        raise RuntimeError("文档内容为空，无法切分")

    # 1. embedding 网络调用（事务外，失败则整文档失败；economy 库跳过；父块不参与）
    blobs = None
    if dataset.indexing_technique == "high_quality":
        children = [s for s in rows if s.level == 1]
        if children:
            blobs = _embed_chunks(session, dataset, children)

    # 2. 原子替换：INSERT segments → 关键词/embedding → commit
    session.add_all(rows)
    session.flush()
    child_rows = [s for s in rows if s.level == 1]
    blob_by_id = dict(zip((s.id for s in child_rows), blobs or [None] * len(child_rows)))
    for seg in child_rows:
        seg.embedding = blob_by_id.get(seg.id)
        index_segment_keywords(session, seg, dataset.id, doc.id)
    session.add(dataset)   # embedding_dim 可能已回填
    session.commit()
    return child_count


def index_document(session: Session, dataset: Dataset, doc: DatasetDocument) -> None:
    """索引单文档（同步）。异常时回滚并置 doc.status=failed + 可读 error，随后聚合库统计。"""
    try:
        count = _do_index(session, dataset, doc)
    except Exception as exc:
        session.rollback()
        try:
            fresh = session.get(DatasetDocument, doc.id)
            if fresh:
                fresh.status = "failed"
                fresh.error = str(exc)[:ERROR_MAX_LEN]
                session.add(fresh)
                session.commit()
        except Exception:
            logger.exception("标记文档失败状态出错 doc_id=%s", doc.id)
        refresh_dataset_stats(session, dataset.id)
        return
    doc.status = "ready"
    doc.error = ""
    doc.chunk_count = count
    session.add(doc)
    refresh_dataset_stats(session, dataset.id)


def preview_chunks(content: str, index_config: dict) -> list[dict] | dict:
    """切分预览（不落库）：清洗 + 切分 + 每段 position/token_count 估算。

    - parent_chunk 未启用：返回子块列表（旧形状，字节兼容）；
    - parent_chunk 启用：返回 {"chunks": 子块(含 index/content/tokens), "parents": 父块(含 index/content/tokens)}
      两级结构，切分参数与 _split_doc_segments 对齐（父块 chunk_size/overlap=0/父级 separators，
      父块无有效子块则整块跳过）。
    """
    cfg = index_config or {}
    parent_cfg = cfg.get("parent_chunk") or {}
    chunk_size = int(cfg.get("chunk_size", 600))
    chunk_overlap = int(cfg.get("chunk_overlap", 60))
    separators = cfg.get("separators")

    if not parent_cfg.get("enabled"):
        chunks = split_text(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        )
        result = []
        for i, text in enumerate(chunks):
            text = clean_text(text)
            if not text:
                continue
            result.append({"index": i + 1, "content": text, "tokens": estimate_tokens(text)})
        return result

    # 两级切分：父块 → 子块（与 _split_doc_segments 的父块配置一致）
    parent_size = int(parent_cfg.get("chunk_size", 1200))
    parent_separators = parent_cfg.get("separators") or ["\n\n", "\n"]
    parents: list[dict] = []
    children: list[dict] = []
    parent_index = 0
    child_index = 0
    for ptext in split_text(
        content,
        chunk_size=parent_size,
        chunk_overlap=0,
        separators=parent_separators,
    ):
        ptext = clean_text(ptext)
        if not ptext:
            continue
        sub: list[dict] = []
        for ctext in split_text(
            ptext,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        ):
            ctext = clean_text(ctext)
            if not ctext:
                continue
            child_index += 1
            sub.append({"index": child_index, "content": ctext, "tokens": estimate_tokens(ctext)})
        if not sub:
            continue   # 父块无有效子块 → 整体跳过（与索引路径一致）
        parent_index += 1
        parents.append({"index": parent_index, "content": ptext, "tokens": estimate_tokens(ptext)})
        children.extend(sub)
    return {"chunks": children, "parents": parents}


def refresh_dataset_stats(session: Session, dataset_id: int) -> None:
    """重算库级聚合：doc_count（全部文档）/ segment_count / status，并提交。"""
    dataset = session.get(Dataset, dataset_id)
    if not dataset:
        return
    docs = session.exec(
        select(DatasetDocument).where(DatasetDocument.dataset_id == dataset_id)
    ).all()
    segment_count = session.exec(
        select(func.count(DocumentSegment.id)).where(DocumentSegment.dataset_id == dataset_id)
    ).one()
    if any(d.status == "failed" for d in docs):
        status = "failed"
    elif any(d.status in ("indexing", "pending") for d in docs):
        status = "indexing"
    elif segment_count > 0:
        status = "ready"
    else:
        status = "none"
    dataset.doc_count = len(docs)
    dataset.segment_count = segment_count
    dataset.status = status
    session.add(dataset)
    session.commit()
