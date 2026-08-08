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


def _do_index(session: Session, dataset: Dataset, doc: DatasetDocument) -> int:
    cfg = _index_config(dataset)
    chunks = split_text(
        doc.content,
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"],
        separators=cfg["separators"],
    )
    if not chunks:
        raise RuntimeError("文档内容为空，无法切分")
    segments = []
    for i, text in enumerate(chunks):
        text = clean_text(text)
        if not text:
            continue
        segments.append(
            DocumentSegment(
                dataset_id=dataset.id,
                document_id=doc.id,
                index_node_id=str(uuid.uuid4()),
                doc_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                content=text,
                position=i,
                token_count=estimate_tokens(text),
            )
        )
    if not segments:
        raise RuntimeError("文档内容为空，无法切分")

    # 1. embedding 网络调用（事务外，失败则整文档失败；economy 库跳过）
    blobs = None
    if dataset.indexing_technique == "high_quality":
        blobs = _embed_chunks(session, dataset, segments)

    # 2. 原子替换：单事务 DELETE → INSERT segments → 关键词/embedding → commit
    session.exec(delete(DocumentSegment).where(DocumentSegment.document_id == doc.id))
    session.exec(delete(KeywordIndex).where(KeywordIndex.document_id == doc.id))
    session.add_all(segments)
    session.flush()
    for seg, blob in zip(segments, blobs or [None] * len(segments)):
        seg.embedding = blob
        index_segment_keywords(session, seg, dataset.id, doc.id)
    session.add(dataset)   # embedding_dim 可能已回填
    session.commit()
    return len(segments)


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


def preview_chunks(content: str, index_config: dict) -> list[dict]:
    """切分预览（不落库）：清洗 + 切分 + 每段 position/token_count 估算。"""
    cfg = index_config or {}
    chunks = split_text(
        content,
        chunk_size=int(cfg.get("chunk_size", 600)),
        chunk_overlap=int(cfg.get("chunk_overlap", 60)),
        separators=cfg.get("separators"),
    )
    result = []
    for i, text in enumerate(chunks):
        text = clean_text(text)
        if not text:
            continue
        result.append({"index": i + 1, "content": text, "tokens": estimate_tokens(text)})
    return result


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
