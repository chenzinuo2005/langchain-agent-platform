import asyncio
import json
import os
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlmodel import Session, delete, func, select

from ..core.exc import exc_message
from ..core.rag.indexer import index_document, preview_chunks, refresh_dataset_stats
from ..core.rag.retriever import retrieve as rag_retrieve
from ..db import engine, get_session
from ..models import Dataset, DatasetDocument, DocumentSegment, KeywordIndex, Provider, Tool
from ..schemas import (
    DatasetCreate,
    DatasetDocumentOut,
    DatasetDocumentTextCreate,
    DatasetDocumentUpdate,
    DatasetOut,
    DatasetUpdate,
    PreviewRequest,
    RetrieveOut,
    RetrieveRequest,
    SegmentHit,
    SegmentListItem,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# 文件存储根目录：默认 backend/data；Docker 部署用 RAG_FILES_DIR 指向挂载卷（/app/data）
DATA_DIR = Path(os.environ.get("RAG_FILES_DIR") or (Path(__file__).resolve().parents[2] / "data"))

MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 20MB
MAX_TEXT_BYTES = 100 * 1024           # 100KB
UPLOAD_CHUNK_BYTES = 1024 * 1024      # 分块读缓冲（1MB）
ALLOWED_EXTS = {".txt", ".md"}

DEFAULT_INDEX_CONFIG = {
    "chunk_size": 600,
    "chunk_overlap": 60,
    "separators": ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""],
}
DEFAULT_RETRIEVE_CONFIG = {
    "search_method": "hybrid",
    "top_k": 5,
    "score_threshold": 0.3,
    "rerank": {"enabled": False, "provider_id": None, "model_name": None},
}


def _get_provider(session: Session, provider_id: int) -> Provider:
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    return provider


def _merge_config(current: dict, incoming: dict | None) -> dict:
    merged = dict(current or {})
    if incoming:
        merged.update(incoming)
    return merged


def _referencing_tools_map(tools: list) -> dict[int, list[dict]]:
    """一次扫全量 Tool，内存聚合 {dataset_id: [tool 引用]}。非数字/非法 dataset_id 防御性跳过。"""
    refs: dict[int, list[dict]] = {}
    for t in tools:
        try:
            cfg = json.loads(t.config_json or "{}")
        except json.JSONDecodeError:
            continue
        did = cfg.get("dataset_id")
        if did is None:
            continue
        if isinstance(did, int):
            target = did
        elif isinstance(did, str) and did.isdigit():
            target = int(did)
        else:
            continue   # 畸形 config 不拖垮列表页
        refs.setdefault(target, []).append({"id": t.id, "name": t.name})
    return refs


def _referencing_tools(session: Session, dataset_id: int) -> list[dict]:
    return _referencing_tools_map(session.exec(select(Tool)).all()).get(dataset_id, [])


def _dataset_out(row: Dataset) -> dict:
    return DatasetOut(
        id=row.id,
        name=row.name,
        description=row.description,
        indexing_technique=row.indexing_technique,
        provider_id=row.provider_id,
        embedding_model=row.embedding_model,
        embedding_dim=row.embedding_dim,
        index_config=json.loads(row.index_config or "{}"),
        retrieve_config=json.loads(row.retrieve_config or "{}"),
        status=row.status,
        doc_count=row.doc_count,
        segment_count=row.segment_count,
        created_at=row.created_at,
    ).model_dump()


def _doc_out(row: DatasetDocument) -> dict:
    return DatasetDocumentOut(
        id=row.id,
        dataset_id=row.dataset_id,
        name=row.name,
        source_type=row.source_type,
        status=row.status,
        error=row.error,
        enabled=row.enabled,
        chunk_count=row.chunk_count,
        size_bytes=row.size_bytes,
        created_at=row.created_at,
    ).model_dump()


# 进程内按 dataset_id 串行化索引重建（dict 由单事件循环访问，无需额外锁保护）
_dataset_locks: dict[int, asyncio.Lock] = {}


def _lock_for(dataset_id: int) -> asyncio.Lock:
    lock = _dataset_locks.get(dataset_id)
    if lock is None:
        lock = asyncio.Lock()
        _dataset_locks[dataset_id] = lock
    return lock


def _run_index(dataset_id: int, doc_id: int) -> None:
    """独立 Session 内同步索引单文档（供 asyncio.to_thread 调用）。"""
    with Session(engine) as session:
        dataset = session.get(Dataset, dataset_id)
        doc = session.get(DatasetDocument, doc_id)
        if not dataset or not doc:
            return
        index_document(session, dataset, doc)


def _run_index_docs(dataset_id: int, doc_ids: list[int]) -> None:
    """独立 Session 内顺序重建多个文档。"""
    with Session(engine) as session:
        dataset = session.get(Dataset, dataset_id)
        if not dataset:
            return
        for doc_id in doc_ids:
            doc = session.get(DatasetDocument, doc_id)
            if doc:
                index_document(session, dataset, doc)


@router.get("")
def list_datasets(session: Session = Depends(get_session)):
    tools_map = _referencing_tools_map(session.exec(select(Tool)).all())
    result = []
    for row in session.exec(select(Dataset)).all():
        item = _dataset_out(row)
        item["tools"] = tools_map.get(row.id, [])
        result.append(item)
    return result


@router.post("")
def create_dataset(body: DatasetCreate, session: Session = Depends(get_session)):
    _get_provider(session, body.provider_id)
    if body.indexing_technique == "high_quality":
        provider = _get_provider(session, body.provider_id)
        if not provider.enabled:
            raise HTTPException(
                status_code=400,
                detail=f"provider「{provider.name}」已禁用，请先启用",
            )
    dataset = Dataset(
        name=body.name,
        description=body.description,
        indexing_technique=body.indexing_technique,
        provider_id=body.provider_id,
        embedding_model=body.embedding_model,
        index_config=json.dumps(
            _merge_config(DEFAULT_INDEX_CONFIG, body.index_config), ensure_ascii=False
        ),
        retrieve_config=json.dumps(
            _merge_config(DEFAULT_RETRIEVE_CONFIG, body.retrieve_config), ensure_ascii=False
        ),
        status="none",
    )
    session.add(dataset)
    session.commit()
    session.refresh(dataset)
    return _dataset_out(dataset)


@router.get("/{dataset_id}")
def get_dataset(dataset_id: int, session: Session = Depends(get_session)):
    dataset = session.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="dataset not found")
    item = _dataset_out(dataset)
    item["tools"] = _referencing_tools(session, dataset_id)
    return item


@router.patch("/{dataset_id}")
async def update_dataset(
    dataset_id: int, body: DatasetUpdate, session: Session = Depends(get_session)
):
    async with _lock_for(dataset_id):
        dataset = session.get(Dataset, dataset_id)
        if not dataset:
            raise HTTPException(status_code=404, detail="dataset not found")
        data = body.model_dump(exclude_unset=True)
        if "provider_id" in data or "indexing_technique" in data:
            technique = data.get("indexing_technique", dataset.indexing_technique)
            provider = _get_provider(session, data.get("provider_id", dataset.provider_id))
            if technique == "high_quality" and not provider.enabled:
                raise HTTPException(
                    status_code=400,
                    detail=f"provider「{provider.name}」已禁用，请先启用",
                )
        rebuild_hint = False
        if "index_config" in data:
            data["index_config"] = json.dumps(
                _merge_config(json.loads(dataset.index_config or "{}"), data["index_config"]),
                ensure_ascii=False,
            )
            rebuild_hint = True   # 切分配置只落库，不触发现存数据重建
        if "retrieve_config" in data:
            data["retrieve_config"] = json.dumps(
                _merge_config(json.loads(dataset.retrieve_config or "{}"), data["retrieve_config"]),
                ensure_ascii=False,
            )
        for field, value in data.items():
            setattr(dataset, field, value)
        session.add(dataset)
        session.commit()
        session.refresh(dataset)
        item = _dataset_out(dataset)
        item["tools"] = _referencing_tools(session, dataset_id)
        if rebuild_hint:
            item["detail"] = "index_config 已更新；已有文档需在文档管理中重建索引后生效"
        return item


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: int, session: Session = Depends(get_session)):
    async with _lock_for(dataset_id):
        dataset = session.get(Dataset, dataset_id)
        if not dataset:
            raise HTTPException(status_code=404, detail="dataset not found")
        refs = _referencing_tools(session, dataset_id)
        if refs:
            names = "、".join(r["name"] for r in refs[:5])
            raise HTTPException(
                status_code=400,
                detail=f"dataset 正被 Tool「{names}」使用，请先解绑或删除对应 Tool",
            )
        # 子表用批量删除：新库 FK CASCADE 与旧库显式删除都覆盖，且不产生 ORM 行数确认告警
        session.exec(delete(KeywordIndex).where(KeywordIndex.dataset_id == dataset_id))
        session.exec(delete(DocumentSegment).where(DocumentSegment.dataset_id == dataset_id))
        session.exec(delete(DatasetDocument).where(DatasetDocument.dataset_id == dataset_id))
        session.delete(dataset)
        session.commit()
        files_dir = DATA_DIR / "files" / str(dataset_id)
        if files_dir.is_dir():
            shutil.rmtree(files_dir, ignore_errors=True)
        return {"ok": True}


@router.get("/{dataset_id}/documents")
def list_documents(
    dataset_id: int,
    status: str | None = None,
    enabled: bool | None = None,
    session: Session = Depends(get_session),
):
    """文档列表。MVP 不做分页，全量返回（后续如需分页，加 page/page_size query 参数即可）。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    stmt = select(DatasetDocument).where(DatasetDocument.dataset_id == dataset_id)
    if status is not None:
        stmt = stmt.where(DatasetDocument.status == status)
    if enabled is not None:
        stmt = stmt.where(DatasetDocument.enabled == enabled)
    return [_doc_out(d) for d in session.exec(stmt.order_by(DatasetDocument.id)).all()]


@router.post("/{dataset_id}/documents/upload")
async def upload_document(
    dataset_id: int,
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    """multipart 上传 txt/md（≤20MB）。分块读限流 → 先写盘成功再入库 commit → 同步触发索引。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    filename = Path(file.filename or "").name or "unnamed"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"仅支持 txt/md 文件，收到「{ext or '(无扩展名)'}」",
        )
    # 分块读（1MB），累计计数，超限即 413 并停止，不整文件读入内存
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="文件超过 20MB 大小限制")
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"文件读取失败：{exc_message(exc)}")
    raw = b"".join(chunks)
    # 编码回退：先 utf-8 strict，失败再 gbk（replace 兜底）
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("gbk", errors="replace")

    doc = DatasetDocument(
        dataset_id=dataset_id,
        name=filename,
        source_type="upload",
        content=content,
        status="pending",
        size_bytes=total,
    )
    session.add(doc)
    session.flush()   # 先取 doc.id 用于文件名（行尚未提交）
    files_dir = DATA_DIR / "files" / str(dataset_id)
    files_dir.mkdir(parents=True, exist_ok=True)
    path = files_dir / f"{doc.id}_{filename}"
    try:
        path.write_bytes(raw)
        session.commit()
    except Exception as exc:
        session.rollback()
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"文件保存失败：{exc_message(exc)}")
    session.refresh(doc)
    async with _lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc.id)
    session.refresh(doc)
    return _doc_out(doc)


@router.post("/{dataset_id}/documents/text")
async def create_text_document(
    dataset_id: int,
    body: DatasetDocumentTextCreate,
    session: Session = Depends(get_session),
):
    """JSON 文本创建（content ≤100KB），source_type=text，不落磁盘文件，落库后同步触发索引。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    size_bytes = len(body.content.encode("utf-8"))
    if size_bytes > MAX_TEXT_BYTES:
        raise HTTPException(status_code=400, detail="文本内容超过 100KB 限制")
    doc = DatasetDocument(
        dataset_id=dataset_id,
        name=body.name or f"text_{uuid.uuid4().hex[:8]}.txt",
        source_type="text",
        content=body.content,
        status="pending",
        size_bytes=size_bytes,
    )
    session.add(doc)
    session.commit()
    session.refresh(doc)
    async with _lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc.id)
    session.refresh(doc)
    return _doc_out(doc)


@router.get("/{dataset_id}/documents/{doc_id}")
def get_document(dataset_id: int, doc_id: int, session: Session = Depends(get_session)):
    doc = session.get(DatasetDocument, doc_id)
    if not doc or doc.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="document not found")
    item = _doc_out(doc)
    item["content"] = doc.content   # 详情回传全文（编辑/预览用）
    return item


@router.patch("/{dataset_id}/documents/{doc_id}")
def update_document(
    dataset_id: int,
    doc_id: int,
    body: DatasetDocumentUpdate,
    session: Session = Depends(get_session),
):
    doc = session.get(DatasetDocument, doc_id)
    if not doc or doc.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="document not found")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(doc, field, value)
    session.add(doc)
    session.commit()
    session.refresh(doc)
    return _doc_out(doc)


@router.delete("/{dataset_id}/documents/{doc_id}")
async def delete_document(
    dataset_id: int, doc_id: int, session: Session = Depends(get_session)
):
    async with _lock_for(dataset_id):
        doc = session.get(DatasetDocument, doc_id)
        if not doc or doc.dataset_id != dataset_id:
            raise HTTPException(status_code=404, detail="document not found")
        source_type = doc.source_type
        session.exec(delete(KeywordIndex).where(KeywordIndex.document_id == doc_id))
        session.exec(delete(DocumentSegment).where(DocumentSegment.document_id == doc_id))
        session.delete(doc)
        session.commit()
        if source_type == "upload":
            files_dir = DATA_DIR / "files" / str(dataset_id)
            if files_dir.is_dir():
                for f in files_dir.glob(f"{doc_id}_*"):
                    if f.is_file():
                        f.unlink()
        refresh_dataset_stats(session, dataset_id)
        return {"ok": True}


@router.post("/{dataset_id}/documents/{doc_id}/preview")
def preview_document(
    dataset_id: int,
    doc_id: int,
    body: PreviewRequest,
    session: Session = Depends(get_session),
):
    """切分预览（不落库）。content 缺省用文档已存 content；index_config 缺省用库级配置。"""
    doc = session.get(DatasetDocument, doc_id)
    if not doc or doc.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="document not found")
    dataset = session.get(Dataset, dataset_id)
    cfg = json.loads(dataset.index_config or "{}")
    if body.index_config:
        cfg = {**cfg, **body.index_config}
    content = body.content if body.content is not None else doc.content
    try:
        chunks = preview_chunks(content, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"chunks": chunks, "total": len(chunks)}


@router.post("/{dataset_id}/documents/{doc_id}/reindex")
async def reindex_document(
    dataset_id: int,
    doc_id: int,
    session: Session = Depends(get_session),
):
    """重建单文档（同步等待，内部独立 Session）。"""
    doc = session.get(DatasetDocument, doc_id)
    if not doc or doc.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="document not found")
    async with _lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc_id)
    session.refresh(doc)
    return _doc_out(doc)


@router.post("/{dataset_id}/reindex")
async def reindex_dataset(dataset_id: int, session: Session = Depends(get_session)):
    """全库重建（逐文档同步重建）。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    doc_ids = session.exec(
        select(DatasetDocument.id).where(DatasetDocument.dataset_id == dataset_id)
    ).all()
    async with _lock_for(dataset_id):
        await asyncio.to_thread(_run_index_docs, dataset_id, doc_ids)
    return {"ok": True, "documents": len(doc_ids)}


@router.get("/{dataset_id}/segments")
def list_segments(
    dataset_id: int,
    document_id: int | None = None,
    page: int = 1,
    page_size: int = 20,
    session: Session = Depends(get_session),
):
    """已入库 chunk 列表（分页，按 document_id 过滤）。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    cond = [DocumentSegment.dataset_id == dataset_id]
    if document_id is not None:
        cond.append(DocumentSegment.document_id == document_id)
    total = session.exec(
        select(func.count(DocumentSegment.id)).where(*cond)
    ).one()
    rows = session.exec(
        select(DocumentSegment)
        .where(*cond)
        .order_by(DocumentSegment.document_id, DocumentSegment.position)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    doc_ids = {r.document_id for r in rows}
    names = {}
    if doc_ids:
        names = {
            d.id: d.name
            for d in session.exec(
                select(DatasetDocument).where(DatasetDocument.id.in_(doc_ids))
            ).all()
        }
    items = [
        SegmentListItem(
            id=r.id,
            dataset_id=r.dataset_id,
            document_id=r.document_id,
            document_name=names.get(r.document_id, ""),
            chunk_index=r.position,
            content=r.content,
            tokens=r.token_count,
        ).model_dump()
        for r in rows
    ]
    return {"total": total, "items": items}


@router.post("/{dataset_id}/retrieve")
def dataset_retrieve(
    dataset_id: int,
    body: RetrieveRequest,
    session: Session = Depends(get_session),
):
    """检索测试（调试用）：同步返回 hits + config_used。"""
    dataset = session.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="dataset not found")
    cfg = json.loads(dataset.retrieve_config or "{}")
    hits = rag_retrieve(
        session,
        dataset,
        body.query,
        top_k=body.top_k,
        score_threshold=body.score_threshold,
        search_method=body.search_method,
    )
    config_used = {
        "search_method": body.search_method or cfg.get("search_method", "hybrid"),
        "top_k": body.top_k if body.top_k is not None else cfg.get("top_k", 5),
        "score_threshold": (
            body.score_threshold
            if body.score_threshold is not None
            else cfg.get("score_threshold")
        ),
    }
    return RetrieveOut(
        query=body.query,
        config_used=config_used,
        total=len(hits),
        hits=[SegmentHit(**h) for h in hits],
    ).model_dump()
