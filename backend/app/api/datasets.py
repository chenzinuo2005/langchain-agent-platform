import asyncio
import json
import os
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlmodel import Session, delete, func, select

from ..core.exc import exc_message
from ..core.rag.extractors import extract_text, has_meaningful_text
from ..core.rag.indexer import index_document, preview_chunks, refresh_dataset_stats
from ..core.rag.locks import dataset_lock_for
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
    SegmentUpdate,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# 文件存储根目录：默认 backend/data；Docker 部署用 RAG_FILES_DIR 指向挂载卷（/app/data）
DATA_DIR = Path(os.environ.get("RAG_FILES_DIR") or (Path(__file__).resolve().parents[2] / "data"))

MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 20MB
MAX_TEXT_BYTES = 100 * 1024           # 100KB
UPLOAD_CHUNK_BYTES = 1024 * 1024      # 分块读缓冲（1MB）
ALLOWED_EXTS = {".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"}
ALLOWED_EXTS_HINT = "txt/md/pdf/docx/pptx/xlsx"

DEFAULT_INDEX_CONFIG = {
    "chunk_size": 600,
    "chunk_overlap": 60,
    "separators": ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""],
}
DEFAULT_RETRIEVE_CONFIG = {
    "search_method": "hybrid",
    "top_k": 5,
    "score_threshold": 0.3,
    "rerank": {"enabled": False, "model": "bge-reranker-v2-m3", "top_n": 30},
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


# 数据集级锁由共享模块 core/rag/locks.py 提供（API 与 tasks.py worker 共用同一把锁）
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
    async with dataset_lock_for(dataset_id):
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
    async with dataset_lock_for(dataset_id):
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
    async_: bool = Query(False, alias="async"),
    session: Session = Depends(get_session),
):
    """multipart 上传 txt/md/pdf/docx/pptx/xlsx（≤20MB）。

    分块读限流 → 先写盘成功再入库 commit → 同步触发索引（async=true 时改为入队后立即返回）。
    """
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    filename = Path(file.filename or "").name or "unnamed"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"仅支持 {ALLOWED_EXTS_HINT} 文件，收到「{ext or '(无扩展名)'}」",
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
    # P0-5 解析：txt/md 保持 utf-8→gbk 回退；新格式走 extract_text（异常 400 中文）
    if ext in (".txt", ".md"):
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("gbk", errors="replace")
    else:
        try:
            # P1-5 文档解析是 CPU/IO 密集操作，放线程池避免阻塞事件循环
            content = await asyncio.to_thread(extract_text, filename, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not has_meaningful_text(content):
            raise HTTPException(
                status_code=400,
                detail="疑似扫描件或无文本层，暂不支持 OCR",
            )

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
    if async_:
        # 异步模式：落库/落盘已完成，仅入队，索引由 worker 后台执行
        from ..core.tasks import get_worker

        task = get_worker().enqueue(
            session, "index_doc", {"dataset_id": dataset_id, "doc_id": doc.id}
        )
        return {"task_id": task.id, "status": task.status}
    async with dataset_lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc.id)
    session.refresh(doc)
    return _doc_out(doc)


@router.post("/{dataset_id}/documents/text")
async def create_text_document(
    dataset_id: int,
    body: DatasetDocumentTextCreate,
    async_: bool = Query(False, alias="async"),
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
    if async_:
        from ..core.tasks import get_worker

        task = get_worker().enqueue(
            session, "index_doc", {"dataset_id": dataset_id, "doc_id": doc.id}
        )
        return {"task_id": task.id, "status": task.status}
    async with dataset_lock_for(dataset_id):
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
    async with dataset_lock_for(dataset_id):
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
        result = preview_chunks(content, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # P2 parent_chunk 启用时 preview_chunks 返回两级结构（chunks=子块，parents=父块）
    if isinstance(result, dict):
        return {
            "chunks": result["chunks"],
            "total": len(result["chunks"]),
            "parents": result["parents"],
        }
    # 未启用：保持旧响应形状（字节兼容）
    return {"chunks": result, "total": len(result)}


@router.post("/{dataset_id}/documents/{doc_id}/reindex")
async def reindex_document(
    dataset_id: int,
    doc_id: int,
    async_: bool = Query(False, alias="async"),
    session: Session = Depends(get_session),
):
    """重建单文档（同步等待，内部独立 Session；async=true 时入队后立即返回）。"""
    doc = session.get(DatasetDocument, doc_id)
    if not doc or doc.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="document not found")
    if async_:
        from ..core.tasks import get_worker

        task = get_worker().enqueue(
            session, "index_doc", {"dataset_id": dataset_id, "doc_id": doc_id}
        )
        return {"task_id": task.id, "status": task.status}
    async with dataset_lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc_id)
    session.refresh(doc)
    return _doc_out(doc)


@router.post("/{dataset_id}/reindex")
async def reindex_dataset(
    dataset_id: int,
    async_: bool = Query(False, alias="async"),
    session: Session = Depends(get_session),
):
    """全库重建（逐文档同步重建；async=true 时入队后立即返回）。"""
    if not session.get(Dataset, dataset_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    doc_ids = session.exec(
        select(DatasetDocument.id).where(DatasetDocument.dataset_id == dataset_id)
    ).all()
    if async_:
        from ..core.tasks import get_worker

        task = get_worker().enqueue(
            session, "index_dataset", {"dataset_id": dataset_id, "doc_ids": doc_ids}
        )
        return {"task_id": task.id, "status": task.status}
    async with dataset_lock_for(dataset_id):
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
            enabled=r.enabled,
        ).model_dump()
        for r in rows
    ]
    return {"total": total, "items": items}


@router.patch("/{dataset_id}/segments/{segment_id}")
async def update_segment(
    dataset_id: int,
    segment_id: int,
    body: SegmentUpdate,
    session: Session = Depends(get_session),
):
    """P1-1 切片启停（锁内更新）。"""
    if body.enabled is None:
        raise HTTPException(status_code=400, detail="enabled 不能为空")
    async with dataset_lock_for(dataset_id):
        seg = session.get(DocumentSegment, segment_id)
        if not seg or seg.dataset_id != dataset_id:
            raise HTTPException(status_code=404, detail="segment not found")
        seg.enabled = body.enabled
        session.add(seg)
        session.commit()
        session.refresh(seg)
    return {
        "id": seg.id,
        "dataset_id": seg.dataset_id,
        "document_id": seg.document_id,
        "enabled": seg.enabled,
    }


@router.delete("/{dataset_id}/segments/{segment_id}")
async def delete_segment(
    dataset_id: int,
    segment_id: int,
    session: Session = Depends(get_session),
):
    """P1-1 删除切片（锁内）：删 segment + 关联 keywordindex 行（含级联子段），
    重算 doc.chunk_count（子段数）并刷新库统计。"""
    async with dataset_lock_for(dataset_id):
        seg = session.get(DocumentSegment, segment_id)
        if not seg or seg.dataset_id != dataset_id:
            raise HTTPException(status_code=404, detail="segment not found")
        doc_id = seg.document_id
        # 父块被删时其子段一并删除（FK CASCADE 与旧库显式删除都覆盖）
        ids = [segment_id]
        ids += [
            r.id for r in session.exec(
                select(DocumentSegment.id).where(
                    DocumentSegment.parent_id == segment_id
                )
            ).all()
        ]
        session.exec(delete(KeywordIndex).where(KeywordIndex.segment_id.in_(ids)))
        session.exec(delete(DocumentSegment).where(DocumentSegment.id.in_(ids)))
        doc = session.get(DatasetDocument, doc_id)
        if doc:
            doc.chunk_count = session.exec(
                select(func.count(DocumentSegment.id)).where(
                    DocumentSegment.document_id == doc_id,
                    DocumentSegment.level == 1,
                )
            ).one()
            session.add(doc)
        session.commit()
        refresh_dataset_stats(session, dataset_id)
    return {"ok": True}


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
    method = body.search_method or cfg.get("search_method") or "hybrid"
    # 与 retriever 降级逻辑对齐：economy 库未显式指定方法时默认 hybrid 实际执行 keyword
    if (
        body.search_method is None
        and dataset.indexing_technique == "economy"
        and method == "hybrid"
    ):
        method = "keyword"
    # P2 与 retriever 生效逻辑对齐：fusion 非法/缺失一律回落 rrf，回显按实际生效值
    fusion = cfg.get("fusion")
    if fusion not in ("rrf", "minmax"):
        fusion = "rrf"
    config_used = {
        "search_method": method,
        "top_k": body.top_k if body.top_k is not None else cfg.get("top_k", 5),
        "score_threshold": (
            body.score_threshold
            if body.score_threshold is not None
            else cfg.get("score_threshold")
        ),
        "fusion": fusion,   # P0-4 实际生效融合方式
    }
    return RetrieveOut(
        query=body.query,
        config_used=config_used,
        total=len(hits),
        hits=[SegmentHit(**h) for h in hits],
    ).model_dump()
