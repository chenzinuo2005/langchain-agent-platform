"""知识库检索工具：tool_type="dataset" → kb_search_<dataset_id>。

与 MCP 同类不缓存：每次会话经 load_tools_context 实时构建。
工具级 config_json（top_k / score_threshold / search_method）可覆盖库级检索配置。
"""
import asyncio
import json

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from sqlmodel import Session

from ...models import Dataset
from ..exc import exc_message
from ..rag.retriever import retrieve as rag_retrieve


class _KbSearchArgs(BaseModel):
    query: str = Field(..., description="要检索的问题")
    top_k: int | None = Field(default=None, ge=1, le=100, description="返回片段数（缺省用知识库配置）")


def _coerce_top_k(value) -> int | None:
    """top_k 防御：非正数收敛到 1；非法值（非数字/None）回退 None 交给库配置。"""
    if value is None:
        return None
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return None


async def build_dataset_tool(session: Session, cfg: dict) -> BaseTool | None:
    """按 config_json 构建 kb_search_<dataset_id> 工具；库不存在/未就绪抛 ValueError。"""
    dataset_id = cfg.get("dataset_id")
    if not dataset_id:
        raise ValueError("config_json 缺少 dataset_id（知识库 ID）")
    dataset = session.get(Dataset, dataset_id)
    if not dataset:
        raise ValueError(f"知识库不存在: {dataset_id}")
    if dataset.status != "ready":
        raise ValueError(
            f"知识库「{dataset.name}」尚未就绪（status={dataset.status}），请先上传文档并完成索引"
        )

    desc_part = f"（{dataset.description}）" if dataset.description else ""
    description = (
        f"从知识库「{dataset.name}」检索资料片段用于回答问题{desc_part}。"
        "查询时用具体问题描述。返回带分数的片段列表。"
    )

    async def _run(query: str, top_k: int | None = None) -> str:
        try:
            # rag_retrieve 内含同步 HTTP embed_query + numpy 全表扫描，
            # 必须移到线程池执行，避免冻结 uvicorn 事件循环。
            # session 在本调用内只被该线程使用（SQLite check_same_thread=False），
            # 内部的 hit_count commit 也随线程内完成。
            hits = await asyncio.to_thread(
                rag_retrieve,
                session,
                dataset,
                query,
                top_k=_coerce_top_k(top_k if top_k is not None else cfg.get("top_k")),
                score_threshold=cfg.get("score_threshold"),
                search_method=cfg.get("search_method"),
            )
        except Exception as exc:
            return f"知识库检索失败：{exc_message(exc)}"
        payload = {
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            "query": query,
            "hits": [
                {
                    "segment_id": h["segment_id"],
                    "document_name": h["document_name"],
                    "chunk_index": h["chunk_index"],
                    "content": h["content"],
                    "score": h["score"],
                }
                for h in hits
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=_run,
        name=f"kb_search_{dataset_id}",
        description=description,
        args_schema=_KbSearchArgs,
        handle_tool_error=True,
    )
