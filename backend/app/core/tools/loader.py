import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import lru_cache

from langchain_core.tools import BaseTool
from sqlmodel import Session

from ...models import Tool
from .builtin import builtin_to_tool
from .dataset_tool import build_dataset_tool
from .mcp_client import mcp_tools_context
from .openapi import load_spec, openapi_spec_to_tools

logger = logging.getLogger("app.core.tools.loader")


@lru_cache(maxsize=256)
def _builtin_tool_cached(code: str) -> BaseTool:
    return builtin_to_tool(code)


@lru_cache(maxsize=128)
def _load_spec_cached(source: str) -> dict:
    return load_spec(source)


@lru_cache(maxsize=64)
def _openapi_tools_cached(spec_json: str, source_url: str | None) -> list[BaseTool]:
    return openapi_spec_to_tools(json.loads(spec_json), source_url=source_url)


@asynccontextmanager
async def load_tools_context(session: Session, tool_ids: list[int]) -> AsyncIterator[list[BaseTool]]:
    """四源统一加载（builtin/mcp/openapi/dataset）。MCP 连接在退出时自动关闭。

    config_json 可带 selected_tools（工具名列表），缺省/为空 = 加载全部。
    builtin 编译与 OpenAPI 解析结果按内容 LRU 缓存；MCP 连接为有状态协议，不缓存；
    dataset 工具依赖实时库状态，同样不缓存。
    """
    tools: list[BaseTool] = []
    async with AsyncExitStack() as stack:
        for tid in tool_ids:
            row = session.get(Tool, tid)
            if not row or not row.enabled:
                continue
            cfg = json.loads(row.config_json or "{}")
            selected = cfg.get("selected_tools") or []
            if row.tool_type == "builtin":
                loaded = [_builtin_tool_cached(cfg["code"])]
            elif row.tool_type == "mcp":
                loaded = await stack.enter_async_context(mcp_tools_context(cfg))
            elif row.tool_type == "openapi":
                source = cfg["spec_source"]
                if isinstance(source, str):
                    spec = await asyncio.to_thread(_load_spec_cached, source)
                    source_url = source
                else:
                    spec = source
                    source_url = None
                spec_key = json.dumps(spec, sort_keys=True, ensure_ascii=False)
                loaded = _openapi_tools_cached(spec_key, source_url)
            elif row.tool_type == "dataset":
                # 单个库异常（已删/未就绪/畸形配置）只跳过该工具并记日志，
                # 不能拖垮整个 load_tools_context（否则 chat 全挂）
                try:
                    tool = await build_dataset_tool(session, cfg)
                    loaded = [tool] if tool else []
                except Exception as exc:
                    logger.warning("跳过 dataset 工具（tool_id=%s）：%s", row.id, exc)
                    loaded = []
            else:
                loaded = []
            if selected:
                loaded = [t for t in loaded if t.name in selected]
            tools.extend(loaded)
        yield tools