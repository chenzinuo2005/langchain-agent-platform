from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession


@asynccontextmanager
async def mcp_tools_context(cfg: dict) -> AsyncIterator[list[BaseTool]]:
    transport = cfg.get("transport", "sse")      # sse | http
    url = cfg["url"]
    if transport == "sse":
        from mcp.client.sse import sse_client
        async with sse_client(url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield await load_mcp_tools(session)
    else:
        from mcp.client.streamable_http import streamable_http_client
        async with streamable_http_client(url) as (read, write, _session_id):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield await load_mcp_tools(session)