"""会话 checkpointer 单例（AsyncSqliteSaver，checkpoint 表与业务表同库）。"""
import logging
import re
import threading
from pathlib import Path

from app.db import DATABASE_URL

logger = logging.getLogger(__name__)

_saver = None
_saver_lock = threading.Lock()


def _resolve_sqlite_path(url: str) -> str:
    """把 sqlite:/// 形式的 DATABASE_URL 解析为 sqlite 文件绝对路径。

    支持相对路径（sqlite:///./agent_platform.db）、绝对路径（sqlite:////abs/x.db）、
    Windows 盘符路径（sqlite:///C:/x.db、sqlite:///D:\\x.db）。
    """
    if not url.startswith("sqlite:///"):
        raise NotImplementedError(
            f"仅支持 SQLite 数据库（checkpointer 与业务表同库），当前 DATABASE_URL: {url}"
        )
    raw = url[len("sqlite:///"):].split("?", 1)[0].split("#", 1)[0]
    if not raw:
        raise ValueError("DATABASE_URL 未指定 sqlite 文件路径")
    # Windows 盘符：C:/... 或 C:\...
    if re.match(r"^[A-Za-z]:[\\/]", raw):
        return raw
    if raw.startswith("/"):
        # sqlite:////abs/x.db 的绝对路径；/C:/... 形式剥掉开头的 /
        if re.match(r"^/[A-Za-z]:", raw):
            return raw[1:]
        return raw
    # 相对路径按进程工作目录解析（与 sqlalchemy 引擎最终打开同一文件）
    return str(Path(raw).resolve())


async def get_saver() -> "AsyncSqliteSaver":
    """AsyncSqliteSaver 模块级单例（首次调用 setup() 建 checkpoint 表）。

    checkpointer 表与业务表同库（同一 sqlite 文件），单 worker 下与 engine 同生命周期；
    多 worker 部署前必须迁 Postgres（AsyncPostgresSaver），否则并发写会锁库。
    lru_cache 不支持 async，故用模块级 _saver + _saver_lock（async 环境单 worker 足够）。
    from_conn_string 返回 async context manager，需 async with 打开后才是可用实例。
    """
    global _saver
    if _saver is not None:
        return _saver
    with _saver_lock:
        if _saver is not None:
            return _saver
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(_resolve_sqlite_path(DATABASE_URL)) as saver:
            await saver.setup()
            _saver = saver
        logger.info("checkpointer 已初始化: %s", _resolve_sqlite_path(DATABASE_URL))
    return _saver
