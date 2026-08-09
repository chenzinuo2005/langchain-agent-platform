"""会话 checkpointer 单例（AsyncSqliteSaver，checkpoint 表与业务表同库）。"""
import asyncio
import logging
import re
import threading
from pathlib import Path

from app.db import DATABASE_URL

logger = logging.getLogger(__name__)

_saver = None
_saver_loop = None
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


async def close_saver() -> None:
    """关闭当前 checkpointer 的底层 aiosqlite 连接（进程退出或事件循环重建时调用）。

    调研结论：langgraph-checkpoint-sqlite 3.x 的 AsyncSqliteSaver 无公开 close()，
    但底层连接挂在公有属性 conn 上（aiosqlite.Connection.close 为 async，会先排空
    队列再关闭并停掉 worker 线程，安全）。清理失败仅记日志，靠 aiosqlite daemon
    线程兜底，不阻断进程退出。
    """
    global _saver, _saver_loop
    saver = _saver
    _saver = None
    _saver_loop = None
    if saver is None:
        return
    try:
        await saver.conn.close()
    except Exception:
        logger.warning(
            "关闭 checkpointer 连接失败（依赖 aiosqlite daemon 线程兜底）", exc_info=True
        )


async def get_saver() -> "AsyncSqliteSaver":
    """AsyncSqliteSaver 模块级单例（首次调用 setup() 建 checkpoint 表）。

    checkpointer 表与业务表同库（同一 sqlite 文件），单 worker 下与 engine 同生命周期；
    多 worker 部署前必须迁 Postgres（AsyncPostgresSaver），否则并发写会锁库。
    lru_cache 不支持 async，故用模块级 _saver + _saver_lock（async 环境单 worker 足够）。
    from_conn_string 返回 async context manager，需 async with 打开后才是可用实例。
    """
    global _saver, _saver_loop
    loop = asyncio.get_running_loop()
    if _saver is not None and _saver_loop is loop:
        return _saver
    with _saver_lock:
        loop = asyncio.get_running_loop()
        if _saver is not None and _saver_loop is loop:
            return _saver
        # P2-1 事件循环变化：旧 saver 绑定旧循环不可再用，先关闭旧连接再重建
        if _saver is not None:
            await close_saver()
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        # 注意：from_conn_string 的 async with 退出会关闭底层连接，直接存其实例
        # 会导致 "no active connection"；手动连接并保持打开（单 worker 下与 engine 同生命周期）。
        # aiosqlite 的 worker 线程默认非 daemon，长驻连接会在进程退出时阻塞解释器，
        # 因此在首次 await 前把线程标记为 daemon。
        # saver 内部持有 asyncio.Lock 与 aiosqlite future，绑定创建时的事件循环；
        # 事件循环变化（如测试每用例新建 loop）时按循环重建实例。
        conn = aiosqlite.connect(_resolve_sqlite_path(DATABASE_URL), timeout=30)
        conn._thread.daemon = True
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        _saver = saver
        _saver_loop = loop
        logger.info("checkpointer 已初始化: %s", _resolve_sqlite_path(DATABASE_URL))
    return _saver
