"""会话级锁共享模块（P1-4）：同一会话的流式写（chat）与归档（conversations）互斥。

asyncio.Lock 绑定创建时的事件循环，故按 (lock, loop) 存放，循环变化时重建。
P2-1：流结束后由调用方 conv_lock_release 移除条目，防止锁表随会话数无界增长。
"""
import asyncio

# 进程内按会话 id 串行化同一会话的流式请求（防止 checkpointer 状态被并发覆盖）
_conv_locks: dict[int, tuple[asyncio.Lock, object]] = {}


def conv_lock_for(cid: int) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    entry = _conv_locks.get(cid)
    if entry is None or entry[1] is not loop:
        lock = asyncio.Lock()
        _conv_locks[cid] = (lock, loop)
        return lock
    return entry[0]


def conv_lock_release(cid: int) -> None:
    """流结束后移除该会话的锁条目（P2-1，防锁表无界增长）。

    仅由持有者在自己 release() 后同步调用（两者之间无 await，无并发换手窗口）；
    其余等待者已持有旧锁对象，旧锁释放后正常恢复，仅下一次请求会新建锁对象。
    """
    _conv_locks.pop(cid, None)
