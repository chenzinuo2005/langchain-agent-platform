"""会话级锁共享模块（P1-4）：同一会话的流式写（chat）与归档（conversations）互斥。

asyncio.Lock 绑定创建时的事件循环，故按 (lock, loop) 存放，循环变化时重建。
注：条目只增不减（每会话一条，进程内数量级可控），不做清理，保证并发请求拿到同一把锁。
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
