"""数据集级进程内锁（datasets.py API 与 tasks.py worker 共享）。

语义：同一 dataset_id 的索引类操作（API 同步索引 / 异步任务）串行执行，
避免并发重建互相覆盖；检索、上传等非互斥操作不受影响。
dict 由单事件循环访问（asyncio.Lock 不可跨循环使用），无需额外锁保护。
"""
import asyncio

dataset_locks: dict[int, asyncio.Lock] = {}


def dataset_lock_for(dataset_id: int) -> asyncio.Lock:
    """按 dataset_id 取（或创建）数据集级 asyncio.Lock，调用方 async with 使用。"""
    lock = dataset_locks.get(dataset_id)
    if lock is None:
        lock = asyncio.Lock()
        dataset_locks[dataset_id] = lock
    return lock
