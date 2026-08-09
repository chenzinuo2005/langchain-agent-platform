"""进程内异步任务队列（asyncio.Queue + 单 worker，重启遗留任务置 failed）。"""
import asyncio
import json
import logging
from datetime import datetime, timezone

from sqlmodel import Session, update

from app.db import engine
from app.models import Task

logger = logging.getLogger(__name__)


def _not_registered(payload: dict):
    """本轮占位：第 2 轮经 register_handler 接入真实处理。"""
    raise ValueError("handler not registered")


# task_type -> async handler；本轮仅占位，接入方式见 register_handler
_handlers: dict[str, callable] = {
    "index_doc": _not_registered,
    "index_dataset": _not_registered,
    "eval_run": _not_registered,
}


def register_handler(task_type: str):
    """注册任务处理器（第 2 轮接入 _run_index/_run_index_docs/eval）。"""

    def decorator(fn):
        _handlers[task_type] = fn
        return fn

    return decorator


class TaskWorker:
    """先写 DB（pending）再入队，worker 串行执行并回写状态；队列满则任务置 failed。"""

    def __init__(self, max_queue: int = 1000):
        self.max_queue = max_queue
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        """启动 worker，并把 DB 中遗留 pending/running 任务置 failed（重启恢复）。"""
        self._queue = asyncio.Queue(maxsize=self.max_queue)
        try:
            with Session(engine) as session:
                session.execute(
                    update(Task)
                    .where(Task.status.in_(["pending", "running"]))
                    .values(status="failed", error="服务重启中断",
                            finished_at=datetime.now(timezone.utc))
                )
                session.commit()
        except Exception:
            logger.error("启动时清理遗留任务失败", exc_info=True)
        self._task = asyncio.create_task(self._worker_loop(), name="task-worker")

    async def shutdown(self) -> None:
        """取消 worker（不等待队列排空，重启兜底由 start() 清理覆盖）。"""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def enqueue(self, session: Session, task_type: str, payload: dict) -> Task:
        """先写 DB（pending）再入队，返回 Task；未启动或队列满时置 failed 不执行。"""
        task = Task(
            type=task_type,
            status="pending",
            payload_json=json.dumps(payload, ensure_ascii=False),
        )
        session.add(task)
        session.commit()
        session.refresh(task)
        if self._queue is None:
            task.status = "failed"
            task.error = "任务队列未启动"
            task.finished_at = datetime.now(timezone.utc)
            session.commit()
            logger.error("TaskWorker 未启动，task_id=%s 置 failed", task.id)
            return task
        try:
            self._queue.put_nowait(task.id)
        except asyncio.QueueFull:
            task.status = "failed"
            task.error = "任务队列已满"
            task.finished_at = datetime.now(timezone.utc)
            session.commit()
            logger.error("任务队列已满，task_id=%s 置 failed", task.id)
        return task

    async def _worker_loop(self) -> None:
        while True:
            task_id = await self._queue.get()
            try:
                await self._run_task(task_id)
            except Exception:
                logger.exception("任务执行异常 task_id=%s", task_id)
            finally:
                self._queue.task_done()

    async def _run_task(self, task_id: int) -> None:
        """取行 → running + started_at → 执行 → succeeded/failed + 结果/错误 + finished_at。"""
        try:
            with Session(engine) as session:
                task = session.get(Task, task_id)
                if task is None:
                    logger.error("任务不存在 task_id=%s", task_id)
                    return
                task.status = "running"
                task.started_at = datetime.now(timezone.utc)
                session.commit()
                payload = json.loads(task.payload_json or "{}")
        except Exception:
            logger.error("任务置 running 失败 task_id=%s", task_id, exc_info=True)
            return
        try:
            result = await self._run(task.type, payload)
            self._finish(task_id, status="succeeded", result=result)
        except Exception as exc:
            logger.error("任务失败 task_id=%s type=%s: %s", task_id, task.type, exc)
            self._finish(task_id, status="failed", error=str(exc)[:2000])

    def _finish(self, task_id: int, status: str, result=None, error: str = "") -> None:
        try:
            with Session(engine) as session:
                task = session.get(Task, task_id)
                if task is None:
                    logger.error("任务不存在 task_id=%s", task_id)
                    return
                task.status = status
                if result is not None:
                    task.result_json = (
                        result if isinstance(result, str)
                        else json.dumps(result, ensure_ascii=False)
                    )
                if error:
                    task.error = error
                task.finished_at = datetime.now(timezone.utc)
                session.commit()
        except Exception:
            logger.error("任务结果落库失败 task_id=%s", task_id, exc_info=True)

    async def _run(self, task_type: str, payload: dict):
        """按类型分发表；未注册 handler 抛错（由 _run_task 置 failed）。"""
        handler = _handlers.get(task_type)
        if handler is None:
            raise ValueError("handler not registered")
        return await handler(payload)
