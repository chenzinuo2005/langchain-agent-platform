"""进程内异步任务队列（asyncio.Queue + 单 worker，懒启动，重启遗留任务置 failed）。"""
import asyncio
import json
import logging
from datetime import datetime, timezone

from sqlmodel import Session, select, update

from app.core.rag.locks import dataset_lock_for
from app.db import engine
from app.models import DatasetDocument, EvalRun, Task

logger = logging.getLogger(__name__)


class TaskIndexFailed(RuntimeError):
    """索引任务全部文档失败时抛出：worker 据此把 task 置 failed 并回写失败文档数。"""

    def __init__(self, message: str, failed_documents: int):
        super().__init__(message)
        self.failed_documents = failed_documents


class TaskIndexPartialFailed(RuntimeError):
    """全库重建部分文档失败：任务仍置 succeeded，error 记首条失败原因，result 含失败计数。"""

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


def _index_dataset_summary(doc_ids: list[int]) -> dict:
    """独立 Session 统计全库重建后的文档终态：{indexed, failed, failed_documents, first_error}。"""
    with Session(engine) as session:
        rows = session.exec(
            select(DatasetDocument)
            .where(DatasetDocument.id.in_(doc_ids))
            .order_by(DatasetDocument.id)
        ).all()
    failed_rows = [d for d in rows if d.status == "failed"]
    first_error = (failed_rows[0].error or "文档索引失败")[:500] if failed_rows else ""
    return {
        "indexed": sum(1 for d in rows if d.status == "ready"),
        "failed": len(failed_rows),
        "failed_documents": len(failed_rows),
        "first_error": first_error,
    }


def _check_indexed_docs(doc_ids: list[int]) -> None:
    """独立 Session 查文档索引终态：存在 status=failed 的文档 → 抛 TaskIndexFailed。

    index_document 内部捕获异常置文档 failed 后不重抛（indexer.py），
    这里在 handler 侧兜底，保证 task 终态与文档状态一致。
    """
    if not doc_ids:
        return
    with Session(engine) as session:
        failed = session.exec(
            select(DatasetDocument)
            .where(DatasetDocument.id.in_(doc_ids), DatasetDocument.status == "failed")
            .order_by(DatasetDocument.id)
        ).all()
    if not failed:
        return
    first_error = (failed[0].error or "文档索引失败")[:500]
    raise TaskIndexFailed(first_error, len(failed))


# task_type -> async handler；本轮经 register_handler 接入真实处理
_handlers: dict[str, callable] = {}


def register_handler(task_type: str):
    """注册任务处理器（本轮接入 _run_index/_run_index_docs/eval）。"""

    def decorator(fn):
        _handlers[task_type] = fn
        return fn

    return decorator


@register_handler("index_doc")
async def _handle_index_doc(payload: dict) -> dict:
    """单文档索引：动态 import 复用 datasets._run_index（避免模块级循环依赖）。"""
    dataset_id = payload.get("dataset_id")
    doc_id = payload.get("doc_id")
    if dataset_id is None or doc_id is None:
        raise ValueError("index_doc 缺少 dataset_id/doc_id")
    from app.api.datasets import _run_index

    # P1-4 数据集级锁（外层 async 侧持锁）：与 API 同步索引互斥，防并发重建互相覆盖
    async with dataset_lock_for(dataset_id):
        await asyncio.to_thread(_run_index, dataset_id, doc_id)
    # 索引内部失败仅置文档 failed 不抛错，此处兜底：文档 failed → task 也 failed
    _check_indexed_docs([doc_id])
    return {"dataset_id": dataset_id, "doc_id": doc_id, "indexed": True}


@register_handler("index_dataset")
async def _handle_index_dataset(payload: dict) -> dict:
    """全库（部分文档）索引：动态 import 复用 datasets._run_index_docs。

    P2 空库重建（doc_ids 为空）：与同步路径「documents: 0 成功」对齐，
    直接返回 {"indexed": 0} 由 worker 置 succeeded，不再置 failed。
    部分失败 ≠ 任务失败（P1-2 修复）：只要有文档成功 → succeeded，
    result_json 记录 indexed/failed/failed_documents，首条失败原因进 error 字段；
    全部失败才 failed（沿用 TaskIndexFailed 路径）。
    """
    dataset_id = payload.get("dataset_id")
    doc_ids = list(payload.get("doc_ids") or [])
    if dataset_id is None:
        raise ValueError("index_dataset 缺少 dataset_id")
    if not doc_ids:
        return {"indexed": 0}
    from app.api.datasets import _run_index_docs

    # P1-4 数据集级锁（外层 async 侧持锁）：与 API 同步索引互斥，防并发重建互相覆盖
    async with dataset_lock_for(dataset_id):
        await asyncio.to_thread(_run_index_docs, dataset_id, doc_ids)
    summary = _index_dataset_summary(doc_ids)
    if summary["indexed"] == 0 and summary["failed"] > 0:
        # 全部失败：task 置 failed + 失败文档数回写
        raise TaskIndexFailed(summary["first_error"], summary["failed_documents"])
    result = {
        "dataset_id": dataset_id,
        "documents": len(doc_ids),
        "indexed": summary["indexed"],
        "failed": summary["failed"],
        "failed_documents": summary["failed_documents"],
    }
    if summary["failed"] > 0:
        # 部分失败：task 仍 succeeded，失败摘要进 error/result
        raise TaskIndexPartialFailed(summary["first_error"], result)
    return result


@register_handler("eval_run")
async def _handle_eval_run(payload: dict) -> dict:
    """评测任务：动态 import eval.run_eval_run（避免模块级循环 import）。"""
    eval_run_id = payload.get("eval_run_id")
    if eval_run_id is None:
        raise ValueError("eval_run 缺少 eval_run_id")
    from app.api.eval import run_eval_run

    await run_eval_run(int(eval_run_id))
    return {"eval_run_id": eval_run_id, "completed": True}


class TaskWorker:
    """先写 DB（pending）再入队，worker 串行执行并回写状态；队列满则任务置 failed。"""

    def __init__(self, max_queue: int = 1000):
        self.max_queue = max_queue
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        """启动 worker（幂等），并把 DB 中遗留 pending/running 任务置 failed（重启恢复）。"""
        if self._queue is not None:
            return
        self._cleanup_leftover()
        self._queue = asyncio.Queue(maxsize=self.max_queue)
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._worker_loop(), name="task-worker")

    def _cleanup_leftover(self) -> None:
        """服务重启兜底：遗留 pending/running 任务置 failed，并联动清理遗留评测任务。

        同步执行并在入队前完成，避免竞态误伤刚入队的新任务。
        """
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
        try:
            # 协作契约：清理评测域遗留 pending/running 的 EvalRun
            #（函数内部 import 避免模块级循环依赖；函数自身同步且吞错）
            from app.api.eval import mark_stale_eval_runs

            mark_stale_eval_runs()
        except Exception:
            logger.error("启动时清理遗留评测任务失败", exc_info=True)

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
        ensure_started()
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
        # P1-7 协作契约兜底：eval.py 先落 EvalRun(pending) 再入队；本进程首次启动 worker 时，
        # ensure_started → _cleanup_leftover → mark_stale_eval_runs 会把刚创建的 run 误置 failed。
        # 同步路径下 worker 尚未处理，这里把该 run 还原为 pending（随后由 worker 正常置 running）。
        if task_type == "eval_run" and payload.get("eval_run_id") is not None:
            run = session.get(EvalRun, int(payload["eval_run_id"]))
            if run is not None:
                try:
                    session.refresh(run)   # 强制读库：清理在独立会话提交，内存实例可能过期
                except Exception:
                    run = None
            if run is not None and run.status == "failed" and run.scores_json in ("", "[]"):
                run.status = "pending"
                session.add(run)
                session.commit()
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
        """取行 → running + started_at → 解析 payload → 执行 → succeeded/failed。"""
        try:
            with Session(engine) as session:
                task = session.get(Task, task_id)
                if task is None:
                    logger.error("任务不存在 task_id=%s", task_id)
                    return
                # 会话内快照，避免会话关闭后 detached 实例懒加载报错
                task_type = task.type
                payload_raw = task.payload_json or "{}"
                task.status = "running"
                task.started_at = datetime.now(timezone.utc)
                session.commit()
        except Exception:
            logger.error("任务置 running 失败 task_id=%s", task_id, exc_info=True)
            return
        # P1-1 先置 running 再解析 payload：解析失败/异常一律走 _finish 置 failed，
        # 绝不 return 卡死 running（payload 非法时 worker 必须给出终态）
        try:
            payload = json.loads(payload_raw)
        except Exception as exc:
            logger.error("任务 payload 解析失败 task_id=%s: %s", task_id, exc)
            self._finish(task_id, status="failed", error=f"payload 解析失败: {exc}")
            return
        try:
            result = await self._run(task_type, payload)
            self._finish(task_id, status="succeeded", result=result)
        except TaskIndexFailed as exc:
            # 文档索引全部失败兜底：task 置 failed，result_json 回写失败文档数，error 取首条文档错误
            logger.error("任务文档索引失败 task_id=%s type=%s: %s", task_id, task_type, exc)
            self._finish(
                task_id,
                status="failed",
                result={"failed_documents": exc.failed_documents},
                error=str(exc)[:500],
            )
        except TaskIndexPartialFailed as exc:
            # 全库重建部分失败 ≠ 任务失败：task 置 succeeded，error 记首条失败原因，result 含失败计数
            logger.warning("任务部分文档索引失败 task_id=%s type=%s: %s", task_id, task_type, exc)
            self._finish(
                task_id,
                status="succeeded",
                result=exc.result,
                error=str(exc)[:500],
            )
        except Exception as exc:
            logger.error("任务失败 task_id=%s type=%s: %s", task_id, task_type, exc)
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
                    try:
                        task.result_json = (
                            result if isinstance(result, str)
                            else json.dumps(result, ensure_ascii=False)
                        )
                    except Exception as exc:
                        # P1-1 结果序列化失败 → 降级写 failed，不抛错不丢终态
                        logger.error("任务结果序列化失败 task_id=%s: %s", task_id, exc)
                        status = "failed"
                        task.status = "failed"
                        error = (error or "") + f"结果序列化失败: {exc}"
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
            raise ValueError(f"handler not registered: {task_type}")
        return await handler(payload)


# ---------------------------------------------------------------------------
# 模块级单例 + 懒启动（不依赖 main.py lifespan；第 3 轮如需显式启停可换回 start/shutdown）
# ---------------------------------------------------------------------------
_worker: TaskWorker | None = None
_started_loop: asyncio.AbstractEventLoop | None = None


def get_worker() -> TaskWorker:
    """模块级 TaskWorker 单例。"""
    global _worker
    if _worker is None:
        _worker = TaskWorker()
    return _worker


def ensure_started() -> None:
    """幂等懒启动：首次在运行中事件循环内同步建队列 + 挂 worker 循环。

    同步初始化（而非 create_task(start())）是为了避免入队紧跟启动时
    “队列尚未建好”的竞态；DB 遗留任务清理在建队列前同步完成，避免误伤新任务。
    跨事件循环（如测试逐个 TestClient 各自 loop）时自动按新 loop 重建。
    """
    global _started_loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return   # 无运行中事件循环：暂不启动，enqueue 会按未启动置 failed
    worker = get_worker()
    if worker._queue is not None and worker._loop is loop:
        return
    worker._cleanup_leftover()
    worker._queue = asyncio.Queue(maxsize=worker.max_queue)
    worker._loop = loop
    worker._task = asyncio.create_task(worker._worker_loop(), name="task-worker")
