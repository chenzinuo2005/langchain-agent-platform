"""任务队列查询端点（本轮仅实现，不挂载到 main.py，第 3 轮挂载）。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..db import get_session
from ..models import Task

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


def _task_out(task: Task) -> dict:
    return {
        "id": task.id,
        "type": task.type,
        "status": task.status,
        "payload_json": task.payload_json,
        "result_json": task.result_json,
        "error": task.error,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "finished_at": task.finished_at,
    }


@router.get("/{task_id}")
def get_task(task_id: int, session: Session = Depends(get_session)):
    """按 id 查询任务详情（状态/结果/错误）。"""
    task = session.get(Task, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="task not found")
    return _task_out(task)


@router.get("")
def list_tasks(
    status: str | None = None,
    limit: int = 20,
    session: Session = Depends(get_session),
):
    """任务列表（最新在前，可按 status 过滤，默认 limit=20）。"""
    limit = max(1, min(limit, 200))
    stmt = select(Task)
    if status is not None:
        stmt = stmt.where(Task.status == status)
    rows = session.exec(stmt.order_by(Task.id.desc()).limit(limit)).all()
    return [_task_out(t) for t in rows]
