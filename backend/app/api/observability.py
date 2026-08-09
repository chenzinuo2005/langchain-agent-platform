"""观测域（P0-2）：Trace / LLMCallLog 查询与按 Agent 汇总。"""
import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy import case, func
from sqlmodel import Session, select

from ..db import get_session
from ..models import LLMCallLog, Trace

router = APIRouter(prefix="/api/observability", tags=["observability"])
logger = logging.getLogger(__name__)


class TraceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    target_type: str
    target_id: int
    mode: str
    status: str
    error: str = ""
    total_latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    created_at: datetime


class LLMCallLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    trace_id: int
    agent_id: int | None = None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: str = ""
    created_at: datetime


def _trace_filters(target_type: str | None, target_id: int | None):
    where = []
    if target_type:
        where.append(Trace.target_type == target_type)
    if target_id is not None:
        where.append(Trace.target_id == target_id)
    return where


@router.get("/traces")
def list_traces(
    target_type: str | None = None,
    target_id: int | None = None,
    page: int = 1,
    page_size: int = 20,
    session: Session = Depends(get_session),
):
    """分页列出 Trace（created_at 降序）；target_type/target_id 可选过滤，page_size ≤100。"""
    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    where = _trace_filters(target_type, target_id)
    total = session.exec(select(func.count()).select_from(Trace).where(*where)).one()
    rows = session.exec(
        select(Trace)
        .where(*where)
        .order_by(Trace.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return {
        "total": total,
        "items": [TraceOut.model_validate(t).model_dump() for t in rows],
    }


@router.get("/traces/{trace_id}")
def get_trace(trace_id: int, session: Session = Depends(get_session)):
    """Trace 详情 + 关联 LLM 调用明细（created_at 升序）。"""
    trace = session.get(Trace, trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="trace not found")
    logs = session.exec(
        select(LLMCallLog)
        .where(LLMCallLog.trace_id == trace_id)
        .order_by(LLMCallLog.created_at.asc())
    ).all()
    out = TraceOut.model_validate(trace).model_dump()
    out["llm_call_logs"] = [LLMCallLogOut.model_validate(l).model_dump() for l in logs]
    return out


@router.get("/summary")
def summary(
    days: int = 7,
    target_id: int | None = None,
    session: Session = Depends(get_session),
):
    """按 Agent 汇总（target_type='agent'，SQL 聚合）：请求数/成功数/失败数/token/成本 + totals。"""
    days = max(1, min(days, 365))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    where = [Trace.target_type == "agent", Trace.created_at >= cutoff]
    if target_id is not None:
        where.append(Trace.target_id == target_id)
    rows = session.exec(
        select(
            Trace.target_id,
            func.count(Trace.id),
            func.sum(case((Trace.status == "success", 1), else_=0)),
            func.sum(case((Trace.status == "failed", 1), else_=0)),
            func.sum(Trace.prompt_tokens),
            func.sum(Trace.completion_tokens),
            func.sum(Trace.cost),
        )
        .where(*where)
        .group_by(Trace.target_id)
        .order_by(Trace.target_id)
    ).all()
    items = [
        {
            "agent_id": row[0],
            "runs": row[1],
            "success": row[2] or 0,
            "failed": row[3] or 0,
            "prompt_tokens": row[4] or 0,
            "completion_tokens": row[5] or 0,
            "cost": row[6] or 0.0,
        }
        for row in rows
    ]
    totals = {
        "agent_id": None,
        "runs": sum(i["runs"] for i in items),
        "success": sum(i["success"] for i in items),
        "failed": sum(i["failed"] for i in items),
        "prompt_tokens": sum(i["prompt_tokens"] for i in items),
        "completion_tokens": sum(i["completion_tokens"] for i in items),
        "cost": sum(i["cost"] for i in items),
    }
    return {"days": days, "items": items, "totals": totals}
