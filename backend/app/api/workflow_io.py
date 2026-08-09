import json

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..db import get_session
from ..models import Agent, Tool, Workflow
from .agents import _agent_meta

router = APIRouter(prefix="/api/workflows", tags=["workflows"])


def _match_agent_by_name(
    session: Session, name: str, exclude_ids: list[int] | None = None
) -> Agent | None:
    """按 name 精确匹配现有 Agent；多个同名 → 400（一个名字只匹配一个）。"""
    rows = session.exec(select(Agent).where(Agent.name == name)).all()
    if exclude_ids:
        rows = [r for r in rows if r.id not in exclude_ids]
    if not rows:
        return None
    if len(rows) > 1:
        raise HTTPException(status_code=400, detail=f"存在多个同名 Agent「{name}」，请先重命名后再导入")
    return rows[0]


def _agent_tools(session: Session, agent_ids: list[int]) -> list[dict]:
    """编排器与子 Agent 的全部工具，按 (name, tool_type) 去重。"""
    seen: set[tuple[str, str]] = set()
    tools = []
    for aid in agent_ids:
        agent = session.get(Agent, aid)
        if not agent:
            continue
        for tid in json.loads(agent.tool_ids or "[]"):
            tool = session.get(Tool, tid)
            if not tool:
                continue
            key = (tool.name, tool.tool_type)
            if key in seen:
                continue
            seen.add(key)
            tools.append(
                {
                    "name": tool.name,
                    "tool_type": tool.tool_type,
                    "config_json": json.loads(tool.config_json or "{}"),
                }
            )
    return tools


@router.get("/{workflow_id}/export")
def export_workflow(workflow_id: int, session: Session = Depends(get_session)):
    """导出 Workflow（编排器/子 Agent 元信息 + 工具去重列表），Agent 本体不导出。"""
    row = session.get(Workflow, workflow_id)
    if not row:
        raise HTTPException(status_code=404, detail="workflow not found")
    child_ids = json.loads(row.child_agent_ids or "[]")
    orch = session.get(Agent, row.orchestrator_agent_id)
    children = []
    for cid in child_ids:
        child = session.get(Agent, cid)
        if child:
            children.append(_agent_meta(child))
    return {
        "schema_version": 1,
        "type": "workflow",
        "name": row.name,
        "description": row.description,
        "max_iterations": row.max_iterations,
        "max_sub_agent_calls": row.max_sub_agent_calls,
        "orchestrator": _agent_meta(orch) if orch else {},
        "children": children,
        "tools": _agent_tools(session, [row.orchestrator_agent_id] + child_ids),
    }


def _import_int(value, default: int, label: str) -> int:
    """导入数值字段：缺失（None）用默认值；非数字或强转失败 → 400 中文。

    0 是合法值（if x is not None else default，不被 or 吞掉）。
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"{label} 必须是整数")


@router.post("/import")
def import_workflow(body: dict, session: Session = Depends(get_session)):
    """导入 Workflow（P1-6）：按 name 匹配现有 Agent，不重建 Agent，单事务失败回滚。"""
    try:
        if body.get("schema_version") != 1:
            raise HTTPException(status_code=400, detail="不支持的 schema_version（当前仅支持 1）")
        if body.get("type") != "workflow":
            raise HTTPException(status_code=400, detail="导入类型必须是 workflow")

        raw_children = body.get("children") or []
        if not isinstance(raw_children, list):
            raise HTTPException(status_code=400, detail="children 必须是数组")
        child_ids: list[int] = []
        child_names: set[str] = set()
        for item in raw_children:
            if not isinstance(item, dict):
                raise HTTPException(status_code=400, detail="子 Agent 定义必须是对象")
            name = (item.get("name") or "").strip()
            if not name:
                raise HTTPException(status_code=400, detail="子 Agent 缺少 name，无法导入")
            if name in child_names:
                raise HTTPException(status_code=400, detail=f"子 Agent「{name}」重复出现，请先重命名去重")
            child_names.add(name)
            agent = _match_agent_by_name(session, name)
            if not agent:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"未找到名为「{name}」的子 Agent，请先通过 /api/agents/import 导入对应 Agent"
                        "（Workflow 导入不重建 Agent）"
                    ),
                )
            child_ids.append(agent.id)

        raw_orch = body.get("orchestrator") or {}
        if not isinstance(raw_orch, dict):
            raise HTTPException(status_code=400, detail="orchestrator 必须是对象")
        orch_name = (raw_orch.get("name") or "").strip()
        if orch_name in child_names:
            raise HTTPException(status_code=400, detail=f"编排 Agent「{orch_name}」不能同时作为子 Agent")
        orch = _match_agent_by_name(session, orch_name, exclude_ids=child_ids)
        if not orch:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"未找到名为「{orch_name}」的编排 Agent，请先通过 /api/agents/import 导入对应 Agent"
                    "（Workflow 导入不重建 Agent）"
                ),
            )

        wf = Workflow(
            name=body.get("name") or "导入工作流",
            description=body.get("description") or "",
            orchestrator_agent_id=orch.id,
            child_agent_ids=json.dumps(child_ids),
            max_iterations=_import_int(body.get("max_iterations"), 15, "max_iterations"),
            max_sub_agent_calls=_import_int(body.get("max_sub_agent_calls"), 20, "max_sub_agent_calls"),
        )
        session.add(wf)
        session.commit()
        session.refresh(wf)
        return {"id": wf.id, "name": wf.name}
    except HTTPException:
        session.rollback()
        raise
