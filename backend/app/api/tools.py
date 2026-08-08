import json

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..db import get_session
from ..models import Agent, Tool
from ..schemas import ToolCreate, ToolOut, ToolTestRequest, ToolUpdate
from ..core.tools.loader import load_tools_context
from ..core.tools.dataset_tool import build_dataset_tool
from ..core.exc import exc_message

router = APIRouter(prefix="/api/tools", tags=["tools"])


def _to_out(row: Tool) -> ToolOut:
    return ToolOut(
        id=row.id,
        name=row.name,
        description=row.description,
        tool_type=row.tool_type,
        config_json=json.loads(row.config_json or "{}"),
        enabled=row.enabled,
    )


@router.get("")
def list_tools(session: Session = Depends(get_session)):
    rows = session.exec(select(Tool)).all()
    agents = session.exec(select(Agent)).all()
    usage: dict[int, list[dict]] = {}
    for a in agents:
        for tid in json.loads(a.tool_ids or "[]"):
            usage.setdefault(tid, []).append({"id": a.id, "name": a.name})
    result = []
    for r in rows:
        item = _to_out(r).model_dump()
        item["agents"] = usage.get(r.id, [])
        result.append(item)
    return result


@router.post("")
def create_tool(body: ToolCreate, session: Session = Depends(get_session)):
    tool = Tool(
        name=body.name,
        description=body.description,
        tool_type=body.tool_type,
        config_json=json.dumps(body.config_json, ensure_ascii=False),
    )
    session.add(tool)
    session.commit()
    session.refresh(tool)
    return _to_out(tool)


@router.get("/{tool_id}")
def get_tool(tool_id: int, session: Session = Depends(get_session)):
    row = session.get(Tool, tool_id)
    if not row:
        raise HTTPException(status_code=404, detail="tool not found")
    return _to_out(row)


@router.patch("/{tool_id}")
def update_tool(tool_id: int, body: ToolUpdate, session: Session = Depends(get_session)):
    row = session.get(Tool, tool_id)
    if not row:
        raise HTTPException(status_code=404, detail="tool not found")
    for field, value in body.model_dump(exclude_unset=True).items():
        if field == "config_json":
            value = json.dumps(value, ensure_ascii=False)
        setattr(row, field, value)
    session.add(row)
    session.commit()
    session.refresh(row)
    return _to_out(row)


@router.delete("/{tool_id}")
def delete_tool(tool_id: int, session: Session = Depends(get_session)):
    row = session.get(Tool, tool_id)
    if not row:
        raise HTTPException(status_code=404, detail="tool not found")
    refs = [
        a.name
        for a in session.exec(select(Agent)).all()
        if tool_id in json.loads(a.tool_ids or "[]")
    ]
    if refs:
        raise HTTPException(
            status_code=400,
            detail=f"tool 正被 Agent「{'、'.join(refs[:5])}」绑定，请先解绑",
        )
    session.delete(row)
    session.commit()
    return {"ok": True}


@router.post("/{tool_id}/preview")
async def preview_tool(tool_id: int, session: Session = Depends(get_session)):
    """实际加载该工具，返回生成出的工具名、描述和参数 Schema——验证配置是否有效。"""
    row = session.get(Tool, tool_id)
    if not row:
        raise HTTPException(status_code=404, detail="tool not found")
    try:
        async with load_tools_context(session, [tool_id]) as tools:
            # loader 对 dataset 工具失败是跳过并记日志；预览场景需把真实原因暴露给调用方
            if not tools and row.tool_type == "dataset":
                cfg = json.loads(row.config_json or "{}")
                await build_dataset_tool(session, cfg)
            return [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "args_schema": t.args,
                }
                for t in tools
            ]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"tool load failed: {exc_message(exc)}")


@router.post("/{tool_id}/test")
async def test_tool(tool_id: int, body: ToolTestRequest, session: Session = Depends(get_session)):
    """发起一次真实测试调用（参数需符合该工具的 JSON Schema）。"""
    row = session.get(Tool, tool_id)
    if not row:
        raise HTTPException(status_code=404, detail="tool not found")
    try:
        async with load_tools_context(session, [tool_id]) as tools:
            if not tools:
                raise HTTPException(status_code=400, detail="该配置未生成任何可用工具")
            tool = tools[0]
            result = await tool.ainvoke(body.args)
            return {"name": tool.name, "result": result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"tool call failed: {exc_message(exc)}")