import json
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..core.agents.factory import (
    agent_answer,
    agent_config,
    agent_input,
    build_agent,
)
from ..core.llm_factory import build_llm, resolve_reasoning
from ..core.exc import exc_message
from ..core.tools.loader import load_tools_context
from ..db import get_session
from ..models import Agent, Provider, Tool, Workflow
from ..schemas import AgentCreate, AgentOut, AgentUpdate, ChatRequest

router = APIRouter(prefix="/api/agents", tags=["agents"])


def _check_tools(session: Session, tool_ids: list[int]) -> None:
    missing = []
    if tool_ids:
        found = {t.id for t in session.exec(select(Tool).where(Tool.id.in_(tool_ids))).all()}
        missing = [tid for tid in tool_ids if tid not in found]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"tool not found: {missing}",
        )


def _get_provider(session: Session, provider_id: int) -> Provider:
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    if not provider.enabled:
        raise HTTPException(
            status_code=400,
            detail=f"provider「{provider.name}」已禁用，请先启用",
        )
    return provider


def _to_out(row: Agent) -> AgentOut:
    return AgentOut(
        id=row.id,
        name=row.name,
        description=row.description,
        system_prompt=row.system_prompt,
        reasoning_mode=row.reasoning_mode,
        provider_id=row.provider_id,
        tool_ids=json.loads(row.tool_ids or "[]"),
        max_iterations=row.max_iterations,
        temperature=row.temperature,
        reasoning_effort=row.reasoning_effort,
    )


@router.get("")
def list_agents(session: Session = Depends(get_session)):
    return [_to_out(a) for a in session.exec(select(Agent)).all()]


@router.post("")
def create_agent_api(body: AgentCreate, session: Session = Depends(get_session)):
    if not session.get(Provider, body.provider_id):
        raise HTTPException(status_code=404, detail="provider not found")
    _check_tools(session, body.tool_ids)
    data = body.model_dump()
    data["tool_ids"] = json.dumps(data["tool_ids"])
    agent = Agent(**data)
    session.add(agent)
    session.commit()
    session.refresh(agent)
    return _to_out(agent)


@router.get("/{agent_id}")
def get_agent(agent_id: int, session: Session = Depends(get_session)):
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    return _to_out(row)


@router.patch("/{agent_id}")
def update_agent(agent_id: int, body: AgentUpdate, session: Session = Depends(get_session)):
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    data = body.model_dump(exclude_unset=True)
    if "provider_id" in data:
        _get_provider(session, data["provider_id"])
    if "tool_ids" in data:
        _check_tools(session, data["tool_ids"])
        data["tool_ids"] = json.dumps(data["tool_ids"])
    for field, value in data.items():
        setattr(row, field, value)
    session.add(row)
    session.commit()
    session.refresh(row)
    return _to_out(row)


@router.delete("/{agent_id}")
def delete_agent(agent_id: int, session: Session = Depends(get_session)):
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    wf_refs = []
    for wf in session.exec(select(Workflow)).all():
        if wf.orchestrator_agent_id == agent_id:
            wf_refs.append(f"编排器「{wf.name}」")
        elif agent_id in json.loads(wf.child_agent_ids or "[]"):
            wf_refs.append(f"子 Agent「{wf.name}」")
    if wf_refs:
        raise HTTPException(
            status_code=400,
            detail=f"agent 正被 Workflow（{'、'.join(wf_refs[:5])}）引用，请先解绑",
        )
    session.delete(row)
    session.commit()
    return {"ok": True}


@router.post("/{agent_id}/publish")
def publish_agent(agent_id: int, session: Session = Depends(get_session)):
    """发布：校验 provider 存在且启用，生成 share_token 并返回分享链接。"""
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    provider = session.get(Provider, row.provider_id)
    if not provider:
        raise HTTPException(status_code=400, detail="该 Agent 未配置有效模型供应商")
    if not provider.enabled:
        raise HTTPException(
            status_code=400,
            detail=f"provider「{provider.name}」已禁用，请先启用",
        )
    row.published = True
    if not row.share_token:
        row.share_token = uuid.uuid4().hex
    session.add(row)
    session.commit()
    return {"published": True, "share_url": f"/share/{row.share_token}"}


@router.post("/{agent_id}/unpublish")
def unpublish_agent(agent_id: int, session: Session = Depends(get_session)):
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    row.published = False
    row.share_token = None
    session.add(row)
    session.commit()
    return {"published": False}


@router.post("/{agent_id}/test")
async def test_agent(agent_id: int, body: ChatRequest, session: Session = Depends(get_session)):
    agent = session.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="agent not found")
    provider = _get_provider(session, agent.provider_id)
    llm = build_llm(
        provider.base_url,
        provider.api_key,
        provider.model_name,
        agent.temperature if agent.temperature is not None else provider.temperature_default,
        **resolve_reasoning(provider, agent),
    )
    try:
        async with load_tools_context(session, json.loads(agent.tool_ids or "[]")) as tools:
            graph = build_agent(
                agent.reasoning_mode, llm, tools, agent.system_prompt, agent.max_iterations
            )
            result = await graph.ainvoke(
                agent_input(agent.reasoning_mode, body.message),
                agent_config(agent.max_iterations),
            )
            return {"reply": agent_answer(agent.reasoning_mode, result)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"agent run failed: {exc_message(exc)}")
