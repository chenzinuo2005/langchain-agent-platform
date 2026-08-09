import json
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text as sa_text
from sqlmodel import Session, delete, select

from ..core.agents.factory import (
    agent_answer,
    agent_config,
    agent_input,
    build_agent,
)
from ..core.llm_factory import build_llm, resolve_reasoning
from ..core.exc import exc_message
from ..core.persistence import get_saver
from ..core.tools.loader import load_tools_context
from ..db import get_session
from ..models import (
    Agent,
    Conversation,
    Dataset,
    EvalRun,
    LLMCallLog,
    PromptVersion,
    Provider,
    Tool,
    Workflow,
)
from ..schemas import AgentCreate, AgentOut, AgentUpdate, ChatRequest

router = APIRouter(prefix="/api/agents", tags=["agents"])
logger = logging.getLogger(__name__)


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
        variables=json.loads(row.variables_json or "[]"),
        published=row.published,
        share_token=row.share_token,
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
    data["variables_json"] = json.dumps(body.variables or [])
    del data["variables"]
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
    if "variables" in data:
        data["variables_json"] = json.dumps(data["variables"])
        del data["variables"]
    for field, value in data.items():
        setattr(row, field, value)
    session.add(row)
    session.commit()
    session.refresh(row)
    return _to_out(row)


@router.delete("/{agent_id}")
async def delete_agent(agent_id: int, session: Session = Depends(get_session)):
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
    # P2-2 级联清理（旧库无 FK 兜底，新库 FK 双写无害）：
    # 会话先归档（active=False，保留消息历史）并删除其 checkpointer 线程（try/except 兜底），
    # 再显式删除 evalrun / promptversion / llmcalllog（llmcalllog 无 agent 外键，新库也需显式删）
    conversations = session.exec(
        select(Conversation).where(Conversation.agent_id == agent_id)
    ).all()
    for conv in conversations:
        conv.active = False
        session.add(conv)
        try:
            saver = await get_saver()
            await saver.adelete_thread(str(conv.id))
        except Exception as exc:
            logger.warning("删除会话 %s 的 checkpoint 失败: %s", conv.id, exc)
    session.exec(delete(EvalRun).where(EvalRun.agent_id == agent_id))
    session.exec(delete(PromptVersion).where(PromptVersion.agent_id == agent_id))
    # 旧库可能无 llmcalllog 表，先探测再删
    if session.exec(
        sa_text("SELECT name FROM sqlite_master WHERE type='table' AND name='llmcalllog'")
    ).first():
        session.exec(delete(LLMCallLog).where(LLMCallLog.agent_id == agent_id))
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


# ---------------------------------------------------------------------------
# P1-6 导入导出
# ---------------------------------------------------------------------------
def _agent_meta(row: Agent) -> dict:
    """Agent 元信息（不含 provider/tools 细节），workflow 导出复用。"""
    return {
        "name": row.name,
        "description": row.description,
        "reasoning_mode": row.reasoning_mode,
        "system_prompt": row.system_prompt,
        "max_iterations": row.max_iterations,
        "temperature": row.temperature,
        "reasoning_effort": row.reasoning_effort,
        "variables": json.loads(row.variables_json or "[]"),
    }


@router.get("/{agent_id}/export")
def export_agent(agent_id: int, session: Session = Depends(get_session)):
    """导出 Agent 配置（不含 api_key / enabled / 发布状态），供跨环境迁移。"""
    row = session.get(Agent, agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="agent not found")
    provider = session.get(Provider, row.provider_id)
    tools = []
    for tid in json.loads(row.tool_ids or "[]"):
        tool = session.get(Tool, tid)
        if not tool:
            continue   # 工具已被删除时防御性跳过，不拖垮导出
        tools.append(
            {
                "name": tool.name,
                "tool_type": tool.tool_type,
                "config_json": json.loads(tool.config_json or "{}"),
            }
        )
    return {
        "schema_version": 1,
        "type": "agent",
        "name": row.name,
        "description": row.description,
        "system_prompt": row.system_prompt,
        "reasoning_mode": row.reasoning_mode,
        "variables": json.loads(row.variables_json or "[]"),
        "max_iterations": row.max_iterations,
        "temperature": row.temperature,
        "reasoning_effort": row.reasoning_effort,
        "provider": {
            "name": provider.name if provider else "",
            "provider_type": provider.provider_type if provider else "custom",
            "base_url": provider.base_url if provider else "",
            "model_name": provider.model_name if provider else "",
        },
        "tools": tools,
    }


def _match_provider(session: Session, payload: object) -> Provider:
    """按 (base_url, model_name, provider_type) 匹配现有 Provider；失败 409 中文并列出缺失项。"""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(status_code=409, detail="导入数据中 provider 格式不合法")
    name = str(payload.get("name") or "").strip()
    base_url = str(payload.get("base_url") or "").strip()
    model_name = str(payload.get("model_name") or "").strip()
    provider_type = payload.get("provider_type") or "custom"
    missing = [
        label
        for label, val in (("name", name), ("base_url", base_url), ("model_name", model_name))
        if not val
    ]
    if missing:
        raise HTTPException(
            status_code=409,
            detail="请先配置对应模型 Provider（name/base_url/model_name），当前缺少：" + "、".join(missing),
        )
    existing = session.exec(
        select(Provider).where(
            Provider.base_url == base_url,
            Provider.model_name == model_name,
            Provider.provider_type == provider_type,
        )
    ).first()
    if not existing:
        raise HTTPException(
            status_code=409,
            detail=(
                f"未找到匹配的模型 Provider（name={name}、base_url={base_url}、"
                f"model_name={model_name}），请先配置对应模型 Provider（name/base_url/model_name）"
            ),
        )
    return existing


def _match_or_create_tool(session: Session, item: object) -> Tool:
    """工具按 (name, tool_type) 查重：已有则复用（不更新配置），否则新建（enabled=True）。"""
    if not isinstance(item, dict):
        raise HTTPException(status_code=400, detail="工具定义必须是对象")
    name = (item.get("name") or "").strip()
    tool_type = item.get("tool_type") or ""
    if not name or tool_type not in ("builtin", "mcp", "openapi", "dataset"):
        raise HTTPException(
            status_code=400,
            detail=f"工具定义不合法（name={name!r}, tool_type={tool_type!r}），无法导入",
        )
    existing = session.exec(
        select(Tool).where(Tool.name == name, Tool.tool_type == tool_type)
    ).first()
    if existing:
        return existing   # 同名同类型复用，不更新配置
    config = item.get("config_json") or {}
    if not isinstance(config, dict):
        raise HTTPException(status_code=400, detail=f"工具「{name}」的 config_json 必须是对象")
    if tool_type == "dataset":
        dataset_id = config.get("dataset_id")
        if not isinstance(dataset_id, int) or not session.get(Dataset, dataset_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"工具「{name}」引用的知识库不存在（dataset_id={dataset_id}），"
                    "请先导入对应知识库"
                ),
            )
    tool = Tool(
        name=name,
        description=item.get("description") or "",
        tool_type=tool_type,
        config_json=json.dumps(config, ensure_ascii=False),
        enabled=True,
    )
    session.add(tool)
    session.flush()   # 事务内取 id，最终随 Agent 一次 commit，失败整体回滚
    return tool


@router.post("/import")
def import_agent(body: dict, session: Session = Depends(get_session)):
    """导入 Agent（P1-6）：Provider 匹配 + Tool 查重复用 + 创建 Agent，单事务失败回滚。"""
    try:
        if body.get("schema_version") != 1:
            raise HTTPException(status_code=400, detail="不支持的 schema_version（当前仅支持 1）")
        if body.get("type") != "agent":
            raise HTTPException(status_code=400, detail="导入类型必须是 agent")

        # P1-3 反序列化类型校验（错误 400 中文，防注入非法配置）
        reasoning_mode = body.get("reasoning_mode") or "tool_calling"
        if reasoning_mode not in ("tool_calling", "react", "plan_execute"):
            raise HTTPException(
                status_code=400,
                detail=f"reasoning_mode 不合法（必须是 tool_calling/react/plan_execute，当前为 {reasoning_mode!r}）",
            )
        raw_temperature = body.get("temperature")
        if raw_temperature is not None and (
            isinstance(raw_temperature, bool)
            or not isinstance(raw_temperature, (int, float))
        ):
            raise HTTPException(status_code=400, detail="temperature 必须是数字或 null")
        raw_max_iterations = body.get("max_iterations")
        if raw_max_iterations is None:
            max_iterations = 10
        elif (
            isinstance(raw_max_iterations, bool)
            or not isinstance(raw_max_iterations, int)
            or not (1 <= raw_max_iterations <= 50)
        ):
            raise HTTPException(
                status_code=400,
                detail=f"max_iterations 必须是 1~50 的整数（当前为 {raw_max_iterations!r}）",
            )
        else:
            max_iterations = raw_max_iterations
        raw_variables = body.get("variables")
        if raw_variables is None:
            variables: list = []
        elif not isinstance(raw_variables, list):
            raise HTTPException(status_code=400, detail="variables 必须是数组")
        else:
            for item in raw_variables:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise HTTPException(
                        status_code=400,
                        detail="variables 的每个元素必须是对象且包含字符串 name",
                    )
            variables = raw_variables

        provider = _match_provider(session, body.get("provider"))
        raw_tools = body.get("tools") or []
        if not isinstance(raw_tools, list):
            raise HTTPException(status_code=400, detail="tools 必须是数组")
        tool_ids = [_match_or_create_tool(session, item).id for item in raw_tools]

        agent = Agent(
            name=body.get("name") or "导入Agent",
            description=body.get("description") or "",
            system_prompt=body.get("system_prompt") or "",
            reasoning_mode=reasoning_mode,
            provider_id=provider.id,
            tool_ids=json.dumps(tool_ids),
            max_iterations=max_iterations,
            temperature=raw_temperature,
            reasoning_effort=body.get("reasoning_effort"),
            variables_json=json.dumps(variables, ensure_ascii=False),
        )
        session.add(agent)
        session.commit()
        session.refresh(agent)
        return {"id": agent.id, "name": agent.name}
    except HTTPException:
        session.rollback()   # 失败整体回滚（含已 flush 的新建工具）
        raise
