import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from langchain_core.tools import BaseTool, StructuredTool
from sqlmodel import Session

from ..models import Agent, LLMCallLog, Provider, Trace, Workflow
from .agents.factory import agent_answer, agent_input, build_agent, plan_display
from .exc import exc_message
from .llm_factory import build_llm, resolve_reasoning
from .tools.loader import load_tools_context
from .usage import cost_for

logger = logging.getLogger(__name__)

DEFAULT_SUPERVISOR_PROMPT = (
    "你是多 Agent 任务编排器。根据用户的总体目标，把任务拆解并派遣给最合适的专家助手。\n"
    "规则：\n"
    "1. 每次派遣的任务描述必须明确、独立、可执行；\n"
    "2. 相互独立的任务可以并行：同一轮回复中同时调用多个助手（一次包含多个工具调用）；\n"
    "3. 依赖前置结果的任务，必须等前置助手返回后再派遣；\n"
    "4. 收到全部必要结果后，基于真实结果直接回答用户，不要继续无意义的派遣；\n"
    "5. 最终回答必须严格基于助手返回的真实结果，不要编造助手没有做过的计算。"
)

SUB_AGENT_TIMEOUT = 300.0   # 单个子 Agent 执行超时（秒）
MAX_SUB_AGENT_CONCURRENCY = 3   # 同时运行的最大子 Agent 数（ToolNode 会并行执行工具）


def _safe_tool_name(agent_id: int, name: str) -> str:
    """生成合法且唯一的工具名：保留可读 slug，id 保证唯一。"""
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name).strip("_")
    if not slug:
        slug = "agent"
    return f"agent_{agent_id}_{slug}"


def _make_sub_agent_run(graph, mode: str, sem: asyncio.Semaphore, budget: dict):
    async def run(task: str) -> str:
        if budget["left"] <= 0:
            return "（子 Agent 调用次数预算已用尽，请基于已有结果直接回答用户）"
        budget["left"] -= 1
        try:
            async with sem:
                result = await asyncio.wait_for(
                    graph.ainvoke(agent_input(mode, task)), timeout=SUB_AGENT_TIMEOUT
                )
            return agent_answer(mode, result) or "（助手无输出）"
        except asyncio.TimeoutError:
            return "（执行超时，未返回结果）"
        except Exception as exc:
            return f"（执行失败: {exc_message(exc)}）"
    return run


def _sub_agent_description(agent: Agent, tool_descs: str) -> str:
    base = agent.description or agent.name
    extra = f"。可用工具: {tool_descs}" if tool_descs else ""
    return (
        base
        + extra
        + "。你是一个可独立完成整个子任务的专家助手：收到任务后直接执行并返回最终结果。"
    )


def persist_workflow_trace(
    session: Session,
    workflow: Workflow,
    orch: Agent,
    handler,
    status: str,
    error: str,
    total_latency_ms: int,
) -> None:
    """workflow 流结束（done/error）后写 Trace + LLMCallLog（P0-2 埋点）。

    target_type="workflow"、target_id=wf.id、mode=编排器推理模式；token 汇总 +
    cost 按 cost_for 逐条累加。调用方负责 try/except：写库失败仅 warning 不崩主流程。

    P1-5 归因说明（已实测）：顶层 astream 的 callbacks 经 langgraph 的 config
    contextvar 传播到子 Agent（工具内 graph.ainvoke）与编排器全部 LLM 调用，
    handler.calls 已含子层调用；所有 LLM 调用统一归因到 orch.id（子调用按
    agent 细分归因为可选优化，暂不实施）。
    """
    prompt_tokens = sum(c.get("prompt_tokens", 0) for c in handler.calls)
    completion_tokens = sum(c.get("completion_tokens", 0) for c in handler.calls)
    trace = Trace(
        request_id=uuid.uuid4().hex,
        target_type="workflow",
        target_id=workflow.id,
        mode=orch.reasoning_mode,
        status=status,
        error=(error or "")[:2000],
        total_latency_ms=total_latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost=sum(
            cost_for(c.get("model", ""), c.get("prompt_tokens", 0), c.get("completion_tokens", 0))
            for c in handler.calls
        ),
    )
    session.add(trace)
    session.flush()
    for call in handler.calls:
        session.add(
            LLMCallLog(
                trace_id=trace.id,
                agent_id=orch.id,
                model=call.get("model", ""),
                prompt_tokens=call.get("prompt_tokens", 0),
                completion_tokens=call.get("completion_tokens", 0),
                latency_ms=call.get("latency_ms", 0),
                error=(call.get("error", "") or "")[:1000],
            )
        )
    session.commit()


@asynccontextmanager
async def load_workflow_supervisor(
    workflow: Workflow, session: Session
) -> AsyncIterator[object]:
    """构建编排图：子 Agent 各自构建为可调度工具，MCP 连接在退出时统一关闭。"""
    async with AsyncExitStack() as stack:
        orch = session.get(Agent, workflow.orchestrator_agent_id)
        if not orch:
            raise ValueError("编排 Agent 不存在或已被删除")
        orch_provider = session.get(Provider, orch.provider_id)
        if not orch_provider:
            raise ValueError(f"编排 Agent「{orch.name}」的模型 Provider 不存在")
        if not orch_provider.enabled:
            raise ValueError(f"编排 Agent「{orch.name}」的模型 Provider 已禁用")

        sem = asyncio.Semaphore(MAX_SUB_AGENT_CONCURRENCY)
        budget = {"left": workflow.max_sub_agent_calls}

        child_ids = json.loads(workflow.child_agent_ids or "[]")
        sub_tools: list[BaseTool] = []
        for aid in child_ids:
            agent = session.get(Agent, aid)
            if not agent:
                raise ValueError(f"子 Agent(id={aid}) 不存在或已被删除")
            provider = session.get(Provider, agent.provider_id)
            if not provider:
                raise ValueError(f"子 Agent「{agent.name}」的模型 Provider 不存在")
            if not provider.enabled:
                raise ValueError(f"子 Agent「{agent.name}」的模型 Provider 已禁用")
            llm = build_llm(
                provider.base_url,
                provider.api_key,
                provider.model_name,
                agent.temperature if agent.temperature is not None else provider.temperature_default,
                **resolve_reasoning(provider, agent),
            )
            agent_tools = await stack.enter_async_context(
                load_tools_context(session, json.loads(agent.tool_ids or "[]"))
            )
            graph = build_agent(
                agent.reasoning_mode,
                llm,
                agent_tools,
                agent.system_prompt,
                agent.max_iterations,
            )
            tool_name = _safe_tool_name(agent.id, agent.name)
            tool_descs = "; ".join(
                f"{t.name}({t.description or '无描述'})" for t in agent_tools[:20]
            )
            description = _sub_agent_description(agent, tool_descs)
            run_fn = _make_sub_agent_run(graph, agent.reasoning_mode, sem, budget)
            sub_tools.append(
                StructuredTool.from_function(
                    func=None,
                    coroutine=run_fn,
                    name=tool_name,
                    description=description,
                    args_schema={
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "要交给该助手执行的子任务",
                            }
                        },
                        "required": ["task"],
                    },
                    handle_tool_error=True,
                )
            )

        sup_llm = build_llm(
            orch_provider.base_url,
            orch_provider.api_key,
            orch_provider.model_name,
            orch.temperature if orch.temperature is not None else orch_provider.temperature_default,
            **resolve_reasoning(orch_provider, orch),
        )
        orch_tools = await stack.enter_async_context(
            load_tools_context(session, json.loads(orch.tool_ids or "[]"))
        )
        # 按编排器自己的推理模式构建编排图（tool_calling/react/plan_execute 均可编排）
        supervisor = build_agent(
            orch.reasoning_mode,
            sup_llm,
            [*sub_tools, *orch_tools],
            orch.system_prompt or DEFAULT_SUPERVISOR_PROMPT,
            orch.max_iterations,
        )
        yield supervisor
