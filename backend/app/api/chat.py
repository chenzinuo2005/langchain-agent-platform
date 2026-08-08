import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlmodel import Session

from ..core.agents.factory import agent_config, agent_input, build_agent, plan_display
from ..core.exc import exc_message
from ..core.llm_factory import build_llm, resolve_reasoning
from ..core.tools.loader import load_tools_context
from ..db import get_session
from ..models import Agent, Provider
from ..schemas import ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _history_input(mode: str, message: str, history: list) -> dict:
    """把前端携带的历史拼进图输入（MVP 无 checkpointer 的折中方案）。"""
    if mode == "plan_execute":
        ctx = "\n".join(
            f"{'用户' if m.role == 'user' else '助手'}: {m.content}" for m in history
        )
        question = f"{ctx}\n\n当前问题: {message}" if ctx else message
        return {"input": question}
    msgs = [(m.role, m.content) for m in history if m.role in ("user", "assistant")]
    msgs.append(("user", message))
    return {"messages": msgs}


def _walk_subgraph(update: dict) -> list[tuple[str, dict]]:
    """递归收集 updates 中的叶子节点更新，兼容 subgraphs=True 的嵌套结构。"""
    out: list[tuple[str, dict]] = []
    for node, val in update.items():
        if not isinstance(val, dict):
            continue
        if "__subgraph__" in val and isinstance(val["__subgraph__"], dict):
            out.extend(_walk_subgraph(val["__subgraph__"]))
        else:
            out.append((node, val))
    return out


@router.post("/{agent_id}")
async def chat(agent_id: int, body: ChatRequest, session: Session = Depends(get_session)):
    agent = session.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="agent not found")
    provider = session.get(Provider, agent.provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    if not provider.enabled:
        raise HTTPException(
            status_code=400,
            detail=f"provider「{provider.name}」已禁用，请先启用",
        )

    llm = build_llm(
        provider.base_url,
        provider.api_key,
        provider.model_name,
        agent.temperature if agent.temperature is not None else provider.temperature_default,
        **resolve_reasoning(provider, agent),
    )
    tool_ids = json.loads(agent.tool_ids or "[]")
    is_plan_execute = agent.reasoning_mode == "plan_execute"

    async def event_generator():
        try:
            async with load_tools_context(session, tool_ids) as tools:
                graph = build_agent(
                    agent.reasoning_mode, llm, tools, agent.system_prompt, agent.max_iterations
                )
                async for _ns, mode_name, value in graph.astream(
                    _history_input(agent.reasoning_mode, body.message, body.history),
                    agent_config(agent.max_iterations),
                    stream_mode=["messages", "updates"],
                    subgraphs=True,
                ):
                    if mode_name == "messages":
                        # plan_execute 模式下思维过程通过 plan/step/answer 事件汇报，
                        # 避免把规划器/执行器的原始输出直接拼进回复
                        if is_plan_execute:
                            continue
                        chunk, _metadata = value
                        if getattr(chunk, "type", "") == "tool":
                            continue   # 工具结果已由 tool_result 事件推送，避免重复
                        reasoning = getattr(chunk, "reasoning_content", None) or (
                            getattr(chunk, "additional_kwargs", {}) or {}
                        ).get("reasoning_content")
                        if reasoning:
                            yield _sse("reasoning", {"content": reasoning})
                        if getattr(chunk, "content", None):
                            yield _sse("token", {"content": chunk.content})
                    elif mode_name == "updates":
                        for node, update in _walk_subgraph(value):
                            if not update:
                                continue
                            if is_plan_execute:
                                if "plan" in update and update["plan"]:
                                    yield _sse(
                                        "plan",
                                        {"steps": plan_display(update["plan"])},
                                    )
                                if "past_steps" in update and update["past_steps"]:
                                    for task, result in update["past_steps"]:
                                        yield _sse(
                                            "step",
                                            {"task": task, "result": str(result)[:500]},
                                        )
                                if "response" in update:
                                    yield _sse("answer", {"content": str(update["response"])})
                                    continue
                            for msg in update.get("messages", []):
                                if getattr(msg, "tool_calls", None):
                                    for tc in msg.tool_calls:
                                        yield _sse("tool_call", {"name": tc["name"], "args": tc.get("args", {})})
                                elif getattr(msg, "type", "") == "tool":
                                    name = msg.name
                                    yield _sse("tool_result", {"name": name, "output": msg.content})
                                    if isinstance(name, str) and name.startswith("kb_search_"):
                                        try:
                                            payload = json.loads(msg.content)
                                            if isinstance(payload, dict) and "hits" in payload:
                                                top = [
                                                    {
                                                        "document_name": h.get("document_name"),
                                                        "chunk_index": h.get("chunk_index"),
                                                        "score": h.get("score"),
                                                        "snippet": (h.get("content") or "")[:120],
                                                    }
                                                    for h in payload["hits"][:3]
                                                ]
                                                yield _sse(
                                                    "kb_retrieval",
                                                    {
                                                        "dataset_id": payload.get("dataset_id"),
                                                        "dataset_name": payload.get("dataset_name"),
                                                        "query": payload.get("query"),
                                                        "hits": len(payload["hits"]),
                                                        "top_hits": top,
                                                    },
                                                )
                                        except Exception:
                                            pass   # 解析失败降级为普通 tool_result，不抛错
            yield _sse("done", {})
        except Exception as exc:
            yield _sse("error", {"message": exc_message(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
