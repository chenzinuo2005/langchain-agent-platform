import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlmodel import Session

from ..core.agents.factory import agent_config, build_agent, plan_display
from ..core.exc import exc_message
from ..core.llm_factory import build_llm, resolve_reasoning
from ..core.locks import conv_lock_for, conv_lock_release
from ..core.persistence import get_saver
from ..core.tools.loader import load_tools_context
from ..core.usage import build_usage_handler, cost_for
from ..db import get_session
from ..models import Agent, Conversation, ConversationMessage, LLMCallLog, Provider, Trace, now
from ..schemas import ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])
logger = logging.getLogger(__name__)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _history_input(mode: str, message: str, history: list) -> dict:
    """把前端携带的历史拼进图输入（无 checkpointer 时的折中方案；有 checkpointer 时历史存于图状态）。"""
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


def _merge_variables(agent: Agent, body_variables: dict, conversation: Conversation | None) -> dict:
    """合并变量值并校验必填：body.variables 为基础，会话级 variables_json 非空则优先覆盖。

    agent.variables_json 是变量定义列表（含 required），仅用于必填校验。
    """
    merged: dict = {**(body_variables or {})}
    if conversation and conversation.variables_json and conversation.variables_json != "{}":
        try:
            merged = {**merged, **json.loads(conversation.variables_json)}
        except Exception:
            logger.warning("会话 %s 的 variables_json 解析失败，忽略会话级变量", conversation.id)
    missing = []
    try:
        defs = json.loads(agent.variables_json or "[]")
    except Exception:
        defs = []
    for item in defs:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if item.get("required") and name and not str(merged.get(name) or "").strip():
            missing.append(name)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"缺少必填变量: {'、'.join(missing)}",
        )
    return merged


def _apply_variables(prompt: str, variables: dict) -> str:
    """P1-5 变量注入：prompt 含 {name} 占位符且有值时用 str.format 替换；
    替换失败或没有占位符则降级为追加「当前用户变量」段落。

    P2-1 双花括号保护：prompt 中的 {{ }}（JSON 示例等）会被 str.format 折叠，
    替换前先把 {{/}} 换成临时占位符，替换完成后还原原样——保证变量注入与否
    时 LLM 收到的 prompt 完全一致，只有占位符本身被替换。
    """
    valuable = {k: v for k, v in variables.items() if v is not None and str(v) != ""}
    if not valuable:
        return prompt
    if any(f"{{{k}}}" in prompt for k in valuable):
        escaped = prompt.replace("{{", "\x01").replace("}}", "\x02")
        try:
            return escaped.format(**valuable).replace("\x01", "{{").replace("\x02", "}}")
        except (ValueError, KeyError):
            pass  # prompt 自带未配对花括号等情况 → 降级为追加段落
    lines = "\n".join(f"- {k}: {v}" for k, v in valuable.items())
    return f"{prompt}\n\n当前用户变量：\n{lines}"


def _get_agent_ctx(session: Session, agent: Agent) -> None:
    """校验 provider 存在且启用（404/400 中文），供 chat / share 复用。"""
    provider = session.get(Provider, agent.provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    if not provider.enabled:
        raise HTTPException(
            status_code=400,
            detail=f"provider「{provider.name}」已禁用，请先启用",
        )


def _build_llm(session: Session, agent: Agent):
    provider = session.get(Provider, agent.provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    return build_llm(
        provider.base_url,
        provider.api_key,
        provider.model_name,
        agent.temperature if agent.temperature is not None else provider.temperature_default,
        **resolve_reasoning(provider, agent),
    )


def _persist_turn(
    session: Session,
    agent: Agent,
    body,
    conversation_id: int,
    handler,
    status: str,
    error: str,
    final_content: str,
    total_latency_ms: int,
) -> None:
    """流结束后落库：会话消息（user 原文 + assistant 最终内容）+ 首轮标题 + Trace + LLMCallLog。

    全部失败仅 warning，绝不影响主流程。
    """
    conversation = session.get(Conversation, conversation_id)
    if not conversation:
        logger.warning("会话 %s 已不存在，跳过本轮落库", conversation_id)
        return
    if conversation.title == "":
        conversation.title = (body.message or "")[:20]
    # 会话级变量：仅在首次携带变量时写回（前端约定「无变量记录时弹出表单并存入会话」）
    if (conversation.variables_json or "{}") == "{}" and getattr(body, "variables", None):
        conversation.variables_json = json.dumps(body.variables, ensure_ascii=False)
    conversation.updated_at = now()
    session.add(conversation)
    session.add(ConversationMessage(conversation_id=conversation_id, role="user", content=body.message))
    if final_content:
        session.add(
            ConversationMessage(conversation_id=conversation_id, role="assistant", content=final_content)
        )
    prompt_tokens = sum(c.get("prompt_tokens", 0) for c in handler.calls)
    completion_tokens = sum(c.get("completion_tokens", 0) for c in handler.calls)
    trace = Trace(
        request_id=uuid.uuid4().hex,
        target_type="agent",
        target_id=agent.id,
        mode=agent.reasoning_mode,
        status=status,
        error=(error or "")[:2000],
        total_latency_ms=total_latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost=sum(cost_for(c.get("model", ""), c.get("prompt_tokens", 0), c.get("completion_tokens", 0)) for c in handler.calls),
    )
    session.add(trace)
    session.flush()
    for call in handler.calls:
        session.add(
            LLMCallLog(
                trace_id=trace.id,
                agent_id=agent.id,
                model=call.get("model", ""),
                prompt_tokens=call.get("prompt_tokens", 0),
                completion_tokens=call.get("completion_tokens", 0),
                latency_ms=call.get("latency_ms", 0),
                error=(call.get("error", "") or "")[:1000],
            )
        )
    session.commit()


async def _run_chat_stream(
    agent: Agent,
    body,
    *,
    persist: bool,
    conversation_id: int | None,
    variables: dict,
    session: Session,
    history: list | None = None,
):
    """单轮流式执行核心：yield (event, data) 事件对，事件集合与旧版完全一致。

    persist=True 时在流结束（done/error）后落库消息/标题/Trace/LLMCallLog；
    persist=False（分享等公开端点）不建会话、不持久化。
    """
    handler = build_usage_handler()
    start = time.monotonic()
    status = "failed"
    error = ""
    final_content = ""
    is_plan_execute = agent.reasoning_mode == "plan_execute"
    try:
        llm = _build_llm(session, agent)
        tool_ids = json.loads(agent.tool_ids or "[]")
        system_prompt = _apply_variables(agent.system_prompt, variables)
        async with load_tools_context(session, tool_ids) as tools:
            saver = await get_saver() if persist else None
            graph = build_agent(
                agent.reasoning_mode, llm, tools, system_prompt, agent.max_iterations,
                checkpointer=saver,
            )
            config = {**agent_config(agent.max_iterations)}
            if conversation_id is not None:
                config["configurable"] = {"thread_id": str(conversation_id)}
            config["callbacks"] = [handler]
            async for _ns, mode_name, value in graph.astream(
                _history_input(agent.reasoning_mode, body.message, body.history if history is None else history),
                config,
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
                        yield ("reasoning", {"content": reasoning})
                    if getattr(chunk, "content", None):
                        final_content += chunk.content
                        yield ("token", {"content": chunk.content})
                elif mode_name == "updates":
                    for node, update in _walk_subgraph(value):
                        if not update:
                            continue
                        if is_plan_execute:
                            if "plan" in update and update["plan"]:
                                yield ("plan", {"steps": plan_display(update["plan"])})
                            if "past_steps" in update and update["past_steps"]:
                                for task, result in update["past_steps"]:
                                    yield ("step", {"task": task, "result": str(result)[:500]})
                            if "response" in update:
                                final_content = str(update["response"])
                                yield ("answer", {"content": final_content})
                                continue
                        for msg in update.get("messages", []):
                            if getattr(msg, "tool_calls", None):
                                for tc in msg.tool_calls:
                                    yield ("tool_call", {"name": tc["name"], "args": tc.get("args", {})})
                            elif getattr(msg, "type", "") == "tool":
                                name = msg.name
                                yield ("tool_result", {"name": name, "output": msg.content})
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
                                            yield (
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
        status = "success"
        yield ("done", {})
    except Exception as exc:
        error = exc_message(exc)
        yield ("error", {"message": error})
    finally:
        if persist and conversation_id is not None:
            try:
                _persist_turn(
                    session, agent, body, conversation_id, handler,
                    status, error, final_content,
                    int((time.monotonic() - start) * 1000),
                )
            except Exception:
                logger.warning("会话/链路数据落库失败", exc_info=True)


@router.post("/{agent_id}")
async def chat(agent_id: int, body: ChatRequest, session: Session = Depends(get_session)):
    agent = session.get(Agent, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="agent not found")
    _get_agent_ctx(session, agent)
    # 会话解析：缺省自动创建会话；显式传入则校验存在且属于该 Agent
    if body.conversation_id is not None:
        conversation = session.get(Conversation, body.conversation_id)
        if not conversation or conversation.agent_id != agent_id:
            raise HTTPException(status_code=404, detail="会话不存在或不属于该 Agent")
        cid = body.conversation_id
    else:
        conversation = Conversation(agent_id=agent_id, title="")
        session.add(conversation)
        session.commit()
        session.refresh(conversation)
        cid = conversation.id
    variables = _merge_variables(agent, body.variables, conversation)
    # 带 conversation_id 时忽略 body.history：checkpointer 恢复的状态即完整历史，
    # 前端携带的最近 20 条 history 经 add_messages 按 message id 合并（不按内容去重）
    # 会与 checkpoint 恢复的消息叠加，导致旧消息逐轮翻倍；故此处置空，交由图状态恢复
    history = [] if body.conversation_id is not None else body.history

    # 同一会话串行：整个流式过程持锁，防止 checkpointer 状态被并发覆盖；
    # 归档（conversations.py）与续聊共用同一把锁 → 锁内校验 active 不会过期
    lock = conv_lock_for(cid)
    await lock.acquire()
    try:
        archived = session.get(Conversation, cid)
        if archived is not None and not archived.active:
            raise HTTPException(status_code=400, detail="会话已归档，请新建会话")
    except Exception:
        lock.release()
        conv_lock_release(cid)
        raise

    async def event_generator():
        try:
            async for event, data in _run_chat_stream(
                agent, body, persist=True, conversation_id=cid,
                variables=variables, session=session, history=history,
            ):
                yield _sse(event, data)
        finally:
            lock.release()
            conv_lock_release(cid)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
