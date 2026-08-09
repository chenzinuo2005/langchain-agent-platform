"""应用分享（P0-3）：元信息 / 分享对话（SSE）/ OpenAI 兼容端点。"""
import json
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from .chat import _get_agent_ctx, _merge_variables, _run_chat_stream
from ..db import get_session
from ..models import Agent
from ..schemas import ChatMessage

router = APIRouter(tags=["share"])

# 分享对话简单限流（进程内按 token 记录上次请求时间，间隔 <500ms 拒绝）
_share_last_ts: dict[str, float] = {}


class ShareChatRequest(BaseModel):
    message: str = Field(..., max_length=20000)   # 防超长输入爆 token（与 /api/chat 对齐）
    history: list[ChatMessage] = []
    variables: dict = {}


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    variables: dict = {}


# 分享/兼容端输入上限（防滥用）
MAX_HISTORY = 50   # history / messages 条数上限
MAX_MESSAGE_LEN = 20000   # 单条消息内容长度上限（与 ChatRequest.message 一致）


def _check_history_limit(history: list) -> None:
    """history / messages 条数上限校验（400 中文）。"""
    if len(history) > MAX_HISTORY:
        raise HTTPException(
            status_code=400,
            detail=f"history 条数不能超过 {MAX_HISTORY} 条",
        )


def _check_messages_limit(messages: list) -> None:
    """messages 条数与单条长度校验（400 中文）。"""
    if len(messages) > MAX_HISTORY:
        raise HTTPException(
            status_code=400,
            detail=f"messages 条数不能超过 {MAX_HISTORY} 条",
        )
    for m in messages:
        if len(m.content) > MAX_MESSAGE_LEN:
            raise HTTPException(
                status_code=400,
                detail=f"消息内容长度不能超过 {MAX_MESSAGE_LEN} 字符",
            )


def _get_agent_by_token(session: Session, token: str) -> Agent:
    agent = session.exec(
        select(Agent).where(Agent.share_token == token, Agent.published == True)  # noqa: E712
    ).first()
    if not agent:
        raise HTTPException(status_code=404, detail="分享链接无效或已撤销")
    return agent


def _sse_data(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _rate_limit(token: str) -> None:
    now = time.monotonic()
    # P2-1 防无界增长：条目超 1000 时顺带清理 60 秒前的过期条目（简单扫描）
    if len(_share_last_ts) > 1000:
        expired = [t for t, ts in _share_last_ts.items() if now - ts >= 60]
        for t in expired:
            _share_last_ts.pop(t, None)
    last = _share_last_ts.get(token)
    if last is not None and now - last < 0.5:
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    _share_last_ts[token] = now


@router.get("/api/share/{token}")
def share_meta(token: str, session: Session = Depends(get_session)):
    # 只读元信息（名称/描述）：不调 LLM、无任何成本，故不做限流。
    # 限流仅保留在真正消耗资源的 POST /api/share/{token}/chat 与
    # /api/v1/chat/completions。若此处限流，前端 React StrictMode
    # 开发模式下 effect 双执行（mount→unmount→remount）会使两次
    # 请求间隔 <500ms，第二次被 429 拒绝，导致分享页加载失败。
    agent = _get_agent_by_token(session, token)
    return {"name": agent.name, "description": agent.description}


@router.post("/api/share/{token}/chat")
async def share_chat(token: str, body: ShareChatRequest, session: Session = Depends(get_session)):
    agent = _get_agent_by_token(session, token)
    _rate_limit(token)
    _check_history_limit(body.history)
    _get_agent_ctx(session, agent)
    variables = _merge_variables(agent, body.variables, None)

    async def event_generator():
        # 分享对话不建会话、不持久化（persist=False）
        async for event, data in _run_chat_stream(
            agent, body, persist=False, conversation_id=None,
            variables=variables, session=session,
        ):
            yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    session: Session = Depends(get_session),
):
    """OpenAI 兼容：model 即 share_token（或 Authorization: Bearer <token>，model 优先）。"""
    token = body.model
    if not token:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="无效的访问令牌")
    try:
        agent = _get_agent_by_token(session, token)
    except HTTPException:
        raise HTTPException(status_code=401, detail="无效的访问令牌")
    _rate_limit(token)
    _get_agent_ctx(session, agent)

    if not body.messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")
    _check_messages_limit(body.messages)
    # 最后一条 user 消息作为本次输入，其余作为历史
    last = body.messages[-1]
    history = [ChatMessage(role=m.role, content=m.content) for m in body.messages[:-1]]
    compat = ShareChatRequest(message=last.content, history=history)
    # OpenAI 兼容体 variables 透传（可选，缺省 {}），与 share chat 端点一致地校验必填变量
    variables = _merge_variables(agent, body.variables or {}, None)
    chat_id = f"chatcmpl-{uuid.uuid4().hex}"

    if body.stream:
        async def event_generator():
            async for event, data in _run_chat_stream(
                agent, compat, persist=False, conversation_id=None,
                variables=variables, session=session,
            ):
                if event == "token":
                    payload = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "model": token,
                        "choices": [{"index": 0, "delta": {"content": data.get("content", "")}, "finish_reason": None}],
                    }
                    yield _sse_data(payload)
                elif event == "answer":
                    payload = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "model": token,
                        "choices": [{"index": 0, "delta": {"content": data.get("content", "")}, "finish_reason": None}],
                    }
                    yield _sse_data(payload)
                elif event == "error":
                    # P1-1 错误掩蔽：OpenAI 惯例 content_filter 帧 + [DONE]，不暴露内部错误
                    payload = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "model": token,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}],
                    }
                    yield _sse_data(payload)
                    yield "data: [DONE]\n\n"
                    return
            payload = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "model": token,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield _sse_data(payload)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # 非流式：收集全部事件，回复文本取 token 事件拼接或 answer 事件
    content = ""
    async for event, data in _run_chat_stream(
        agent, compat, persist=False, conversation_id=None,
        variables=variables, session=session,
    ):
        if event == "token":
            content += data.get("content", "")
        elif event == "answer":
            content = data.get("content", "")
        elif event == "error":
            # P1-1 错误掩蔽：OpenAI 兼容 error 结构 + 502
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": data.get("message", "生成失败"),
                        "type": "server_error",
                    }
                },
            )
    return {
        "id": chat_id,
        "object": "chat.completion",
        "model": token,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
