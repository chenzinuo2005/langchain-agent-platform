"""应用分享（P0-3）：元信息 / 分享对话（SSE）/ OpenAI 兼容端点。"""
import json
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from .chat import _get_agent_ctx, _merge_variables, _run_chat_stream
from ..db import get_session
from ..models import Agent
from ..schemas import ChatMessage

router = APIRouter(tags=["share"])

# 分享对话简单限流（进程内按 token 记录上次请求时间，间隔 <500ms 拒绝）
_share_last_ts: dict[str, float] = {}


class ShareChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    variables: dict = {}


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    variables: dict = {}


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
    last = _share_last_ts.get(token)
    if last is not None and now - last < 0.5:
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    _share_last_ts[token] = now


@router.get("/api/share/{token}")
def share_meta(token: str, session: Session = Depends(get_session)):
    agent = _get_agent_by_token(session, token)
    return {"name": agent.name, "description": agent.description}


@router.post("/api/share/{token}/chat")
async def share_chat(token: str, body: ShareChatRequest, session: Session = Depends(get_session)):
    agent = _get_agent_by_token(session, token)
    _rate_limit(token)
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
    _get_agent_ctx(session, agent)

    if not body.messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")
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
            raise HTTPException(status_code=502, detail=data.get("message", "生成失败"))
    return {
        "id": chat_id,
        "object": "chat.completion",
        "model": token,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
