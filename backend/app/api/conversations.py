"""会话管理（P0-1）：创建 / 列表（含消息数）/ 历史消息 / 归档删除。"""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select, func

from ..core.locks import conv_lock_for
from ..core.persistence import get_saver
from ..db import get_session
from ..models import Agent, Conversation, ConversationMessage

router = APIRouter(tags=["conversations"])
logger = logging.getLogger(__name__)


def _conv_out(row: Conversation) -> dict:
    return {
        "id": row.id,
        "agent_id": row.agent_id,
        "title": row.title,
        "variables": json.loads(row.variables_json or "{}"),
        "active": row.active,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


@router.post("/api/conversations")
def create_conversation(body: dict, session: Session = Depends(get_session)):
    agent_id = body.get("agent_id")
    if not agent_id or not session.get(Agent, agent_id):
        raise HTTPException(status_code=404, detail="agent not found")
    conv = Conversation(agent_id=agent_id, title="")
    session.add(conv)
    session.commit()
    session.refresh(conv)
    return _conv_out(conv)


@router.get("/api/agents/{agent_id}/conversations")
def list_conversations(agent_id: int, session: Session = Depends(get_session)):
    rows = session.exec(
        select(Conversation, func.count(ConversationMessage.id))
        .outerjoin(ConversationMessage, ConversationMessage.conversation_id == Conversation.id)
        .where(Conversation.agent_id == agent_id, Conversation.active == True)  # noqa: E712
        .group_by(Conversation.id)
        .order_by(Conversation.updated_at.desc())
    ).all()
    return [
        {**_conv_out(conv), "message_count": msg_count}
        for conv, msg_count in rows
    ]


@router.get("/api/conversations/{conversation_id}/messages")
def list_conversation_messages(conversation_id: int, session: Session = Depends(get_session)):
    if not session.get(Conversation, conversation_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    rows = session.exec(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.created_at.asc())
    ).all()
    return [
        {
            "id": m.id,
            "conversation_id": m.conversation_id,
            "role": m.role,
            "content": m.content,
            "created_at": m.created_at,
        }
        for m in rows
    ]


@router.delete("/api/conversations/{conversation_id}")
async def archive_conversation(conversation_id: int, session: Session = Depends(get_session)):
    # 与进行中的聊天流互斥（chat.py 同锁）：归档期间不会有新的流式写，
    # 已归档会话的续聊在锁内被 400 拒绝 → 不会出现「归档后继续写」
    async with conv_lock_for(conversation_id):
        conv = session.get(Conversation, conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="会话不存在")
        conv.active = False
        session.add(conv)
        session.commit()
        # 删除 checkpointer 的线程状态（失败仅记日志，不影响归档结果）
        try:
            saver = await get_saver()
            await saver.adelete_thread(str(conversation_id))
        except Exception as exc:
            logger.warning("删除会话 %s 的 checkpoint 失败: %s", conversation_id, exc)
    return {"ok": True}
