"""聊天域测试（P0-1 会话持久化 + P1-5 变量注入）。"""
import asyncio
import json

import pytest
from sqlalchemy import text as sa_text
from sqlmodel import Session, select

from conftest import make_agent, make_provider
from app.db import engine
from app.models import Agent, Conversation, LLMCallLog, Trace

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


@pytest.fixture(autouse=True)
def clean_chat_domain():
    """conftest 只清业务表；trace/llm_call_log/checkpoints 无 agent 外键会跨用例残留，
    且 agent id 每用例从 1 重新开始，必须在本域用例前清空。"""
    with engine.begin() as conn:
        for t in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "llm_call_log", "trace"):
            try:
                conn.execute(sa_text(f"DELETE FROM {t}"))
            except Exception:
                pass
    yield


def _set_agent_variables(client, agent_id, defs):
    """创建接口已支持 variables 序列化（P1-5 已修复）；此处直接写库补变量定义，便于测试。"""
    with Session(engine) as session:
        row = session.get(Agent, agent_id)
        row.variables_json = json.dumps(defs, ensure_ascii=False)
        session.add(row)
        session.commit()


class _MemoryChatModel(BaseChatModel):
    """可感知上下文的假模型：回复「上下文N条; 首条: xxx」，用于两轮续接断言。"""

    @property
    def _llm_type(self):
        return "fake-memory-chat"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._answer(messages)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        result = self._answer(messages)
        if run_manager is not None:
            for tok in result.generations[0].message.content:
                await run_manager.on_llm_new_token(tok)
        return result

    def _answer(self, messages):
        users = [str(m.content) for m in messages if getattr(m, "type", "") == "human"]
        content = f"上下文{len(users)}条; 首条: {users[0] if users else '无'}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


class _EchoSystemChatModel(_MemoryChatModel):
    """把注入后的 system prompt 回显在回复里，供变量替换断言。"""

    def _answer(self, messages):
        sys_msg = next(
            (str(m.content) for m in messages if getattr(m, "type", "") == "system"), ""
        )
        content = f"系统提示: {sys_msg}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _count_memory(client, monkeypatch):
    monkeypatch.setattr("app.api.chat.build_llm", lambda *a, **k: _MemoryChatModel())


def _count_echo(client, monkeypatch):
    monkeypatch.setattr("app.api.chat.build_llm", lambda *a, **k: _EchoSystemChatModel())


# ---------------------------------------------------------------------------
# 会话创建 / 列表 / 消息
# ---------------------------------------------------------------------------
def test_conversation_create_and_list(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="会话Agent")
    # agent 不存在 → 404
    assert client.post("/api/conversations", json={"agent_id": 999}).status_code == 404
    resp = client.post("/api/conversations", json={"agent_id": agent["id"]})
    assert resp.status_code == 200
    conv = resp.json()
    assert conv["agent_id"] == agent["id"]
    assert conv["title"] == ""
    assert conv["active"] is True
    assert conv["variables"] == {}
    rows = client.get(f"/api/agents/{agent['id']}/conversations").json()
    assert [r["id"] for r in rows] == [conv["id"]]
    assert rows[0]["message_count"] == 0
    # 消息端点：空列表
    assert client.get(f"/api/conversations/{conv['id']}/messages").json() == []
    # 不存在的会话 → 404
    assert client.get("/api/conversations/999/messages").status_code == 404


def test_chat_auto_create_conversation(client, fake_chat_llm):
    """不传 conversation_id → 自动创建会话并落库消息。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="自动会话")
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "第一轮你好啊"})
    assert resp.status_code == 200
    assert "event: done" in resp.text
    rows = client.get(f"/api/agents/{agent['id']}/conversations").json()
    assert len(rows) == 1
    assert rows[0]["title"] == "第一轮你好啊"[:20]
    assert rows[0]["message_count"] == 2
    msgs = client.get(f"/api/conversations/{rows[0]['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == "第一轮你好啊"


def test_conversation_list_order_by_updated_at(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="排序Agent")
    c1 = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    # 两次自动创建会话（各带一轮对话）
    client.post(f"/api/chat/{agent['id']}", json={"message": "第二轮"})
    client.post(f"/api/chat/{agent['id']}", json={"message": "第三轮"})
    rows = client.get(f"/api/agents/{agent['id']}/conversations").json()
    assert len(rows) == 3
    assert rows[0]["message_count"] == 2
    assert rows[0]["title"] == "第三轮"
    assert rows[2]["id"] == c1["id"]
    # 其他 agent 的会话不混入
    p2 = make_provider(client, name="另一家")
    other = make_agent(client, p2["id"], name="其他Agent")
    client.post(f"/api/conversations", json={"agent_id": other["id"]})
    assert len(client.get(f"/api/agents/{agent['id']}/conversations").json()) == 3


# ---------------------------------------------------------------------------
# 两轮续接（checkpointer）
# ---------------------------------------------------------------------------
def test_two_round_continuation(client, monkeypatch):
    """第二轮应感知第一轮上下文（checkpointer 恢复 messages 通道）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="续接Agent")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    _count_memory(client, monkeypatch)
    resp1 = client.post(
        f"/api/chat/{agent['id']}", json={"message": "第一轮", "conversation_id": conv["id"]}
    )
    assert resp1.status_code == 200
    assert "上下文1条" in resp1.text
    resp2 = client.post(
        f"/api/chat/{agent['id']}", json={"message": "第二轮", "conversation_id": conv["id"]}
    )
    assert resp2.status_code == 200
    assert "上下文2条" in resp2.text
    assert "第一轮" in resp2.text
    # 消息四行：user/assistant/user/assistant
    msgs = client.get(f"/api/conversations/{conv['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == "第二轮"
    rows = client.get(f"/api/agents/{agent['id']}/conversations").json()
    assert rows[0]["message_count"] == 4
    assert rows[0]["title"] == "第一轮"
    # Trace + LLMCallLog 落库
    with Session(engine) as session:
        traces = session.exec(select(Trace).where(Trace.target_id == agent["id"])).all()
        assert len(traces) == 2
        assert all(t.status == "success" for t in traces)
        assert all(t.target_type == "agent" for t in traces)
        logs = session.exec(select(LLMCallLog).where(LLMCallLog.agent_id == agent["id"])).all()
        assert len(logs) == 2


def test_two_round_continuation_plan_execute(client, monkeypatch):
    """plan_execute 模式第二轮同样能感知第一轮（past_steps/input 恢复）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="规划续接", reasoning_mode="plan_execute")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    _count_memory(client, monkeypatch)
    resp1 = client.post(
        f"/api/chat/{agent['id']}", json={"message": "第一轮", "conversation_id": conv["id"]}
    )
    assert resp1.status_code == 200
    assert "event: answer" in resp1.text
    resp2 = client.post(
        f"/api/chat/{agent['id']}", json={"message": "第二轮", "conversation_id": conv["id"]}
    )
    assert resp2.status_code == 200
    assert "event: answer" in resp2.text
    assert "上下文" in resp2.text
    msgs = client.get(f"/api/conversations/{conv['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]


class _RecordingChatModel(_MemoryChatModel):
    """记录每次模型调用收到的 messages 列表，用于断言图输入无重复消息。"""

    def __init__(self):
        super().__init__()
        # BaseChatModel 是 pydantic 模型，普通赋值会被字段校验拦截，需绕过
        object.__setattr__(self, "calls", [])

    def _answer(self, messages):
        self.calls.append(list(messages))
        return super()._answer(messages)


def _human_contents(messages) -> list[str]:
    return [str(m.content) for m in messages if getattr(m, "type", "") == "human"]


def test_chat_ignores_history_when_conversation_id(client, monkeypatch):
    """带 conversation_id 时忽略 body.history（P0：checkpoint 已含完整历史，
    避免 add_messages 按 message id 叠加导致旧消息翻倍）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="去重Agent")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    model = _RecordingChatModel()
    monkeypatch.setattr("app.api.chat.build_llm", lambda *a, **k: model)
    resp1 = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "conversation_id": conv["id"], "history": []},
    )
    assert resp1.status_code == 200
    assert "上下文1条" in resp1.text
    # 第二轮：前端仍携带含第一轮消息的 history，但后端应忽略，只叠加当前轮「继续」
    resp2 = client.post(
        f"/api/chat/{agent['id']}",
        json={
            "message": "继续",
            "conversation_id": conv["id"],
            "history": [{"role": "user", "content": "你好"}],
        },
    )
    assert resp2.status_code == 200
    assert "上下文2条" in resp2.text
    # 模型收到的第二轮输入：u1 只出现一次，无重复叠加
    assert len(model.calls) == 2
    assert _human_contents(model.calls[1]) == ["你好", "继续"]


def test_chat_history_used_without_conversation_id(client, monkeypatch):
    """不传 conversation_id 时 body.history 仍生效（现状行为不变）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="无会话历史Agent")
    model = _RecordingChatModel()
    monkeypatch.setattr("app.api.chat.build_llm", lambda *a, **k: model)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={
            "message": "继续",
            "history": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "收到"}],
        },
    )
    assert resp.status_code == 200
    assert "上下文2条" in resp.text
    assert _human_contents(model.calls[0]) == ["你好", "继续"]


# ---------------------------------------------------------------------------
# 会话归属校验 / 归档
# ---------------------------------------------------------------------------
def test_chat_conversation_belongs_to_agent(client, fake_chat_llm):
    p = make_provider(client)
    a1 = make_agent(client, p["id"], name="Agent甲")
    a2 = make_agent(client, p["id"], name="Agent乙")
    conv = client.post("/api/conversations", json={"agent_id": a1["id"]}).json()
    resp = client.post(
        f"/api/chat/{a2['id']}", json={"message": "你好", "conversation_id": conv["id"]}
    )
    assert resp.status_code == 404
    assert "会话不存在" in resp.json()["detail"]
    resp = client.post(f"/api/chat/{a1['id']}", json={"message": "你好", "conversation_id": 999})
    assert resp.status_code == 404


def test_conversation_archive(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="归档Agent")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    resp = client.post(
        f"/api/chat/{agent['id']}", json={"message": "聊一句", "conversation_id": conv["id"]}
    )
    assert resp.status_code == 200
    # 归档后从列表消失，但消息仍可读
    assert client.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}
    rows = client.get(f"/api/agents/{agent['id']}/conversations").json()
    assert rows == []
    msgs = client.get(f"/api/conversations/{conv['id']}/messages").json()
    assert len(msgs) == 2
    # 重复归档 → 仍存在（active=False），幂等返回 ok；checkpointer 线程已删
    assert client.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}
    with Session(engine) as session:
        assert session.get(Conversation, conv["id"]).active is False


def test_chat_after_archive_400(client, fake_chat_llm):
    """P1-4 归档后拒绝续聊：会话 active=False → 400 中文（锁内校验，与归档互斥）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="归档拒绝续聊")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    resp = client.post(
        f"/api/chat/{agent['id']}", json={"message": "聊一句", "conversation_id": conv["id"]}
    )
    assert resp.status_code == 200
    assert client.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}
    resp = client.post(
        f"/api/chat/{agent['id']}", json={"message": "还想聊", "conversation_id": conv["id"]}
    )
    assert resp.status_code == 400
    assert "会话已归档" in resp.json()["detail"]
    # 归档后不落库新消息
    msgs = client.get(f"/api/conversations/{conv['id']}/messages").json()
    assert len(msgs) == 2


def test_chat_error_writes_failed_trace(client):
    """图内异常 → error 事件 + Trace status=failed。"""
    p = make_provider(client)
    bad_tool = client.post(
        "/api/tools",
        json={"name": "坏工具", "tool_type": "mcp", "config_json": {"transport": "sse"}},
    ).json()
    agent = make_agent(client, p["id"], name="带坏工具", tool_ids=[bad_tool["id"]])
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 200
    assert "event: error" in resp.text
    with Session(engine) as session:
        traces = session.exec(select(Trace).where(Trace.target_id == agent["id"])).all()
        assert len(traces) == 1
        assert traces[0].status == "failed"
        assert traces[0].error != ""


# ---------------------------------------------------------------------------
# P1-5 变量注入
# ---------------------------------------------------------------------------
def test_chat_variables_required_422(client, monkeypatch):
    p = make_provider(client)
    agent = make_agent(
        client, p["id"], name="变量Agent",
        system_prompt="客户是{customer_name}，请回答",
    )
    _set_agent_variables(client, agent["id"], [{"name": "customer_name", "label": "客户名", "required": True}])
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 422
    assert "缺少必填变量: customer_name" in resp.json()["detail"]
    # 提供变量 → 占位符被替换进 system prompt
    _count_echo(client, monkeypatch)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "variables": {"customer_name": "张三"}},
    )
    assert resp.status_code == 200
    assert "客户是张三" in resp.text
    # 变量写回会话（首次提供时）
    conv_id = client.get(f"/api/agents/{agent['id']}/conversations").json()[0]["id"]
    with Session(engine) as session:
        conv = session.get(Conversation, conv_id)
        assert conv.variables_json == '{"customer_name": "张三"}'


def test_chat_variables_append_when_no_placeholder(client, monkeypatch):
    """无占位符 → 追加「当前用户变量」段落。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="追加Agent", system_prompt="你好")
    _count_echo(client, monkeypatch)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "variables": {"customer_name": "李四", "city": "北京"}},
    )
    assert resp.status_code == 200
    assert "当前用户变量" in resp.text
    assert "- customer_name: 李四" in resp.text
    assert "- city: 北京" in resp.text


def test_chat_variables_priority_session(client, monkeypatch):
    """会话级 variables_json 非空时优先于请求变量。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="优先级Agent", system_prompt="你好{name}")
    _set_agent_variables(client, agent["id"], [{"name": "name", "label": "名字", "required": False}])
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    with Session(engine) as session:
        conv_row = session.get(Conversation, conv["id"])
        conv_row.variables_json = '{"name": "会话名"}'
        session.add(conv_row)
        session.commit()
    _count_echo(client, monkeypatch)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "conversation_id": conv["id"], "variables": {"name": "请求名"}},
    )
    assert resp.status_code == 200
    assert "你好会话名" in resp.text
    assert "请求名" not in resp.text


def test_chat_variables_format_fallback(client, monkeypatch):
    """prompt 含未配对的 {（无法 str.format）→ 降级为追加段落，不报错。"""
    p = make_provider(client)
    agent = make_agent(
        client, p["id"], name="转义Agent",
        system_prompt="输出 JSON 形如 {json 对象}",
    )
    _set_agent_variables(client, agent["id"], [{"name": "customer_name", "label": "客户名", "required": False}])
    _count_echo(client, monkeypatch)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "variables": {"customer_name": "王五"}},
    )
    assert resp.status_code == 200
    assert "当前用户变量" in resp.text
    assert "- customer_name: 王五" in resp.text


def test_chat_variables_double_braces_json_example(client, monkeypatch):
    """P2-1 双花括号保护：JSON 示例 {{...}} 不被 str.format 折叠，只替换占位符本身。"""
    p = make_provider(client)
    agent = make_agent(
        client, p["id"], name="JSON转义Agent",
        system_prompt='请输出 {{"a":1}}，客户是{name}',
    )
    _set_agent_variables(client, agent["id"], [{"name": "name", "label": "名字", "required": False}])
    _count_echo(client, monkeypatch)
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "variables": {"name": "张三"}},
    )
    assert resp.status_code == 200
    # 拼接 token 事件还原模型收到的实际内容（SSE data 为 JSON 转义，须解码后断言）
    content = ""
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: "):])
            if "content" in payload:
                content += payload["content"]
    # JSON 示例保持 {{"a":1}} 不被折叠（若被折叠则 `{{` 变成单花括号），占位符正常替换
    assert '请输出 {{"a":1}}，客户是张三' in content


# ---------------------------------------------------------------------------
# P2-1 会话锁条目释放（防锁表无界增长）
# ---------------------------------------------------------------------------
def test_conv_lock_release_removes_entry():
    """释放后锁条目从 dict 消失，再次获取可重建新锁。"""
    import app.core.locks as locks_mod

    async def _main():
        cid = 42
        lock = locks_mod.conv_lock_for(cid)
        assert cid in locks_mod._conv_locks
        assert lock is locks_mod._conv_locks[cid][0]
        locks_mod.conv_lock_release(cid)
        assert cid not in locks_mod._conv_locks
        # 再次获取 → 新建锁可正常使用
        locks_mod.conv_lock_for(cid)
        assert cid in locks_mod._conv_locks

    locks_mod._conv_locks.clear()
    try:
        asyncio.run(_main())
    finally:
        locks_mod._conv_locks.clear()
