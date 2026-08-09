"""分享域测试（P0-3 发布/分享 + OpenAI 兼容端点）。"""
import json
import time

import pytest
from sqlalchemy import text as sa_text
from sqlmodel import Session, select

from conftest import make_agent, make_provider
from app.db import engine
from app.models import Agent, Conversation, Provider, Trace


@pytest.fixture(autouse=True)
def clean_chat_domain():
    """trace/llm_call_log/checkpoints 无 agent 外键会跨用例残留，且 agent id 每用例
    从 1 重新开始，本域用例前清空，保证分享不落库断言成立。"""
    with engine.begin() as conn:
        for t in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "llm_call_log", "trace"):
            try:
                conn.execute(sa_text(f"DELETE FROM {t}"))
            except Exception:
                pass
    yield


def _set_agent_variables(client, agent_id, defs):
    with Session(engine) as session:
        row = session.get(Agent, agent_id)
        row.variables_json = json.dumps(defs, ensure_ascii=False)
        session.add(row)
        session.commit()


def _publish(client, agent_id):
    resp = client.post(f"/api/agents/{agent_id}/publish")
    assert resp.status_code == 200
    return resp.json()


# ---------------------------------------------------------------------------
# 发布 / 撤销
# ---------------------------------------------------------------------------
def test_publish_unpublish_flow(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="分享Agent", description="欢迎来聊")
    # 未发布 → 任意 token 都 404
    assert client.get("/api/share/whatever").status_code == 404
    pub = _publish(client, agent["id"])
    assert pub["published"] is True
    assert pub["share_url"].startswith("/share/")
    token = pub["share_url"].split("/")[-1]
    assert len(token) == 32
    meta = client.get(f"/api/share/{token}").json()
    assert meta == {"name": "分享Agent", "description": "欢迎来聊"}
    # 重复发布 → 同一 token
    pub2 = _publish(client, agent["id"])
    assert pub2["share_url"] == pub["share_url"]
    # 撤销 → 立即 404
    resp = client.post(f"/api/agents/{agent['id']}/unpublish")
    assert resp.json() == {"published": False}
    assert client.get(f"/api/share/{token}").status_code == 404
    assert client.post(f"/api/share/{token}/chat", json={"message": "hi"}).status_code == 404


def test_publish_validation(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    # provider 禁用 → 400
    client.patch(f"/api/providers/{p['id']}", json={"enabled": False})
    resp = client.post(f"/api/agents/{agent['id']}/publish")
    assert resp.status_code == 400
    assert "已禁用" in resp.json()["detail"]
    # provider 被删 → 400
    orphan = make_agent(client, p["id"], name="孤儿Agent")
    with Session(engine) as session:
        session.delete(session.get(Provider, p["id"]))
        session.commit()
    resp = client.post(f"/api/agents/{orphan['id']}/publish")
    assert resp.status_code == 400
    assert "未配置有效模型供应商" in resp.json()["detail"]
    # agent 不存在 → 404
    assert client.post("/api/agents/999/publish").status_code == 404
    assert client.post("/api/agents/999/unpublish").status_code == 404


# ---------------------------------------------------------------------------
# AgentOut 返回发布状态（契约：published/share_token 必须回显）
# ---------------------------------------------------------------------------
def test_agent_out_publish_state(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="状态Agent")
    # 未发布 → 默认 published=false、share_token=None
    detail = client.get(f"/api/agents/{agent['id']}").json()
    assert detail["published"] is False
    assert detail["share_token"] is None
    listing = client.get("/api/agents").json()
    created = next(a for a in listing if a["id"] == agent["id"])
    assert created["published"] is False
    assert created["share_token"] is None
    # 发布 → GET 详情与列表均回显 published=true 且 share_token 非空
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    detail = client.get(f"/api/agents/{agent['id']}").json()
    assert detail["published"] is True
    assert detail["share_token"] == token
    listing = client.get("/api/agents").json()
    published = next(a for a in listing if a["id"] == agent["id"])
    assert published["published"] is True
    assert published["share_token"] == token
    # 撤销 → published=false、share_token=None
    resp = client.post(f"/api/agents/{agent['id']}/unpublish")
    assert resp.json() == {"published": False}
    detail = client.get(f"/api/agents/{agent['id']}").json()
    assert detail["published"] is False
    assert detail["share_token"] is None


# ---------------------------------------------------------------------------
# 分享对话
# ---------------------------------------------------------------------------
def test_share_chat_stream(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="分享Agent")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(f"/api/share/{token}/chat", json={"message": "你好"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: token" in body
    assert "event: done" in body
    # 不建会话、不持久化（Trace 也不写）
    with Session(engine) as session:
        convs = session.exec(select(Conversation).where(Conversation.agent_id == agent["id"])).all()
        assert convs == []
        traces = session.exec(select(Trace).where(Trace.target_id == agent["id"])).all()
        assert traces == []


def test_share_chat_plan_execute(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="规划分享", reasoning_mode="plan_execute")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(f"/api/share/{token}/chat", json={"message": "你好"})
    assert resp.status_code == 200
    assert "event: answer" in resp.text
    assert "event: done" in resp.text


def test_share_chat_rate_limit(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="限流Agent")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(f"/api/share/{token}/chat", json={"message": "第一句"})
    assert resp.status_code == 200
    resp = client.post(f"/api/share/{token}/chat", json={"message": "第二句"})
    assert resp.status_code == 429
    assert "请求过于频繁" in resp.json()["detail"]


def test_share_chat_variables_required(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="分享变量")
    _set_agent_variables(client, agent["id"], [{"name": "customer_name", "label": "客户名", "required": True}])
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(f"/api/share/{token}/chat", json={"message": "你好"})
    assert resp.status_code == 422
    assert "缺少必填变量" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# OpenAI 兼容 /api/v1/chat/completions
# ---------------------------------------------------------------------------
def test_chat_completions_non_stream(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="兼容Agent")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == token
    assert body["id"].startswith("chatcmpl-")
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"] == {"role": "assistant", "content": "成功回复"}
    assert choice["finish_reason"] == "stop"


def test_chat_completions_bearer_token(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="BearerAgent")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "成功回复"
    # model 优先于 Authorization（限流间隔 500ms，两次请求需隔开）
    time.sleep(0.51)
    resp = client.post(
        "/api/v1/chat/completions",
        headers={"Authorization": "Bearer bad-token"},
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200


def test_chat_completions_401(client):
    # 无 token 且无 Authorization → 401
    resp = client.post(
        "/api/v1/chat/completions", json={"messages": [{"role": "user", "content": "你好"}]}
    )
    assert resp.status_code == 401
    assert "无效的访问令牌" in resp.json()["detail"]
    # model 无效 → 401；Authorization 无效 → 401
    resp = client.post(
        "/api/v1/chat/completions", json={"model": "bad", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert resp.status_code == 401
    resp = client.post(
        "/api/v1/chat/completions",
        headers={"Authorization": "Bearer bad"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


def test_chat_completions_stream(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="流式兼容")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}], "stream": True},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "data: [DONE]" in body
    assert "chat.completion.chunk" in body
    # 增量内容应逐段包含最终回复文本
    assert "成功回复" in body
    # 最后一条非 [DONE] 帧为 finish_reason stop
    frames = [l for l in body.splitlines() if l.startswith("data: ")]
    assert frames[-1] == "data: [DONE]"
    last_json = frames[-2][len("data: "):]
    import json as _json
    assert _json.loads(last_json)["choices"][0]["finish_reason"] == "stop"


def test_chat_completions_plan_execute(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="规划兼容", reasoning_mode="plan_execute")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "成功回复"


def test_chat_completions_variables(client, fake_chat_llm):
    """OpenAI 兼容端点：带必填变量的 agent 必须透传 variables——缺省 422，携带后通过校验。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="兼容变量")
    _set_agent_variables(client, agent["id"], [{"name": "客户名", "label": "客户名", "required": True}])
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    # 不带 variables → 422 缺少必填变量
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 422
    assert "缺少必填变量" in resp.json()["detail"]
    # 带 variables → 校验通过，fake LLM 正常返回 200（限流间隔 500ms，需隔开）
    time.sleep(0.51)
    resp = client.post(
        "/api/v1/chat/completions",
        json={
            "model": token,
            "messages": [{"role": "user", "content": "你好"}],
            "variables": {"客户名": "张三"},
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "成功回复"


# ---------------------------------------------------------------------------
# P1-1 OpenAI 兼容错误掩蔽 / P1-2 滥用面（超长、条数、限流）
# ---------------------------------------------------------------------------
def _bad_tool_agent(client):
    """带坏 MCP 工具的 agent：跑图必发 error 事件（复用聊天域既有错误路径）。"""
    bad = client.post(
        "/api/tools",
        json={"name": "坏工具", "tool_type": "mcp", "config_json": {"transport": "sse"}},
    ).json()
    return make_agent(client, make_provider(client)["id"], name="坏工具Agent", tool_ids=[bad["id"]])


def test_chat_completions_stream_error_masked_as_content_filter(client, fake_chat_llm):
    """流式错误掩蔽：error 事件 → content_filter 帧 + [DONE]，不再发普通 stop。"""
    agent = _bad_tool_agent(client)
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}], "stream": True},
    )
    assert resp.status_code == 200
    body = resp.text
    assert "content_filter" in body
    assert "data: [DONE]" in body
    # 错误路径不再出现普通 stop 帧
    assert '"finish_reason": "stop"' not in body
    # 不暴露内部错误细节
    assert "坏工具" not in body
    frames = [l for l in body.splitlines() if l.startswith("data: ")]
    last_json = frames[-2][len("data: "):]
    assert json.loads(last_json)["choices"][0]["finish_reason"] == "content_filter"


def test_chat_completions_non_stream_error_502(client, fake_chat_llm):
    """非流式错误：502 + OpenAI 兼容 error 结构（type=server_error）。"""
    agent = _bad_tool_agent(client)
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["type"] == "server_error"
    assert err["message"]


def test_share_chat_history_limit_400(client, fake_chat_llm):
    """history 超过 50 条 → 400 中文。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="历史超限")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    history = [{"role": "user", "content": f"第{i}条"} for i in range(51)]
    resp = client.post(
        f"/api/share/{token}/chat",
        json={"message": "你好", "history": history},
    )
    assert resp.status_code == 400
    assert "条数不能超过" in resp.json()["detail"]


def test_share_chat_message_too_long_422(client, fake_chat_llm):
    """ShareChatRequest.message 超 20000 字符 → 422（pydantic max_length）。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="超长Agent")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        f"/api/share/{token}/chat",
        json={"message": "x" * 20001},
    )
    assert resp.status_code == 422


def test_chat_completions_messages_limit_400(client, fake_chat_llm):
    """messages 条数 > 50 或单条 content > 20000 → 400 中文。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="消息超限")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    # 条数超限
    msgs = [{"role": "user", "content": f"第{i}条"} for i in range(51)]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": msgs},
    )
    assert resp.status_code == 400
    assert "条数不能超过" in resp.json()["detail"]
    # 单条内容超长
    time.sleep(0.51)
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "x" * 20001}]},
    )
    assert resp.status_code == 400
    assert "长度不能超过" in resp.json()["detail"]


def test_chat_completions_rate_limit_429(client, fake_chat_llm):
    """completions（含 stream）连续调用 → 429；间隔后恢复。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="兼容限流")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}], "stream": True},
    )
    assert resp.status_code == 429
    assert "请求过于频繁" in resp.json()["detail"]
    time.sleep(0.51)
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": token, "messages": [{"role": "user", "content": "你好"}]},
    )
    assert resp.status_code == 200


def test_share_meta_no_rate_limit(client, fake_chat_llm):
    """GET /api/share/{token}（share_meta）为只读元信息、不调 LLM，不做限流——
    连续两次请求（如 React StrictMode 开发模式 effect 双执行）均须 200。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="元信息限流")
    token = _publish(client, agent["id"])["share_url"].split("/")[-1]
    assert client.get(f"/api/share/{token}").status_code == 200
    assert client.get(f"/api/share/{token}").status_code == 200


def test_share_rate_limit_table_expiry_cleanup(client, fake_chat_llm):
    """P2-1 限流表清理：条目超 1000 时自动清除 60 秒前的过期条目，防止无界增长。"""
    import app.api.share as share_mod
    share_mod._share_last_ts.clear()
    try:
        p = make_provider(client)
        agent = make_agent(client, p["id"], name="限流表清理")
        token = _publish(client, agent["id"])["share_url"].split("/")[-1]
        # 填充 1001 条 120 秒前的过期条目（超过阈值触发清理）
        stale = time.monotonic() - 120
        for i in range(1001):
            share_mod._share_last_ts[f"stale-token-{i}"] = stale
        # 用真正走限流路径的 POST chat 触发清理（share_meta 只读不再写限流表）
        resp = client.post(f"/api/share/{token}/chat", json={"message": "你好"})
        assert resp.status_code == 200
        # 过期条目全部被清除，仅剩本次请求刚写入的 token 条目
        assert len(share_mod._share_last_ts) == 1
        assert list(share_mod._share_last_ts) == [token]
    finally:
        share_mod._share_last_ts.clear()
