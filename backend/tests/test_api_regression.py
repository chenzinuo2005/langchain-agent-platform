"""旧端点主路径回归：providers / tools / agents / workflows / chat。"""
import json

from sqlalchemy import text as sa_text
from sqlmodel import Session, select

from conftest import (
    _FakeToolCallingChatModel,
    create_text_doc,
    make_agent,
    make_dataset,
    make_provider,
    make_tool,
    upload_text_doc,
)
from app.db import engine
from app.models import (
    Agent,
    Conversation,
    ConversationMessage,
    EvalRun,
    LLMCallLog,
    PromptVersion,
    Provider,
    Trace,
)

OPENAPI_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "echo", "version": "1.0.0"},
    "servers": [{"url": "http://localhost:9999"}],
    "paths": {
        "/echo": {
            "get": {
                "operationId": "echo",
                "summary": "echo query",
                "parameters": [
                    {
                        "name": "msg",
                        "in": "query",
                        "required": True,
                        "schema": {"type": "string"},
                    }
                ],
            }
        }
    },
}


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------
def test_provider_crud_and_mask(client):
    created = make_provider(client, api_key="sk-test-1234567890")
    # 创建/更新响应不含完整 key（_to_out 不落 api_key）
    assert created["api_key"] != "sk-test-1234567890"
    # 列表脱敏：前 6 + *** + 后 4
    rows = client.get("/api/providers").json()
    assert rows[0]["api_key"] == "sk-tes***7890"
    assert "12345678" not in rows[0]["api_key"]
    # 详情回传完整 key
    detail = client.get(f"/api/providers/{created['id']}").json()
    assert detail["api_key"] == "sk-test-1234567890"
    # 短 key 直接 ***
    p2 = make_provider(client, name="短key", api_key="short")
    rows = client.get("/api/providers").json()
    assert next(r["api_key"] for r in rows if r["id"] == p2["id"]) == "***"


def test_provider_update_empty_key_keeps_old(client):
    p = make_provider(client, api_key="sk-old-abcdef")
    client.patch(f"/api/providers/{p['id']}", json={"api_key": ""})
    assert client.get(f"/api/providers/{p['id']}").json()["api_key"] == "sk-old-abcdef"
    client.patch(f"/api/providers/{p['id']}", json={"api_key": "sk-new-1234"})
    assert client.get(f"/api/providers/{p['id']}").json()["api_key"] == "sk-new-1234"
    # 更新名称 / extra_llm_kwargs
    client.patch(
        f"/api/providers/{p['id']}",
        json={"name": "改名", "extra_llm_kwargs": {"thinking": {"type": "enabled"}}},
    )
    detail = client.get(f"/api/providers/{p['id']}").json()
    assert detail["name"] == "改名"
    assert detail["extra_llm_kwargs"] == {"thinking": {"type": "enabled"}}


def test_provider_not_found(client):
    assert client.get("/api/providers/999").status_code == 404
    assert client.patch("/api/providers/999", json={"name": "x"}).status_code == 404
    assert client.delete("/api/providers/999").status_code == 404
    assert client.post("/api/providers/999/test").status_code == 404


def test_provider_delete_referenced_by_agent(client):
    p = make_provider(client)
    make_agent(client, p["id"], name="依赖Agent")
    resp = client.delete(f"/api/providers/{p['id']}")
    assert resp.status_code == 400
    assert "依赖Agent" in resp.json()["detail"]
    p2 = make_provider(client, name="无引用")
    assert client.delete(f"/api/providers/{p2['id']}").status_code == 200


def test_provider_test_endpoint(client, fake_llm):
    p = make_provider(client)
    resp = client.post(f"/api/providers/{p['id']}/test")
    assert resp.status_code == 200
    assert resp.json() == {"reply": "成功"}
    # 禁用 → 400
    client.patch(f"/api/providers/{p['id']}", json={"enabled": False})
    resp = client.post(f"/api/providers/{p['id']}/test")
    assert resp.status_code == 400
    assert "已禁用" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def test_tool_builtin_preview_and_test(client):
    tool = make_tool(
        client,
        name="double工具",
        tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    assert tool["tool_type"] == "builtin"
    assert tool["config_json"]["code"]
    resp = client.post(f"/api/tools/{tool['id']}/preview")
    assert resp.status_code == 200
    loaded = resp.json()
    assert len(loaded) == 1
    assert loaded[0]["name"] == "double"
    assert loaded[0]["args_schema"] == {"x": {"type": "integer"}}
    resp = client.post(f"/api/tools/{tool['id']}/test", json={"args": {"x": 21}})
    assert resp.status_code == 200
    assert resp.json()["name"] == "double"
    assert resp.json()["result"] == 42


def test_tool_openapi_preview(client):
    tool = make_tool(
        client,
        name="openapi工具",
        tool_type="openapi",
        config_json={"spec_source": OPENAPI_SPEC},
    )
    resp = client.post(f"/api/tools/{tool['id']}/preview")
    assert resp.status_code == 200
    loaded = resp.json()
    assert [t["name"] for t in loaded] == ["echo"]
    assert loaded[0]["args_schema"] == {"msg": {"type": "string"}}


def test_tool_mcp_create_and_list(client):
    tool = make_tool(
        client,
        name="mcp工具",
        tool_type="mcp",
        config_json={"transport": "sse", "url": "http://localhost:9999/mcp"},
    )
    assert tool["tool_type"] == "mcp"
    rows = client.get("/api/tools").json()
    assert [r["name"] for r in rows] == ["mcp工具"]
    # 预览/测试走网络，不在此测；删除可用
    assert client.delete(f"/api/tools/{tool['id']}").status_code == 200


def test_tool_dataset_preview_and_test(client):
    ds = make_dataset(client, provider_id=make_provider(client)["id"])
    upload_text_doc(client, ds["id"], "alpha 知识库检索内容。", name="kb.txt")
    tool = make_tool(
        client,
        name="kb检索工具",
        tool_type="dataset",
        config_json={"dataset_id": ds["id"], "top_k": 2},
    )
    resp = client.post(f"/api/tools/{tool['id']}/preview")
    assert resp.status_code == 200
    loaded = resp.json()
    assert loaded[0]["name"] == f"kb_search_{ds['id']}"
    assert "query" in loaded[0]["args_schema"]
    # 真实检索
    resp = client.post(f"/api/tools/{tool['id']}/test", json={"args": {"query": "alpha"}})
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == f"kb_search_{ds['id']}"
    payload = json.loads(body["result"])
    assert payload["dataset_id"] == ds["id"]
    assert payload["query"] == "alpha"
    assert len(payload["hits"]) > 0
    assert "score" in payload["hits"][0] and "content" in payload["hits"][0]


def test_tool_dataset_not_ready(client):
    ds = make_dataset(client, provider_id=make_provider(client)["id"])
    tool = make_tool(
        client, name="未就绪工具", tool_type="dataset", config_json={"dataset_id": ds["id"]}
    )
    resp = client.post(f"/api/tools/{tool['id']}/preview")
    assert resp.status_code == 400
    assert "尚未就绪" in resp.json()["detail"]


def test_tool_get_patch_delete(client):
    tool = make_tool(client, name="原始名")
    assert client.get(f"/api/tools/{tool['id']}").json()["name"] == "原始名"
    assert client.get("/api/tools/999").status_code == 404
    resp = client.patch(
        f"/api/tools/{tool['id']}",
        json={"name": "新名", "enabled": False, "config_json": {"code": "def f() -> int:\n    return 1"}},
    )
    assert resp.status_code == 200
    assert resp.json()["name"] == "新名"
    assert resp.json()["enabled"] is False
    assert resp.json()["config_json"] == {"code": "def f() -> int:\n    return 1"}
    assert client.patch("/api/tools/999", json={"name": "x"}).status_code == 404
    assert client.delete("/api/tools/999").status_code == 404
    assert client.delete(f"/api/tools/{tool['id']}").status_code == 200


def test_tool_list_agents_reference(client):
    p = make_provider(client)
    tool = make_tool(client, name="被绑定工具")
    agent = make_agent(client, p["id"], name="使用Agent", tool_ids=[tool["id"]])
    rows = client.get("/api/tools").json()
    item = next(r for r in rows if r["id"] == tool["id"])
    assert item["agents"] == [{"id": agent["id"], "name": "使用Agent"}]
    # 被绑定 → 删除 400
    resp = client.delete(f"/api/tools/{tool['id']}")
    assert resp.status_code == 400
    assert "使用Agent" in resp.json()["detail"]


def test_tool_test_not_found(client):
    assert client.post("/api/tools/999/test", json={"args": {}}).status_code == 404


# ---------------------------------------------------------------------------
# agents
# ---------------------------------------------------------------------------
def test_agent_crud(client):
    p = make_provider(client)
    tool = make_tool(client)
    agent = make_agent(client, p["id"], name="客服Agent", tool_ids=[tool["id"]])
    assert agent["tool_ids"] == [tool["id"]]
    assert agent["reasoning_mode"] == "tool_calling"
    assert agent["max_iterations"] == 10
    rows = client.get("/api/agents").json()
    assert [r["id"] for r in rows] == [agent["id"]]
    assert client.get(f"/api/agents/{agent['id']}").json()["name"] == "客服Agent"
    assert client.get("/api/agents/999").status_code == 404
    resp = client.patch(
        f"/api/agents/{agent['id']}",
        json={"name": "改名", "max_iterations": 3, "temperature": 0.1},
    )
    assert resp.status_code == 200
    assert resp.json()["name"] == "改名"
    assert resp.json()["max_iterations"] == 3
    assert resp.json()["temperature"] == 0.1
    assert client.patch("/api/agents/999", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/agents/{agent['id']}").status_code == 200


def test_agent_create_validation(client):
    # provider 不存在 → 404
    resp = client.post("/api/agents", json={"name": "x", "provider_id": 999})
    assert resp.status_code == 404
    # tool_ids 有缺失 → 400（代码用 400 而非 404）
    p = make_provider(client)
    tool = make_tool(client)
    resp = client.post(
        "/api/agents",
        json={"name": "x", "provider_id": p["id"], "tool_ids": [tool["id"], 999]},
    )
    assert resp.status_code == 400
    assert "tool not found" in resp.json()["detail"]
    # 更新 provider 为已禁用 → 400；tool_ids 缺失 → 400
    agent = make_agent(client, p["id"])
    client.patch(f"/api/providers/{p['id']}", json={"enabled": False})
    resp = client.patch(f"/api/agents/{agent['id']}", json={"provider_id": p["id"]})
    assert resp.status_code == 400
    resp = client.patch(f"/api/agents/{agent['id']}", json={"tool_ids": [999]})
    assert resp.status_code == 400
    # 合法 tool_ids 更新（覆盖成功分支）
    resp = client.patch(f"/api/agents/{agent['id']}", json={"tool_ids": [tool["id"]]})
    assert resp.status_code == 200
    assert resp.json()["tool_ids"] == [tool["id"]]


def test_agent_delete_referenced_by_workflow(client):
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者")
    child = make_agent(client, p["id"], name="子专家")
    wf = client.post(
        "/api/workflows",
        json={"name": "wf", "orchestrator_agent_id": orch["id"], "child_agent_ids": [child["id"]]},
    )
    assert wf.status_code == 200
    wf_id = wf.json()["id"]
    resp = client.delete(f"/api/agents/{orch['id']}")
    assert resp.status_code == 400
    assert "编排器" in resp.json()["detail"]
    resp = client.delete(f"/api/agents/{child['id']}")
    assert resp.status_code == 400
    assert "子 Agent" in resp.json()["detail"]
    client.delete(f"/api/workflows/{wf_id}")
    assert client.delete(f"/api/agents/{orch['id']}").status_code == 200


def test_agent_delete_cascades_dependent_rows(client, fake_chat_llm):
    """P2-2 删 agent 级联清理：会话（含 checkpoint 线程）/评测/版本/调用日志无残留。"""
    # 本文件无 clean_chat_domain 夹具，先清掉无 agent 外键的 trace/llm_call_log/checkpoints 残留
    # （checkpoint 表首次聊天才创建，可能不存在，忽略；langgraph 3.x 写表名为 writes）
    with engine.begin() as conn:
        for t in ("checkpoints", "writes", "llm_call_log", "trace"):
            try:
                conn.execute(sa_text(f"DELETE FROM {t}"))
            except Exception:
                pass
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="级联Agent")
    conv = client.post("/api/conversations", json={"agent_id": agent["id"]}).json()
    # 一轮对话 → 消息 + checkpointer 线程落库
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "conversation_id": conv["id"]},
    )
    assert resp.status_code == 200
    # 评测（pending）+ prompt 版本快照 + 调用日志（随 Trace 落库）
    resp = client.post(f"/api/agents/{agent['id']}/prompts", json={"note": "v1 快照"})
    assert resp.status_code == 200
    with Session(engine) as session:
        session.add(EvalRun(agent_id=agent["id"], status="pending", dataset_json="[]"))
        trace = Trace(
            request_id="test-cascade-rid", target_type="agent", target_id=agent["id"],
            mode="tool_calling", status="success",
        )
        session.add(trace)
        session.flush()
        session.add(LLMCallLog(trace_id=trace.id, agent_id=agent["id"], model="fake-model"))
        session.commit()
    with Session(engine) as session:
        assert len(session.exec(select(Conversation).where(Conversation.agent_id == agent["id"])).all()) == 1
        assert len(session.exec(select(EvalRun).where(EvalRun.agent_id == agent["id"])).all()) == 1
        assert len(session.exec(select(PromptVersion).where(PromptVersion.agent_id == agent["id"])).all()) == 1
        # 聊一轮会落 1 条 LLMCallLog，此处 >= 1 即可（删后必须为 0）
        assert len(session.exec(select(LLMCallLog).where(LLMCallLog.agent_id == agent["id"])).all()) >= 1
    resp = client.delete(f"/api/agents/{agent['id']}")
    assert resp.status_code == 200
    # 会话表 / 会话消息 / evalrun / promptversion / llmcalllog 均无残留
    with Session(engine) as session:
        assert session.exec(select(Conversation).where(Conversation.agent_id == agent["id"])).all() == []
        assert session.exec(select(ConversationMessage).where(ConversationMessage.conversation_id == conv["id"])).all() == []
        assert session.exec(select(EvalRun).where(EvalRun.agent_id == agent["id"])).all() == []
        assert session.exec(select(PromptVersion).where(PromptVersion.agent_id == agent["id"])).all() == []
        assert session.exec(select(LLMCallLog).where(LLMCallLog.agent_id == agent["id"])).all() == []
    # checkpointer 线程已删（thread_id = str(会话 id)，无 FK 需显式清理）
    tid = str(conv["id"])
    with engine.begin() as conn:
        for t in ("checkpoints", "writes"):
            cnt = conn.execute(
                sa_text(f"SELECT COUNT(*) FROM {t} WHERE thread_id = :tid"), {"tid": tid}
            ).fetchone()[0]
            assert cnt == 0


# ---------------------------------------------------------------------------
# workflows
# ---------------------------------------------------------------------------
def test_workflow_crud(client):
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者")
    child = make_agent(client, p["id"], name="子专家")
    wf = client.post(
        "/api/workflows",
        json={"name": "调研流程", "orchestrator_agent_id": orch["id"],
              "child_agent_ids": [child["id"]]},
    ).json()
    assert wf["child_agent_ids"] == [child["id"]]
    assert wf["max_iterations"] == 15
    assert wf["max_sub_agent_calls"] == 20
    rows = client.get("/api/workflows").json()
    assert [r["id"] for r in rows] == [wf["id"]]
    assert client.get(f"/api/workflows/{wf['id']}").json()["name"] == "调研流程"
    assert client.get("/api/workflows/999").status_code == 404
    resp = client.patch(
        f"/api/workflows/{wf['id']}",
        json={"name": "改名", "max_sub_agent_calls": 5},
    )
    assert resp.status_code == 200
    assert resp.json()["name"] == "改名"
    assert resp.json()["max_sub_agent_calls"] == 5
    assert client.patch("/api/workflows/999", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/workflows/{wf['id']}").status_code == 200
    assert client.delete("/api/workflows/999").status_code == 404


def test_workflow_create_validation(client):
    p = make_provider(client)
    a1 = make_agent(client, p["id"], name="Agent1")
    a2 = make_agent(client, p["id"], name="Agent2")
    # 编排 Agent 不存在
    resp = client.post(
        "/api/workflows", json={"name": "x", "orchestrator_agent_id": 999, "child_agent_ids": []}
    )
    assert resp.status_code == 400
    assert "编排 Agent 不存在" in resp.json()["detail"]
    # 自引用
    resp = client.post(
        "/api/workflows",
        json={"name": "x", "orchestrator_agent_id": a1["id"], "child_agent_ids": [a1["id"]]},
    )
    assert resp.status_code == 400
    assert "不能同时作为子 Agent" in resp.json()["detail"]
    # 子 Agent 不存在
    resp = client.post(
        "/api/workflows",
        json={"name": "x", "orchestrator_agent_id": a1["id"], "child_agent_ids": [a2["id"], 999]},
    )
    assert resp.status_code == 400
    assert "子 Agent 不存在" in resp.json()["detail"]
    # 更新 child_agent_ids 同样校验
    wf = client.post(
        "/api/workflows", json={"name": "x", "orchestrator_agent_id": a1["id"]}
    ).json()
    resp = client.patch(f"/api/workflows/{wf['id']}", json={"child_agent_ids": [999]})
    assert resp.status_code == 400
    resp = client.patch(
        f"/api/workflows/{wf['id']}", json={"orchestrator_agent_id": a2["id"]}
    )
    assert resp.status_code == 200
    assert resp.json()["orchestrator_agent_id"] == a2["id"]
    # 合法 child_agent_ids 更新（覆盖 child_agent_ids 分支）
    resp = client.patch(f"/api/workflows/{wf['id']}", json={"child_agent_ids": [a1["id"]]})
    assert resp.status_code == 200
    assert resp.json()["child_agent_ids"] == [a1["id"]]


# ---------------------------------------------------------------------------
# chat（仅错误路径 + provider 逻辑；成功流式已有端到端验证，不在此测）
# ---------------------------------------------------------------------------
def test_chat_agent_not_found(client):
    resp = client.post("/api/chat/999", json={"message": "你好"})
    assert resp.status_code == 404
    assert "agent not found" in resp.json()["detail"]


def test_chat_provider_missing(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    with Session(engine) as session:
        session.delete(session.get(Provider, p["id"]))
        session.commit()
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 404
    assert "provider not found" in resp.json()["detail"]


def test_chat_provider_disabled(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    client.patch(f"/api/providers/{p['id']}", json={"enabled": False})
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 400
    assert "已禁用" in resp.json()["detail"]


def test_chat_success_stream(client, fake_chat_llm):
    """成功流式（假 LLM）：SSE 至少含 token 事件与 done 事件。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: token" in body
    assert "event: done" in body


def test_chat_success_with_tool_calls(client, fake_tool_llm):
    """带内置工具的成功流式：应出现 tool_call / tool_result / token / done 事件。"""
    p = make_provider(client)
    tool = make_tool(
        client, name="double工具", tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    agent = make_agent(client, p["id"], tool_ids=[tool["id"]])
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: done" in body
    assert "double" in body
    assert "42" in body


def test_chat_success_plan_execute(client, fake_chat_llm):
    """plan_execute 模式：走 planner→执行→answer 事件流。"""
    p = make_provider(client)
    agent = make_agent(client, p["id"], reasoning_mode="plan_execute")
    resp = client.post(
        f"/api/chat/{agent['id']}",
        json={"message": "你好", "history": [{"role": "user", "content": "昨天好"}]},
    )
    assert resp.status_code == 200
    body = resp.text
    assert "event: answer" in body
    assert "event: done" in body


def test_agent_test_endpoint(client, fake_chat_llm):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    resp = client.post(f"/api/agents/{agent['id']}/test", json={"message": "你好"})
    assert resp.status_code == 200
    assert resp.json() == {"reply": "成功回复"}
    # 不存在 → 404；provider 已禁用 → 400
    assert client.post("/api/agents/999/test", json={"message": "x"}).status_code == 404
    client.patch(f"/api/providers/{p['id']}", json={"enabled": False})
    resp = client.post(f"/api/agents/{agent['id']}/test", json={"message": "x"})
    assert resp.status_code == 400
    # 工具加载失败 → 400 agent run failed（覆盖 except 分支）
    p2 = make_provider(client, name="第二供应商")
    bad = make_tool(
        client, name="坏工具", tool_type="mcp", config_json={"transport": "sse"}
    )
    agent2 = make_agent(client, p2["id"], name="带坏工具", tool_ids=[bad["id"]])
    resp = client.post(f"/api/agents/{agent2['id']}/test", json={"message": "x"})
    assert resp.status_code == 400
    assert "agent run failed" in resp.json()["detail"]
    # provider 被删 → 404（覆盖 _get_provider 的 404 分支）
    agent3 = make_agent(client, p2["id"], name="孤儿Agent")
    with Session(engine) as session:
        session.delete(session.get(Provider, p2["id"]))
        session.commit()
    resp = client.post(f"/api/agents/{agent3['id']}/test", json={"message": "x"})
    assert resp.status_code == 404


def test_workflow_run_success(client, fake_chat_llm):
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者")
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "你好"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: done" in body
    # 编排 Agent 被删 → 400
    with Session(engine) as session:
        session.delete(session.get(Agent, orch["id"]))
        session.commit()
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "x"})
    assert resp.status_code == 400
    assert "编排 Agent 不存在" in resp.json()["detail"]


def test_workflow_run_plan_execute(client, fake_chat_llm):
    """plan_execute 编排器：answer 事件 + done。"""
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="规划编排者", reasoning_mode="plan_execute")
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()
    resp = client.post(
        f"/api/workflows/{wf['id']}/run",
        json={"message": "你好", "history": [{"role": "user", "content": "昨天好"}]},
    )
    assert resp.status_code == 200
    body = resp.text
    assert "event: answer" in body
    assert "event: done" in body


def test_workflow_run_with_tool_calls(client, fake_tool_llm):
    """编排器带内置工具：tool_call / tool_result 事件。"""
    p = make_provider(client)
    tool = make_tool(
        client, name="double工具", tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    orch = make_agent(client, p["id"], name="工具编排者", tool_ids=[tool["id"]])
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "你好"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: done" in body


def test_chat_generator_error_event(client, fake_chat_llm):
    """工具加载在 SSE generator 内失败 → 200 + error 事件（不抛 500）。"""
    p = make_provider(client)
    bad = make_tool(
        client, name="坏工具", tool_type="mcp", config_json={"transport": "sse"}
    )
    agent = make_agent(client, p["id"], name="带坏工具", tool_ids=[bad["id"]])
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 200
    assert "event: error" in resp.text


def test_chat_kb_retrieval_event(client, monkeypatch):
    """知识库工具命中 → kb_retrieval 事件（含 top_hits）。"""
    p = make_provider(client)
    ds = make_dataset(client, provider_id=p["id"])
    upload_text_doc(client, ds["id"], "alpha 知识库检索内容。", name="kb.txt")
    tool = make_tool(
        client, name="kb工具", tool_type="dataset", config_json={"dataset_id": ds["id"]}
    )
    agent = make_agent(client, p["id"], name="检索Agent", tool_ids=[tool["id"]])

    def factory(*a, **k):
        return _FakeToolCallingChatModel(
            tool_name=f"kb_search_{ds['id']}", tool_args={"query": "alpha"}
        )

    monkeypatch.setattr("app.api.chat.build_llm", factory)
    resp = client.post(f"/api/chat/{agent['id']}", json={"message": "你好"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: kb_retrieval" in body
    assert "top_hits" in body
    assert "event: done" in body


def test_workflow_run_generator_error_event(client):
    """编排 Agent 的 provider 被删 → run 返回 200 + error 事件（generator 内兜底）。"""
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者")
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()
    with Session(engine) as session:
        session.delete(session.get(Provider, p["id"]))
        session.commit()
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "x"})
    assert resp.status_code == 200
    assert "event: error" in resp.text


def test_workflow_run_kb_retrieval(client, monkeypatch):
    """编排器调用知识库工具 → kb_retrieval 事件。"""
    p = make_provider(client)
    ds = make_dataset(client, provider_id=p["id"])
    upload_text_doc(client, ds["id"], "alpha 知识库检索内容。", name="kb.txt")
    tool = make_tool(
        client, name="kb工具", tool_type="dataset", config_json={"dataset_id": ds["id"]}
    )
    orch = make_agent(client, p["id"], name="检索编排者", tool_ids=[tool["id"]])
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()

    def factory(*a, **k):
        return _FakeToolCallingChatModel(
            tool_name=f"kb_search_{ds['id']}", tool_args={"query": "alpha"}
        )

    monkeypatch.setattr("app.core.workflows.build_llm", factory)
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "你好"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: kb_retrieval" in body
    assert "event: done" in body


def test_workflow_run_not_found(client):
    assert client.post("/api/workflows/999/run", json={"message": "x"}).status_code == 404


def test_lifespan_shutdown_closes_checkpointer():
    """TestClient 上下文退出应执行 lifespan shutdown 并调用 close_saver 置空全局。

    在 portal 事件循环内创建 checkpointer（模拟会话中使用过），退出后断言
    persistence._saver 已置空。若 TestClient 版本不触发 shutdown，此用例会失败，
    届时按实施说明以报告为准（该断言非强求）。
    """
    from fastapi.testclient import TestClient

    from app.core import persistence
    from app.main import app

    with TestClient(app) as c:
        c.portal.call(persistence.get_saver)
        assert persistence._saver is not None
    assert persistence._saver is None
