"""/api/observability 观测域测试：workflow 埋点落库、traces 分页/过滤/详情、summary 聚合。"""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlmodel import Session

from conftest import make_agent, make_provider
from langchain_core.callbacks import BaseCallbackHandler
from app.core.usage import cost_for
from app.db import engine
from app.models import LLMCallLog, Provider, Trace


@pytest.fixture(autouse=True)
def clean_obs():
    """trace/llm_call_log 不在 conftest 清理清单，本模块自清理。"""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM llmcalllog"))
        conn.execute(text("DELETE FROM trace"))
    yield


class _FakeUsageHandler(BaseCallbackHandler):
    """固定 calls 的假埋点 handler：验证 token 汇总与 cost 逐条累加。

    必须继承 BaseCallbackHandler（langchain 回调管理器会访问 run_inline 等属性）。
    """

    def __init__(self):
        self.calls = [
            {"model": "deepseek-chat", "prompt_tokens": 1000, "completion_tokens": 500,
             "latency_ms": 12, "error": ""},
            {"model": "gpt-4o-mini", "prompt_tokens": 200, "completion_tokens": 50,
             "latency_ms": 8, "error": ""},
        ]


def _mk_trace(session, **kw):
    base = dict(
        request_id="req",
        target_type="agent",
        target_id=1,
        mode="tool_calling",
        status="success",
        total_latency_ms=100,
        prompt_tokens=10,
        completion_tokens=20,
        cost=0.01,
        created_at=datetime.now(timezone.utc),
    )
    base.update(kw)
    row = Trace(**base)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


# ---------------------------------------------------------------------------
# workflow 埋点（P0-2）
# ---------------------------------------------------------------------------
def test_workflow_run_persists_trace_and_llm_calls(client, monkeypatch, fake_chat_llm):
    """workflow run 后：Trace(target_type=workflow) + LLMCallLog 落库，token/cost 汇总正确。"""
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者", reasoning_mode="plan_execute")
    wf = client.post(
        "/api/workflows", json={"name": "流程", "orchestrator_agent_id": orch["id"]}
    ).json()
    monkeypatch.setattr("app.api.workflows.build_usage_handler", lambda: _FakeUsageHandler())
    resp = client.post(f"/api/workflows/{wf['id']}/run", json={"message": "你好"})
    assert resp.status_code == 200
    assert "event: done" in resp.text
    body = client.get(
        "/api/observability/traces", params={"target_type": "workflow"}
    ).json()
    assert body["total"] == 1
    item = body["items"][0]
    assert item["target_id"] == wf["id"]
    assert item["mode"] == "plan_execute"
    assert item["status"] == "success"
    assert item["prompt_tokens"] == 1200
    assert item["completion_tokens"] == 550
    expected_cost = cost_for("deepseek-chat", 1000, 500) + cost_for("gpt-4o-mini", 200, 50)
    assert item["cost"] == pytest.approx(expected_cost)
    detail = client.get(f"/api/observability/traces/{item['id']}").json()
    assert len(detail["llm_call_logs"]) == 2
    log = detail["llm_call_logs"][0]
    assert log["agent_id"] == orch["id"]
    assert log["model"] == "deepseek-chat"
    assert log["prompt_tokens"] == 1000
    assert log["completion_tokens"] == 500


def test_workflow_run_error_persists_failed_trace(client):
    """provider 被删 → error 事件，但 Trace 仍落库且 status=failed + error 有值。"""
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
    body = client.get(
        "/api/observability/traces",
        params={"target_type": "workflow", "target_id": wf["id"]},
    ).json()
    assert body["total"] == 1
    assert body["items"][0]["status"] == "failed"
    assert body["items"][0]["error"]


# ---------------------------------------------------------------------------
# traces 分页 / 过滤 / 详情
# ---------------------------------------------------------------------------
def test_traces_list_pagination_and_filter(client):
    now = datetime.now(timezone.utc)
    with Session(engine) as session:
        a = _mk_trace(session, target_type="agent", target_id=1, status="success",
                      created_at=now - timedelta(seconds=3))
        b = _mk_trace(session, target_type="agent", target_id=2, status="failed", error="boom",
                      created_at=now - timedelta(seconds=2))
        c = _mk_trace(session, target_type="workflow", target_id=5, status="success",
                      created_at=now - timedelta(seconds=1))
        ids = [a.id, b.id, c.id]
    body = client.get("/api/observability/traces").json()
    assert body["total"] == 3
    assert [i["id"] for i in body["items"]] == [ids[2], ids[1], ids[0]]   # created_at 降序
    body = client.get("/api/observability/traces", params={"target_type": "agent"}).json()
    assert body["total"] == 2
    assert {i["id"] for i in body["items"]} == {ids[0], ids[1]}
    body = client.get("/api/observability/traces", params={"target_id": 5}).json()
    assert body["total"] == 1
    assert body["items"][0]["id"] == ids[2]
    body = client.get("/api/observability/traces", params={"page": 1, "page_size": 2}).json()
    assert body["total"] == 3
    assert [i["id"] for i in body["items"]] == [ids[2], ids[1]]
    body = client.get("/api/observability/traces", params={"page": 2, "page_size": 2}).json()
    assert [i["id"] for i in body["items"]] == [ids[0]]
    # page_size 越界收敛（≤100）
    assert len(client.get("/api/observability/traces", params={"page_size": 999}).json()["items"]) == 3


def test_trace_detail_with_llm_logs_and_404(client):
    now = datetime.now(timezone.utc)
    with Session(engine) as session:
        t = _mk_trace(session, target_type="agent", target_id=7)
        session.add(LLMCallLog(trace_id=t.id, agent_id=7, model="m1", prompt_tokens=1,
                               created_at=now - timedelta(seconds=2)))
        session.add(LLMCallLog(trace_id=t.id, agent_id=7, model="m2", prompt_tokens=2,
                               created_at=now))
        session.commit()
        tid = t.id
    detail = client.get(f"/api/observability/traces/{tid}").json()
    assert detail["target_id"] == 7
    assert [l["model"] for l in detail["llm_call_logs"]] == ["m1", "m2"]   # created_at 升序
    assert client.get("/api/observability/traces/999999").status_code == 404


# ---------------------------------------------------------------------------
# summary 聚合
# ---------------------------------------------------------------------------
def test_summary_aggregation(client):
    now = datetime.now(timezone.utc)
    with Session(engine) as session:
        # agent 1：2 成功 + 1 失败；agent 2：1 成功；workflow 不参与汇总；10 天前被 days=7 过滤
        _mk_trace(session, target_type="agent", target_id=1, status="success",
                  prompt_tokens=100, completion_tokens=50, cost=0.5,
                  created_at=now - timedelta(hours=12))
        _mk_trace(session, target_type="agent", target_id=1, status="success",
                  prompt_tokens=200, completion_tokens=100, cost=0.2,
                  created_at=now - timedelta(days=2))
        _mk_trace(session, target_type="agent", target_id=1, status="failed",
                  prompt_tokens=0, completion_tokens=0, cost=0.0,
                  created_at=now - timedelta(days=3))
        _mk_trace(session, target_type="agent", target_id=2, status="success",
                  prompt_tokens=50, completion_tokens=25, cost=0.1,
                  created_at=now - timedelta(hours=12))
        _mk_trace(session, target_type="workflow", target_id=1, status="success",
                  prompt_tokens=999, completion_tokens=999, cost=9.9, created_at=now)
        _mk_trace(session, target_type="agent", target_id=1, status="success",
                  prompt_tokens=500, completion_tokens=500, cost=1.0,
                  created_at=now - timedelta(days=10))
    body = client.get("/api/observability/summary").json()
    items = {i["agent_id"]: i for i in body["items"]}
    assert set(items) == {1, 2}
    assert items[1]["runs"] == 3
    assert items[1]["success"] == 2
    assert items[1]["failed"] == 1
    assert items[1]["prompt_tokens"] == 300
    assert items[1]["completion_tokens"] == 150
    assert items[1]["cost"] == pytest.approx(0.7)
    assert items[2]["runs"] == 1 and items[2]["success"] == 1
    totals = body["totals"]
    assert totals["runs"] == 4
    assert totals["success"] == 3 and totals["failed"] == 1
    assert totals["prompt_tokens"] == 350
    assert totals["cost"] == pytest.approx(0.8)
    # target_id 过滤
    body = client.get("/api/observability/summary", params={"target_id": 2}).json()
    assert [i["agent_id"] for i in body["items"]] == [2]
    assert body["totals"]["runs"] == 1
    # days 过滤：只看最近 1 天 → 只剩 2 条
    body = client.get("/api/observability/summary", params={"days": 1}).json()
    assert body["totals"]["runs"] == 2


def test_summary_empty_db(client):
    """summary 空库：items 空数组、totals 全零（无 trace 时聚合不报错）。"""
    body = client.get("/api/observability/summary").json()
    assert body["days"] == 7
    assert body["items"] == []
    assert body["totals"] == {
        "agent_id": None,
        "runs": 0,
        "success": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost": 0.0,
    }
