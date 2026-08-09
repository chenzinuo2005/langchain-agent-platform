"""P1-6 导入导出端点测试：Agent / Workflow 导出、导入（复用、回滚、错误码）。"""
import json

import pytest
from sqlmodel import Session

import app.api.workflow_io as workflow_io_module
from app.db import engine
from app.main import app
from app.models import Agent
from conftest import make_agent, make_dataset, make_provider, make_tool

# workflow_io.py 的 router 由并行 agent 在 main.py 挂载；本文件防御性补挂（幂等），
# 若 main.py 已挂载则跳过，不产生重复路由。
if not any(getattr(r, "path", None) == "/api/workflows/import" for r in app.routes):
    app.include_router(workflow_io_module.router)


def _set_variables(agent_id: int, variables: list[dict]) -> None:
    """直接落库写 variables_json（create_agent_api 暂不持久化 variables 字段）。"""
    with Session(engine) as session:
        row = session.get(Agent, agent_id)
        row.variables_json = json.dumps(variables, ensure_ascii=False)
        session.add(row)
        session.commit()


# ---------------------------------------------------------------------------
# agent 导出
# ---------------------------------------------------------------------------
def test_agent_export_shape(client):
    p = make_provider(client)
    tool = make_tool(
        client, name="double工具", tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    agent = make_agent(
        client, p["id"], name="客服Agent", description="客服描述", system_prompt="你是客服",
        reasoning_mode="tool_calling", tool_ids=[tool["id"]],
        max_iterations=5, temperature=0.2, reasoning_effort="low",
    )
    _set_variables(agent["id"], [{"name": "用户名", "label": "用户名"}])
    exported = client.get(f"/api/agents/{agent['id']}/export").json()
    assert exported["schema_version"] == 1
    assert exported["type"] == "agent"
    assert exported["name"] == "客服Agent"
    assert exported["description"] == "客服描述"
    assert exported["system_prompt"] == "你是客服"
    assert exported["reasoning_mode"] == "tool_calling"
    assert exported["variables"] == [{"name": "用户名", "label": "用户名"}]
    assert exported["max_iterations"] == 5
    assert exported["temperature"] == 0.2
    assert exported["reasoning_effort"] == "low"
    # provider 不含 api_key / enabled
    assert exported["provider"] == {
        "name": "测试供应商",
        "provider_type": "custom",
        "base_url": "http://localhost:9999/v1",
        "model_name": "fake-model",
    }
    assert "api_key" not in exported["provider"]
    assert "enabled" not in exported["provider"]
    # 工具定义原样导出
    assert len(exported["tools"]) == 1
    assert exported["tools"][0]["name"] == "double工具"
    assert exported["tools"][0]["tool_type"] == "builtin"
    assert exported["tools"][0]["config_json"] == {"code": "def double(x: int) -> int:\n    return x * 2"}


def test_agent_export_not_found(client):
    assert client.get("/api/agents/999/export").status_code == 404


# ---------------------------------------------------------------------------
# agent 导入
# ---------------------------------------------------------------------------
def test_agent_export_import_roundtrip(client):
    p = make_provider(client)
    tool = make_tool(
        client, name="double工具", tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    agent = make_agent(
        client, p["id"], name="客服Agent", description="客服描述", system_prompt="你是客服",
        tool_ids=[tool["id"]], max_iterations=5, temperature=0.2, reasoning_effort="low",
    )
    _set_variables(agent["id"], [{"name": "用户名", "label": "用户名"}])
    exported = client.get(f"/api/agents/{agent['id']}/export").json()

    # 删除原 agent 与工具后导入（模拟跨环境迁移）
    assert client.delete(f"/api/agents/{agent['id']}").status_code == 200
    assert client.delete(f"/api/tools/{tool['id']}").status_code == 200
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 200, resp.text
    new_agent = client.get(f"/api/agents/{resp.json()['id']}").json()
    assert new_agent["name"] == "客服Agent"
    assert new_agent["description"] == "客服描述"
    assert new_agent["system_prompt"] == "你是客服"
    assert new_agent["reasoning_mode"] == "tool_calling"
    assert new_agent["max_iterations"] == 5
    assert new_agent["temperature"] == 0.2
    assert new_agent["reasoning_effort"] == "low"
    # variables 经再次导出回读校验（GET 列表/详情接口不暴露 variables 字段，属既有行为）
    re_export = client.get(f"/api/agents/{new_agent['id']}/export").json()
    assert re_export["variables"] == [{"name": "用户名", "label": "用户名"}]
    # 工具被重建并绑定
    assert len(new_agent["tool_ids"]) == 1
    new_tool = client.get(f"/api/tools/{new_agent['tool_ids'][0]}").json()
    assert new_tool["name"] == "double工具"
    assert new_tool["tool_type"] == "builtin"
    assert new_tool["enabled"] is True
    assert new_tool["config_json"] == exported["tools"][0]["config_json"]

    # 重复导入：工具复用不重复建，Agent 允许重名
    tool_count = len(client.get("/api/tools").json())
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 200, resp.text
    assert len(client.get("/api/tools").json()) == tool_count
    second = client.get(f"/api/agents/{resp.json()['id']}").json()
    assert second["name"] == "客服Agent"
    assert second["tool_ids"] == new_agent["tool_ids"]


def test_agent_import_provider_missing_409(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"], name="无工具Agent")
    exported = client.get(f"/api/agents/{agent['id']}/export").json()
    # base_url 无匹配 → 409 中文
    exported["provider"]["base_url"] = "http://nowhere:8888/v1"
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 409
    assert "请先配置对应模型 Provider" in resp.json()["detail"]
    # 字段缺失 → 409 并列出缺失项
    del exported["provider"]["model_name"]
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 409
    assert "model_name" in resp.json()["detail"]
    # 失败不应产生新的 Agent（仅保留原 Agent）/ 任何工具
    assert [r["name"] for r in client.get("/api/agents").json()] == ["无工具Agent"]
    assert client.get("/api/tools").json() == []


def test_agent_import_provider_matches_by_url_model(client):
    """匹配键为 (base_url, model_name, provider_type)，与导出 name 无关。"""
    p = make_provider(client)
    exported = {
        "schema_version": 1, "type": "agent", "name": "改名ProviderAgent",
        "description": "", "system_prompt": "", "reasoning_mode": "tool_calling",
        "variables": [], "max_iterations": 10, "temperature": None,
        "reasoning_effort": None,
        "provider": {"name": "任意名", "provider_type": "custom",
                     "base_url": "http://localhost:9999/v1", "model_name": "fake-model"},
        "tools": [],
    }
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 200, resp.text
    imported = client.get(f"/api/agents/{resp.json()['id']}").json()
    assert imported["provider_id"] == p["id"]


def test_agent_import_dataset_tool_missing_dataset_400(client):
    p = make_provider(client)
    exported = {
        "schema_version": 1, "type": "agent", "name": "带库Agent",
        "description": "", "system_prompt": "", "reasoning_mode": "tool_calling",
        "variables": [], "max_iterations": 10, "temperature": None,
        "reasoning_effort": None,
        "provider": {"name": p["name"], "provider_type": "custom",
                     "base_url": p["base_url"], "model_name": p["model_name"]},
        "tools": [{"name": "kb工具", "tool_type": "dataset",
                   "config_json": {"dataset_id": 999, "top_k": 2}}],
    }
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 400
    assert "知识库" in resp.json()["detail"]
    # 事务回滚：不应创建任何工具 / Agent
    assert client.get("/api/tools").json() == []
    assert client.get("/api/agents").json() == []
    # dataset 存在时导入成功
    ds = make_dataset(client, provider_id=p["id"])
    exported["tools"][0]["config_json"]["dataset_id"] = ds["id"]
    resp = client.post("/api/agents/import", json=exported)
    assert resp.status_code == 200, resp.text
    imported = client.get(f"/api/agents/{resp.json()['id']}").json()
    assert len(imported["tool_ids"]) == 1
    tool = client.get(f"/api/tools/{imported['tool_ids'][0]}").json()
    assert tool["tool_type"] == "dataset"
    assert tool["config_json"]["dataset_id"] == ds["id"]


def test_agent_import_validation(client):
    # schema_version 不支持 / 类型错误 → 400
    resp = client.post("/api/agents/import", json={"schema_version": 2, "type": "agent"})
    assert resp.status_code == 400
    assert "schema_version" in resp.json()["detail"]
    resp = client.post("/api/agents/import", json={"schema_version": 1, "type": "workflow"})
    assert resp.status_code == 400
    assert "agent" in resp.json()["detail"]
    # 工具类型非法 → 400
    p = make_provider(client)
    resp = client.post("/api/agents/import", json={
        "schema_version": 1, "type": "agent", "name": "坏工具Agent",
        "provider": {"name": p["name"], "provider_type": "custom",
                     "base_url": p["base_url"], "model_name": p["model_name"]},
        "tools": [{"name": "x", "tool_type": "unknown"}],
    })
    assert resp.status_code == 400


def test_agent_import_type_validation(client):
    """P1-3 反序列化类型校验：reasoning_mode/temperature/max_iterations/variables 非法 → 400 中文。"""
    p = make_provider(client)
    base = {
        "schema_version": 1, "type": "agent", "name": "类型Agent",
        "provider": {"name": p["name"], "provider_type": "custom",
                     "base_url": p["base_url"], "model_name": p["model_name"]},
        "tools": [],
    }

    # reasoning_mode 不在白名单 → 400
    resp = client.post("/api/agents/import", json={**base, "reasoning_mode": "hacker"})
    assert resp.status_code == 400
    assert "reasoning_mode" in resp.json()["detail"]

    # temperature 为字符串 → 400
    resp = client.post("/api/agents/import", json={**base, "temperature": "0.5"})
    assert resp.status_code == 400
    assert "temperature" in resp.json()["detail"]
    # temperature=None 合法
    resp = client.post("/api/agents/import", json={**base, "temperature": None})
    assert resp.status_code == 200, resp.text

    # max_iterations 非整数 → 400；越界 → 400
    resp = client.post("/api/agents/import", json={**base, "max_iterations": "abc"})
    assert resp.status_code == 400
    assert "max_iterations" in resp.json()["detail"]
    resp = client.post("/api/agents/import", json={**base, "max_iterations": 0})
    assert resp.status_code == 400
    resp = client.post("/api/agents/import", json={**base, "max_iterations": 51})
    assert resp.status_code == 400

    # variables 非 list → 400；元素非 dict → 400；元素缺字符串 name → 400
    resp = client.post("/api/agents/import", json={**base, "variables": "x"})
    assert resp.status_code == 400
    resp = client.post("/api/agents/import", json={**base, "variables": [["a"]]})
    assert resp.status_code == 400
    resp = client.post("/api/agents/import", json={**base, "variables": [{"label": "无名"}]})
    assert resp.status_code == 400
    # 合法 variables → 导入成功（含 name 字符串）
    resp = client.post(
        "/api/agents/import",
        json={**base, "variables": [{"name": "客户名", "label": "客户名", "required": True}]},
    )
    assert resp.status_code == 200, resp.text
    imported = client.get(f"/api/agents/{resp.json()['id']}").json()
    assert imported["variables"] == [{"name": "客户名", "label": "客户名", "required": True}]


# ---------------------------------------------------------------------------
# workflow 导出
# ---------------------------------------------------------------------------
def test_workflow_export_shape(client):
    p = make_provider(client)
    tool = make_tool(
        client, name="double工具", tool_type="builtin",
        config_json={"code": "def double(x: int) -> int:\n    return x * 2"},
    )
    orch = make_agent(client, p["id"], name="编排者", reasoning_mode="plan_execute",
                      system_prompt="你是编排者", max_iterations=8, temperature=0.3,
                      reasoning_effort="medium", tool_ids=[tool["id"]])
    child = make_agent(client, p["id"], name="子专家", description="子描述",
                       system_prompt="你是专家", max_iterations=4, tool_ids=[tool["id"]])
    _set_variables(orch["id"], [{"name": "主题", "label": "主题"}])
    wf = client.post("/api/workflows", json={
        "name": "调研流程", "description": "流程描述",
        "orchestrator_agent_id": orch["id"], "child_agent_ids": [child["id"]],
        "max_iterations": 9, "max_sub_agent_calls": 6,
    }).json()

    exported = client.get(f"/api/workflows/{wf['id']}/export").json()
    assert exported["schema_version"] == 1
    assert exported["type"] == "workflow"
    assert exported["name"] == "调研流程"
    assert exported["description"] == "流程描述"
    assert exported["max_iterations"] == 9
    assert exported["max_sub_agent_calls"] == 6
    # orchestrator：agent 元信息，不含 provider / tools 细节
    assert exported["orchestrator"] == {
        "name": "编排者", "description": "", "reasoning_mode": "plan_execute",
        "system_prompt": "你是编排者", "max_iterations": 8, "temperature": 0.3,
        "reasoning_effort": "medium", "variables": [{"name": "主题", "label": "主题"}],
    }
    assert "provider" not in exported["orchestrator"]
    assert "tools" not in exported["orchestrator"]
    # children：同样式元信息列表
    assert exported["children"] == [{
        "name": "子专家", "description": "子描述", "reasoning_mode": "tool_calling",
        "system_prompt": "你是专家", "max_iterations": 4,
        "temperature": None, "reasoning_effort": None, "variables": [],
    }]
    # 编排器与子 Agent 共用同一工具 → 去重后仅 1 条
    assert len(exported["tools"]) == 1
    assert exported["tools"][0]["name"] == "double工具"
    assert exported["tools"][0]["config_json"] == {"code": "def double(x: int) -> int:\n    return x * 2"}


def test_workflow_export_not_found(client):
    assert client.get("/api/workflows/999/export").status_code == 404


# ---------------------------------------------------------------------------
# workflow 导入
# ---------------------------------------------------------------------------
def test_workflow_export_import_roundtrip(client):
    p = make_provider(client)
    orch = make_agent(client, p["id"], name="编排者")
    child = make_agent(client, p["id"], name="子专家")
    wf = client.post("/api/workflows", json={
        "name": "调研流程", "description": "流程描述",
        "orchestrator_agent_id": orch["id"], "child_agent_ids": [child["id"]],
        "max_iterations": 9, "max_sub_agent_calls": 6,
    }).json()
    exported = client.get(f"/api/workflows/{wf['id']}/export").json()

    resp = client.post("/api/workflows/import", json=exported)
    assert resp.status_code == 200, resp.text
    new_wf = client.get(f"/api/workflows/{resp.json()['id']}").json()
    assert new_wf["name"] == "调研流程"
    assert new_wf["description"] == "流程描述"
    assert new_wf["orchestrator_agent_id"] == orch["id"]   # 按 name 匹配到现有 Agent
    assert new_wf["child_agent_ids"] == [child["id"]]
    assert new_wf["max_iterations"] == 9
    assert new_wf["max_sub_agent_calls"] == 6
    # Agent 未被重建（Workflow 导入不重建 Agent）
    assert len(client.get("/api/agents").json()) == 2
    # max_iterations / max_sub_agent_calls 缺失 → 默认 15/20
    del exported["max_iterations"]
    del exported["max_sub_agent_calls"]
    resp = client.post("/api/workflows/import", json=exported)
    assert resp.status_code == 200, resp.text
    fallback = client.get(f"/api/workflows/{resp.json()['id']}").json()
    assert fallback["max_iterations"] == 15
    assert fallback["max_sub_agent_calls"] == 20


def test_workflow_import_missing_agent_409(client):
    exported = {
        "schema_version": 1, "type": "workflow", "name": "无agent流程",
        "description": "", "max_iterations": 15, "max_sub_agent_calls": 20,
        "orchestrator": {"name": "不存在的编排者"},
        "children": [], "tools": [],
    }
    resp = client.post("/api/workflows/import", json=exported)
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "不存在的编排者" in detail
    assert "/api/agents/import" in detail   # 错误信息说明需先导入 Agent
    assert "不重建 Agent" in detail
    # children 缺失同样 409
    p = make_provider(client)
    make_agent(client, p["id"], name="编排者")
    exported["orchestrator"]["name"] = "编排者"
    exported["children"] = [{"name": "缺失子Agent"}]
    resp = client.post("/api/workflows/import", json=exported)
    assert resp.status_code == 409
    assert "缺失子Agent" in resp.json()["detail"]
    # 失败不应创建 Workflow
    assert client.get("/api/workflows").json() == []


def test_workflow_import_self_reference_400(client):
    p = make_provider(client)
    make_agent(client, p["id"], name="同名单")
    exported = {
        "schema_version": 1, "type": "workflow", "name": "自引用",
        "description": "", "max_iterations": 15, "max_sub_agent_calls": 20,
        "orchestrator": {"name": "同名单"},
        "children": [{"name": "同名单"}],
        "tools": [],
    }
    resp = client.post("/api/workflows/import", json=exported)
    assert resp.status_code == 400
    assert "不能同时作为子 Agent" in resp.json()["detail"]


def test_workflow_import_validation(client):
    # schema_version / type 校验
    resp = client.post("/api/workflows/import", json={"schema_version": 2, "type": "workflow"})
    assert resp.status_code == 400
    assert "schema_version" in resp.json()["detail"]
    resp = client.post("/api/workflows/import", json={"schema_version": 1, "type": "agent"})
    assert resp.status_code == 400
    assert "workflow" in resp.json()["detail"]
    # children 重名 → 400
    p = make_provider(client)
    make_agent(client, p["id"], name="a")
    make_agent(client, p["id"], name="b")
    resp = client.post("/api/workflows/import", json={
        "schema_version": 1, "type": "workflow", "name": "重名",
        "orchestrator": {"name": "a"},
        "children": [{"name": "b"}, {"name": "b"}],
    })
    assert resp.status_code == 400
    assert "重复" in resp.json()["detail"]
    # 多个同名 Agent → 400
    make_agent(client, p["id"], name="b")
    resp = client.post("/api/workflows/import", json={
        "schema_version": 1, "type": "workflow", "name": "同名",
        "orchestrator": {"name": "a"},
        "children": [{"name": "b"}],
    })
    assert resp.status_code == 400
    assert "同名" in resp.json()["detail"]


def test_workflow_import_int_validation(client):
    """P1-3：max_iterations / max_sub_agent_calls 非数字 → 400 中文；0 是合法值。"""
    p = make_provider(client)
    make_agent(client, p["id"], name="a")
    base = {
        "schema_version": 1, "type": "workflow", "name": "数字校验",
        "orchestrator": {"name": "a"}, "children": [], "tools": [],
    }
    resp = client.post("/api/workflows/import", json={**base, "max_iterations": "abc"})
    assert resp.status_code == 400
    assert "max_iterations" in resp.json()["detail"]
    resp = client.post("/api/workflows/import", json={**base, "max_sub_agent_calls": [1]})
    assert resp.status_code == 400
    assert "max_sub_agent_calls" in resp.json()["detail"]
    # 0 不再被 or 吞掉：显式 0 → 落库 0（非法值之外的边界语义）
    resp = client.post(
        "/api/workflows/import", json={**base, "max_iterations": 0, "max_sub_agent_calls": 0}
    )
    assert resp.status_code == 200, resp.text
    new_wf = client.get(f"/api/workflows/{resp.json()['id']}").json()
    assert new_wf["max_iterations"] == 0
    assert new_wf["max_sub_agent_calls"] == 0
