"""P1-5 回归：Agent.variables 创建/更新持久化与回显。"""
from conftest import make_agent, make_provider
from sqlmodel import Session

from app.db import engine
from app.models import Agent


def test_agent_variables_persist_and_echo(client):
    p = make_provider(client)
    variables = [
        {"name": "customer_name", "label": "客户姓名", "required": True},
        {"name": "city", "label": "城市", "required": False, "default": "上海"},
    ]
    resp = client.post(
        "/api/agents",
        json={"name": "变量Agent", "provider_id": p["id"], "variables": variables},
    )
    assert resp.status_code == 200, resp.text
    agent = resp.json()
    assert agent["variables"] == variables

    detail = client.get(f"/api/agents/{agent['id']}").json()
    assert detail["variables"] == variables

    with Session(engine) as session:
        row = session.get(Agent, agent["id"])
        import json as _json

        assert _json.loads(row.variables_json) == variables


def test_agent_variables_patch_updates(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    assert agent["variables"] == []

    new_vars = [{"name": "sku", "label": "商品编码", "required": True}]
    resp = client.patch(
        f"/api/agents/{agent['id']}",
        json={"name": "改名", "variables": new_vars},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "改名"
    assert resp.json()["variables"] == new_vars

    detail = client.get(f"/api/agents/{agent['id']}").json()
    assert detail["variables"] == new_vars

    resp = client.patch(f"/api/agents/{agent['id']}", json={"variables": []})
    assert resp.status_code == 200
    assert resp.json()["variables"] == []


def test_agent_variables_default_empty(client):
    p = make_provider(client)
    agent = make_agent(client, p["id"])
    assert client.get(f"/api/agents/{agent['id']}").json()["variables"] == []
    rows = client.get("/api/agents").json()
    assert rows[0]["variables"] == []
