"""/api/tasks 端点 + 任务队列 worker 集成测试。

说明：本轮 tasks 路由未挂载到 main.py（第 3 轮挂载），本文件在测试进程内
额外 include 一次，仅影响测试会话（新增前缀 /api/tasks 无冲突）。
"""
import asyncio
import json
import time

import pytest
from sqlalchemy import text
from sqlmodel import Session

from conftest import create_text_doc, make_dataset, make_provider, upload_text_doc
from app.core.tasks import TaskWorker
from app.db import engine
from app.main import app
from app.models import Agent, Dataset, DatasetDocument, EvalRun, Provider, Task

# 测试专用：挂载本轮未接入 main.py 的 tasks 路由
from app.api.tasks import router as tasks_router

app.include_router(tasks_router)

DOC_A = (
    "alpha 量子计算基础教程。"
    "第一段介绍量子比特与叠加态原理。"
    "第二段讲解量子门操作。"
)


@pytest.fixture(autouse=True)
def clean_tasks():
    """task 表不在 conftest 的 clean_db 清单内，本模块自清理（防跨用例残留）。"""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM task"))
        conn.execute(text("DELETE FROM evalrun"))
    yield


def _wait_task(task_id: int, timeout: float = 8.0) -> Task:
    """轮询 DB 直到任务进入终态（worker 在 TestClient portal 事件循环后台执行）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with Session(engine) as session:
            task = session.get(Task, task_id)
            if task and task.status in ("succeeded", "failed"):
                return task
        time.sleep(0.05)
    raise AssertionError(f"task {task_id} 未在 {timeout}s 内完成，请检查 worker 是否运行")


# ---------------------------------------------------------------------------
# 端点：详情 / 列表
# ---------------------------------------------------------------------------
def _mk_economy_dataset(client):
    provider = make_provider(client)
    return make_dataset(client, provider_id=provider["id"], indexing_technique="economy")


def test_get_task_detail_and_404(client):
    ds = _mk_economy_dataset(client)
    assert client.get("/api/tasks/999999").status_code == 404
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload?async=true",
        files={"file": ("a.txt", DOC_A.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    task = _wait_task(task_id)
    assert task.status == "succeeded"
    resp = client.get(f"/api/tasks/{task_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == task_id
    assert body["type"] == "index_doc"
    assert body["status"] == "succeeded"
    assert body["error"] == ""
    doc_id = client.get(f"/api/datasets/{ds['id']}/documents").json()[0]["id"]
    assert json.loads(body["payload_json"])["doc_id"] == doc_id
    assert body["result_json"]
    assert body["created_at"]
    assert body["started_at"] and body["finished_at"]
    # 列表端点返回同形状
    resp = client.get("/api/tasks")
    assert resp.status_code == 200
    assert any(t["id"] == task_id for t in resp.json())


def test_list_tasks_filter_and_limit(client):
    with Session(engine) as session:
        t1 = Task(type="index_doc", status="succeeded", payload_json="{}", result_json="{}")
        t2 = Task(type="index_dataset", status="failed", payload_json="{}", error="boom")
        t3 = Task(type="eval_run", status="succeeded", payload_json="{}", result_json="{}")
        session.add_all([t1, t2, t3])
        session.commit()
        session.refresh(t1)
        session.refresh(t2)
        ids = [t1.id, t2.id, t3.id]
    resp = client.get("/api/tasks")
    rows = resp.json()
    assert [r["id"] for r in rows] == [ids[2], ids[1], ids[0]]   # 最新在前
    # status 过滤
    resp = client.get("/api/tasks", params={"status": "failed"})
    assert [r["id"] for r in resp.json()] == [ids[1]]
    assert resp.json()[0]["error"] == "boom"
    # limit
    resp = client.get("/api/tasks", params={"limit": 2})
    assert len(resp.json()) == 2
    # limit 越界收敛
    assert len(client.get("/api/tasks", params={"limit": 9999}).json()) == 3
    assert len(client.get("/api/tasks", params={"limit": 0}).json()) == 1


# ---------------------------------------------------------------------------
# 异步 enqueue → worker 执行（轮询 DB 状态）
# ---------------------------------------------------------------------------
def test_async_upload_enqueues_then_indexes(client):
    ds = _mk_economy_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload?async=true",
        files={"file": ("a.txt", DOC_A.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"task_id", "status"}
    assert body["status"] == "pending"
    task = _wait_task(body["task_id"])
    assert task.status == "succeeded"
    assert json.loads(task.result_json)["indexed"] is True
    # 文档已由 worker 完成索引
    rows = client.get(f"/api/datasets/{ds['id']}/documents").json()
    assert len(rows) == 1
    assert rows[0]["status"] == "ready"
    assert rows[0]["chunk_count"] > 0
    # 检索可用
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "keyword"},
    )
    assert resp.json()["total"] > 0


def test_async_text_create_and_reindex(client):
    ds = _mk_economy_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/text?async=true",
        json={"content": DOC_A},
    )
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    assert _wait_task(task_id).status == "succeeded"
    rows = client.get(f"/api/datasets/{ds['id']}/documents").json()
    assert len(rows) == 1 and rows[0]["status"] == "ready"
    # 异步重载单文档（改内容后 reindex?async=true）
    resp = client.post(f"/api/datasets/{ds['id']}/documents/{rows[0]['id']}/reindex?async=true")
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    assert _wait_task(task_id).status == "succeeded"
    # 全库重建异步
    resp = client.post(f"/api/datasets/{ds['id']}/reindex?async=true")
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    task = _wait_task(task_id)
    assert task.status == "succeeded"
    assert json.loads(task.result_json)["documents"] == 1


def test_async_reindex_missing_doc_404(client):
    ds = _mk_economy_dataset(client)
    assert client.post(f"/api/datasets/{ds['id']}/documents/999/reindex?async=true").status_code == 404


def test_async_reindex_empty_dataset_succeeds(client):
    """P2: 空库全量重建（doc_ids 为空）→ 终态 succeeded（与同步路径 documents:0 成功对齐），不再 failed。"""
    ds = _mk_economy_dataset(client)
    resp = client.post(f"/api/datasets/{ds['id']}/reindex?async=true")
    assert resp.status_code == 200
    task = _wait_task(resp.json()["task_id"])
    assert task.status == "succeeded"
    assert json.loads(task.result_json) == {"indexed": 0}


def test_async_upload_index_failure_marks_task_failed(client):
    """high_quality 库 provider_id 指向不存在的 provider → 文档索引 failed →
    index_doc 异步任务终态必须 failed 且 error 非空、result_json 含失败文档数。"""
    provider = make_provider(client)
    ds = make_dataset(client, provider_id=provider["id"], indexing_technique="high_quality")
    # 直接改 DB 把 provider_id 置为不存在的 id：conftest fake_embeddings 不会生效（provider 缺失即抛错）
    with Session(engine) as session:
        row = session.get(Dataset, ds["id"])
        row.provider_id = 999999
        session.add(row)
        session.commit()
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload?async=true",
        files={"file": ("a.txt", DOC_A.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    task = _wait_task(resp.json()["task_id"])
    assert task.status == "failed"
    assert task.error
    assert json.loads(task.result_json)["failed_documents"] == 1
    # 文档侧状态与 task 一致
    rows = client.get(f"/api/datasets/{ds['id']}/documents").json()
    assert len(rows) == 1 and rows[0]["status"] == "failed"
    assert rows[0]["error"]


def test_async_reindex_dataset_partial_failure_succeeds(client):
    """全库重建部分失败 ≠ 任务失败：1 好 1 坏 → task 置 succeeded，
    result_json 含 indexed/failed/failed_documents，error 记首条失败原因。"""
    ds = _mk_economy_dataset(client)
    upload_text_doc(client, ds["id"], DOC_A, name="a.txt")   # 好文档 → ready
    upload_text_doc(client, ds["id"], "   ", name="b.txt")   # 坏文档（空内容切分失败）→ failed
    resp = client.post(f"/api/datasets/{ds['id']}/reindex?async=true")
    assert resp.status_code == 200
    task = _wait_task(resp.json()["task_id"])
    assert task.status == "succeeded"
    result = json.loads(task.result_json)
    assert result["indexed"] == 1
    assert result["failed"] == 1
    assert result["failed_documents"] == 1
    assert result["documents"] == 2
    assert task.error and "文档内容为空" in task.error   # 首条失败原因进 error 字段
    # 文档侧状态与 result 一致：好文档 ready、坏文档 failed
    rows = client.get(f"/api/datasets/{ds['id']}/documents").json()
    statuses = {r["name"]: r["status"] for r in rows}
    assert statuses["a.txt"] == "ready"
    assert statuses["b.txt"] == "failed"


def test_async_reindex_dataset_all_failed_marks_task_failed(client):
    """全库重建全部文档失败 → task 置 failed 且失败文档数正确（部分成功语义的边界）。"""
    ds = _mk_economy_dataset(client)
    for name in ("a.txt", "b.txt"):
        upload_text_doc(client, ds["id"], "   ", name=name)   # 空内容 → 全部索引失败
    resp = client.post(f"/api/datasets/{ds['id']}/reindex?async=true")
    assert resp.status_code == 200
    task = _wait_task(resp.json()["task_id"])
    assert task.status == "failed"
    assert task.error
    assert json.loads(task.result_json)["failed_documents"] == 2


# ---------------------------------------------------------------------------
# worker 单测（asyncio 独立事件循环）
# ---------------------------------------------------------------------------
def test_worker_runs_index_doc_task():
    with Session(engine) as session:
        provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(provider)
        session.commit()
        session.refresh(provider)
        ds = Dataset(name="ds", indexing_technique="economy", provider_id=provider.id)
        session.add(ds)
        session.commit()
        session.refresh(ds)
        doc = DatasetDocument(dataset_id=ds.id, name="d.txt",
                              content="人工智能 深度学习 测试内容", status="pending")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        task = Task(type="index_doc", status="pending",
                    payload_json=json.dumps({"dataset_id": ds.id, "doc_id": doc.id}))
        session.add(task)
        session.commit()
        session.refresh(task)
        tid, ds_id, doc_id = task.id, ds.id, doc.id

    async def run():
        worker = TaskWorker()
        worker._queue = asyncio.Queue()
        await worker._run_task(tid)

    asyncio.run(run())
    with Session(engine) as session:
        t = session.get(Task, tid)
        assert t.status == "succeeded"
        assert json.loads(t.result_json)["doc_id"] == doc_id
        d = session.get(DatasetDocument, doc_id)
        assert d.status == "ready"
        assert d.chunk_count > 0
        assert session.get(Dataset, ds_id).status == "ready"


def test_worker_marks_bad_payload_failed():
    with Session(engine) as session:
        task = Task(type="index_doc", status="pending", payload_json='{"dataset_id": null}')
        session.add(task)
        session.commit()
        session.refresh(task)
        tid = task.id

    async def run():
        worker = TaskWorker()
        worker._queue = asyncio.Queue()
        await worker._run_task(tid)

    asyncio.run(run())
    with Session(engine) as session:
        t = session.get(Task, tid)
        assert t.status == "failed"
        assert t.error
        assert t.finished_at is not None


def test_worker_illegal_json_payload_marks_failed_not_stuck_running():
    """P1-1 非法 JSON payload → worker 置 failed 终态（绝不卡死 running）。"""
    with Session(engine) as session:
        task = Task(type="index_doc", status="pending",
                    payload_json='{"dataset_id": 1, "doc_id": 2, broken')
        session.add(task)
        session.commit()
        session.refresh(task)
        tid = task.id

    async def run():
        worker = TaskWorker()
        worker._queue = asyncio.Queue()
        await worker._run_task(tid)

    asyncio.run(run())
    with Session(engine) as session:
        t = session.get(Task, tid)
        assert t.status == "failed"
        assert "payload 解析失败" in t.error
        assert t.started_at is not None      # 已置过 running（先 running 后解析）
        assert t.finished_at is not None     # 有终态时间戳，未卡死


def test_concurrent_index_tasks_same_dataset_serialized(monkeypatch):
    """P1-4 同数据集并发两个 index_doc 任务：数据集锁串行化，两个都 succeeded。"""
    from app.api import datasets as datasets_api

    with Session(engine) as session:
        provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(provider)
        session.commit()
        session.refresh(provider)
        ds = Dataset(name="ds", indexing_technique="economy", provider_id=provider.id)
        session.add(ds)
        session.commit()
        session.refresh(ds)
        doc_ids = []
        tids = []
        for i in range(2):
            doc = DatasetDocument(dataset_id=ds.id, name=f"d{i}.txt",
                                  content="人工智能 深度学习 测试内容", status="pending")
            session.add(doc)
            session.commit()
            session.refresh(doc)
            task = Task(type="index_doc", status="pending",
                        payload_json=json.dumps({"dataset_id": ds.id, "doc_id": doc.id}))
            session.add(task)
            session.commit()
            session.refresh(task)
            doc_ids.append(doc.id)   # 会话内快照 id，避免 detached 实例懒加载报错
            tids.append(task.id)
        ds_id = ds.id

    real = datasets_api._run_index
    state = {"active": 0, "max_active": 0, "calls": 0}

    def probe(dataset_id, doc_id):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.05)   # 拉大重叠窗口：锁失效时必然出现并行
        try:
            real(dataset_id, doc_id)
        finally:
            state["active"] -= 1
        state["calls"] += 1

    monkeypatch.setattr(datasets_api, "_run_index", probe)

    async def run():
        worker = TaskWorker()
        worker._queue = asyncio.Queue()
        await asyncio.gather(worker._run_task(tids[0]), worker._run_task(tids[1]))

    asyncio.run(run())
    with Session(engine) as session:
        for tid in tids:
            assert session.get(Task, tid).status == "succeeded"
        for did in doc_ids:
            assert session.get(DatasetDocument, did).status == "ready"
        assert session.get(Dataset, ds_id).status == "ready"
    assert state["calls"] == 2
    assert state["max_active"] == 1   # 锁生效：任意时刻最多一个索引在跑


def test_cleanup_leftover_marks_stale_eval_runs_failed():
    """P1-7 协作契约：_cleanup_leftover 清理 Task 后，遗留 pending/running EvalRun 置 failed。"""
    with Session(engine) as session:
        agent = Agent(name="评测agent", provider_id=1)
        session.add(agent)
        session.commit()
        session.refresh(agent)
        pending = EvalRun(agent_id=agent.id, status="pending", dataset_json="[]")
        running = EvalRun(agent_id=agent.id, status="running", dataset_json="[]")
        done = EvalRun(agent_id=agent.id, status="succeeded", dataset_json="[]")
        session.add_all([pending, running, done])
        session.commit()
        ids = [pending.id, running.id, done.id]

    TaskWorker()._cleanup_leftover()
    with Session(engine) as session:
        assert session.get(EvalRun, ids[0]).status == "failed"
        assert session.get(EvalRun, ids[1]).status == "failed"
        assert session.get(EvalRun, ids[2]).status == "succeeded"   # 非遗留不受影响


def test_cleanup_leftover_tasks_on_start():
    with Session(engine) as session:
        t1 = Task(type="index_doc", status="pending", payload_json="{}")
        t2 = Task(type="eval_run", status="running", payload_json="{}")
        t3 = Task(type="index_doc", status="succeeded", payload_json="{}")
        session.add_all([t1, t2, t3])
        session.commit()
        ids = [t1.id, t2.id, t3.id]

    TaskWorker()._cleanup_leftover()   # 同步方法，无需事件循环
    with Session(engine) as session:
        assert session.get(Task, ids[0]).status == "failed"
        assert session.get(Task, ids[1]).status == "failed"
        assert session.get(Task, ids[2]).status == "succeeded"
        assert session.get(Task, ids[0]).error == "服务重启中断"


def test_enqueue_without_loop_marks_failed():
    """同步上下文（无事件循环）入队 → 置 failed，不阻塞调用方。"""
    worker = TaskWorker()
    with Session(engine) as session:
        task = worker.enqueue(session, "index_doc", {"dataset_id": 1, "doc_id": 1})
        assert task.status == "failed"
        assert "未启动" in task.error
