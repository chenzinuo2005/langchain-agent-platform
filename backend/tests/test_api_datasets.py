"""/api/datasets 端点集成测试（主路径 + 错误路径）。"""
import json

import pytest
from sqlmodel import Session, select

from conftest import (
    FILES_ROOT,
    create_text_doc,
    make_dataset,
    make_provider,
    make_tool,
    upload_text_doc,
)
from app.api.datasets import DATA_DIR
from app.db import engine
from app.models import Dataset, DatasetDocument, DocumentSegment, KeywordIndex, Provider

DOC_A = (
    "alpha 量子计算基础教程。"
    "第一段介绍量子比特与叠加态原理。"
    "第二段讲解量子门操作。"
    "第三段讨论量子纠错编码。"
)
DOC_B = (
    "beta 财务报表审计流程。"
    "第一段介绍凭证核对步骤。"
    "第二段讲解抽样方法。"
    "第三段讨论审计底稿归档。"
)


def _mk_hq_dataset(client, **kw):
    return make_dataset(client, provider_id=make_provider(client)["id"], **kw)


def _set_doc_content(doc_id: int, content: str) -> None:
    with Session(engine) as session:
        doc = session.get(DatasetDocument, doc_id)
        doc.content = content
        session.add(doc)
        session.commit()


def _db_segments(dataset_id: int, document_id: int | None = None) -> list[DocumentSegment]:
    with Session(engine) as session:
        stmt = select(DocumentSegment).where(DocumentSegment.dataset_id == dataset_id)
        if document_id is not None:
            stmt = stmt.where(DocumentSegment.document_id == document_id)
        stmt = stmt.order_by(DocumentSegment.position)
        return session.exec(stmt).all()


# ---------------------------------------------------------------------------
# 创建
# ---------------------------------------------------------------------------
def test_create_dataset_defaults(client):
    ds = _mk_hq_dataset(client)
    assert ds["status"] == "none"
    assert ds["indexing_technique"] == "high_quality"
    assert ds["doc_count"] == 0 and ds["segment_count"] == 0 and ds["embedding_dim"] == 0
    assert ds["index_config"]["chunk_size"] == 600
    assert ds["index_config"]["chunk_overlap"] == 60
    assert ds["retrieve_config"] == {
        "search_method": "hybrid",
        "top_k": 5,
        "score_threshold": 0.3,
        "rerank": {"enabled": False, "model": "bge-reranker-v2-m3", "top_n": 30},
    }
    assert ds["tools"] == []


def test_create_dataset_custom_configs(client):
    ds = _mk_hq_dataset(
        client,
        embedding_model="custom-emb",
        index_config={"chunk_size": 300, "custom_key": 1},
        retrieve_config={"search_method": "keyword", "top_k": 2},
    )
    assert ds["embedding_model"] == "custom-emb"
    assert ds["index_config"]["chunk_size"] == 300
    assert ds["index_config"]["chunk_overlap"] == 60      # 默认合并
    assert ds["index_config"]["custom_key"] == 1
    assert ds["retrieve_config"]["search_method"] == "keyword"
    assert ds["retrieve_config"]["top_k"] == 2
    assert ds["retrieve_config"]["score_threshold"] == 0.3  # 未覆盖则保留默认


def test_create_dataset_provider_not_found(client):
    resp = client.post("/api/datasets", json={"name": "x", "provider_id": 999})
    assert resp.status_code == 404
    assert "provider" in resp.json()["detail"]


def test_create_dataset_disabled_provider_high_quality(client):
    provider = make_provider(client)
    client.patch(f"/api/providers/{provider['id']}", json={"enabled": False})
    resp = client.post(
        "/api/datasets", json={"name": "x", "provider_id": provider["id"]}
    )
    assert resp.status_code == 400
    assert "已禁用" in resp.json()["detail"]


def test_create_dataset_disabled_provider_economy_allowed(client):
    provider = make_provider(client)
    client.patch(f"/api/providers/{provider['id']}", json={"enabled": False})
    resp = client.post(
        "/api/datasets",
        json={"name": "x", "provider_id": provider["id"], "indexing_technique": "economy"},
    )
    assert resp.status_code == 200
    assert resp.json()["indexing_technique"] == "economy"


# ---------------------------------------------------------------------------
# 列表 / 详情 / 更新 / 删除
# ---------------------------------------------------------------------------
def test_list_datasets_with_tools_aggregation(client):
    ds = _mk_hq_dataset(client, name="知识库A")
    tool = make_tool(client, name="kb工具", tool_type="dataset",
                     config_json={"dataset_id": ds["id"]})
    ds2 = _mk_hq_dataset(client, name="知识库B")
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    items = resp.json()
    assert {i["id"] for i in items} == {ds["id"], ds2["id"]}
    by_id = {i["id"]: i for i in items}
    assert by_id[ds["id"]]["tools"] == [{"id": tool["id"], "name": "kb工具"}]
    assert by_id[ds2["id"]]["tools"] == []
    # 单条详情同样聚合 tools
    resp = client.get(f"/api/datasets/{ds['id']}")
    assert resp.json()["tools"] == [{"id": tool["id"], "name": "kb工具"}]


def test_get_dataset_not_found(client):
    assert client.get("/api/datasets/999").status_code == 404


def test_patch_dataset_configs(client):
    ds = _mk_hq_dataset(client)
    resp = client.patch(
        f"/api/datasets/{ds['id']}",
        json={
            "name": "改名",
            "retrieve_config": {"search_method": "keyword", "top_k": 3},
            "index_config": {"chunk_size": 200},
        },
    )
    assert resp.status_code == 200
    item = resp.json()
    assert item["name"] == "改名"
    assert item["retrieve_config"]["search_method"] == "keyword"
    assert item["retrieve_config"]["top_k"] == 3
    assert item["retrieve_config"]["score_threshold"] == 0.3
    assert item["index_config"]["chunk_size"] == 200
    assert item["index_config"]["chunk_overlap"] == 60
    assert "detail" in item and "index_config" in item["detail"]  # rebuild 提示


def test_patch_dataset_not_found(client):
    assert client.patch("/api/datasets/999", json={"name": "x"}).status_code == 404


def test_patch_dataset_provider_checks(client):
    ds = _mk_hq_dataset(client)
    # 不存在的 provider → 404
    resp = client.patch(f"/api/datasets/{ds['id']}", json={"provider_id": 999})
    assert resp.status_code == 404
    # 切到已禁用 provider（high_quality）→ 400
    disabled = make_provider(client, name="禁用供应商")
    client.patch(f"/api/providers/{disabled['id']}", json={"enabled": False})
    resp = client.patch(f"/api/datasets/{ds['id']}", json={"provider_id": disabled["id"]})
    assert resp.status_code == 400
    assert "已禁用" in resp.json()["detail"]
    # economy 不受禁用 provider 限制
    resp = client.patch(
        f"/api/datasets/{ds['id']}",
        json={"provider_id": disabled["id"], "indexing_technique": "economy"},
    )
    assert resp.status_code == 200


def test_delete_dataset_referenced_by_tool(client):
    ds = _mk_hq_dataset(client)
    tool = make_tool(client, name="绑定工具", tool_type="dataset",
                     config_json={"dataset_id": ds["id"]})
    resp = client.delete(f"/api/datasets/{ds['id']}")
    assert resp.status_code == 400
    assert "绑定工具" in resp.json()["detail"]
    # 解绑后可删
    client.delete(f"/api/tools/{tool['id']}")
    assert client.delete(f"/api/datasets/{ds['id']}").status_code == 200


def test_delete_dataset_not_found(client):
    assert client.delete("/api/datasets/999").status_code == 404


def test_delete_dataset_cascade(client):
    ds = _mk_hq_dataset(client)
    doc_upload = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    doc_text = create_text_doc(client, ds["id"], DOC_B, name="b.txt")
    upload_file = FILES_ROOT / str(ds["id"]) / f"{doc_upload['id']}_a.txt"
    assert upload_file.is_file()
    assert len(_db_segments(ds["id"])) > 0
    with Session(engine) as session:
        assert session.exec(
            select(KeywordIndex).where(KeywordIndex.dataset_id == ds["id"])
        ).all()
    resp = client.delete(f"/api/datasets/{ds['id']}")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    with Session(engine) as session:
        assert session.get(Dataset, ds["id"]) is None
        assert session.get(DatasetDocument, doc_upload["id"]) is None
        assert session.get(DatasetDocument, doc_text["id"]) is None
        assert not session.exec(
            select(DocumentSegment).where(DocumentSegment.dataset_id == ds["id"])
        ).all()
        assert not session.exec(
            select(KeywordIndex).where(KeywordIndex.dataset_id == ds["id"])
        ).all()
    assert not upload_file.exists()


# ---------------------------------------------------------------------------
# 文档上传 / 文本创建
# ---------------------------------------------------------------------------
def test_upload_txt_indexed(client):
    ds = _mk_hq_dataset(client)
    doc = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    assert doc["source_type"] == "upload"
    assert doc["status"] == "ready"
    assert doc["chunk_count"] > 0
    assert doc["error"] == ""
    # 落盘文件存在
    f = FILES_ROOT / str(ds["id"]) / f"{doc['id']}_a.txt"
    assert f.is_file()
    assert f.read_bytes().decode("utf-8") == DOC_A
    # 库级统计 + embedding_dim 回填
    item = client.get(f"/api/datasets/{ds['id']}").json()
    assert item["status"] == "ready"
    assert item["doc_count"] == 1
    assert item["segment_count"] == doc["chunk_count"]
    assert item["embedding_dim"] == 8


def test_upload_md(client):
    ds = _mk_hq_dataset(client)
    doc = upload_text_doc(client, ds["id"], "# 标题\n" + DOC_B, name="b.md")
    assert doc["status"] == "ready"
    assert (FILES_ROOT / str(ds["id"]) / f"{doc['id']}_b.md").is_file()


def test_upload_invalid_extension(client):
    ds = _mk_hq_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("a.exe", b"x", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "txt/md/pdf/docx/pptx/xlsx" in resp.json()["detail"]


def test_upload_too_large(client):
    ds = _mk_hq_dataset(client)
    big = b"a" * (20 * 1024 * 1024 + 1)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("big.txt", big, "text/plain")},
    )
    assert resp.status_code == 413


def test_upload_dataset_not_found(client):
    resp = client.post(
        "/api/datasets/999/documents/upload",
        files={"file": ("a.txt", b"x", "text/plain")},
    )
    assert resp.status_code == 404


def test_upload_empty_content_fails_doc(client):
    ds = _mk_hq_dataset(client)
    doc = upload_text_doc(client, ds["id"], "   \n  ", name="empty.txt")
    assert doc["status"] == "failed"
    assert "空" in doc["error"]
    item = client.get(f"/api/datasets/{ds['id']}").json()
    assert item["status"] == "failed"


def test_upload_index_failure_provider_deleted(client):
    """high_quality 库 embedding 时 provider 已删 → 文档标记 failed，接口不抛 500。"""
    ds = _mk_hq_dataset(client)
    with Session(engine) as session:
        session.delete(session.get(Provider, ds["provider_id"]))
        session.commit()
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("a.txt", DOC_A.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    doc = resp.json()
    assert doc["status"] == "failed"
    assert "provider" in doc["error"]


def test_create_text_document(client):
    ds = _mk_hq_dataset(client)
    doc = create_text_doc(client, ds["id"], DOC_A)
    assert doc["source_type"] == "text"
    assert doc["status"] == "ready"
    assert doc["name"].startswith("text_") and doc["name"].endswith(".txt")
    assert doc["size_bytes"] == len(DOC_A.encode("utf-8"))
    # text 文档不落盘
    assert list((FILES_ROOT / str(ds["id"]) / f"{doc['id']}_*").glob("*")) == []
    # 自定义 name
    doc2 = create_text_doc(client, ds["id"], DOC_B, name="自定义.txt")
    assert doc2["name"] == "自定义.txt"


def test_create_text_too_large(client):
    ds = _mk_hq_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/text",
        json={"content": "a" * (100 * 1024 + 1)},
    )
    assert resp.status_code == 400
    assert "100KB" in resp.json()["detail"]


def test_create_text_dataset_not_found(client):
    resp = client.post("/api/datasets/999/documents/text", json={"content": "x"})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 文档列表 / 详情 / 更新 / 删除
# ---------------------------------------------------------------------------
def test_list_documents_and_filters(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    d2 = create_text_doc(client, ds["id"], DOC_B, name="b.txt")
    assert len(client.get(f"/api/datasets/{ds['id']}/documents").json()) == 2
    # status 过滤
    rows = client.get(f"/api/datasets/{ds['id']}/documents", params={"status": "ready"}).json()
    assert len(rows) == 2
    rows = client.get(f"/api/datasets/{ds['id']}/documents", params={"status": "failed"}).json()
    assert rows == []
    # enabled 过滤
    client.patch(f"/api/datasets/{ds['id']}/documents/{d2['id']}", json={"enabled": False})
    rows = client.get(f"/api/datasets/{ds['id']}/documents", params={"enabled": "false"}).json()
    assert [r["id"] for r in rows] == [d2["id"]]
    rows = client.get(f"/api/datasets/{ds['id']}/documents", params={"enabled": "true"}).json()
    assert [r["id"] for r in rows] == [d1["id"]]
    # 列表不含 content
    assert "content" not in rows[0]
    # 404
    assert client.get("/api/datasets/999/documents").status_code == 404


def test_get_document_detail(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    resp = client.get(f"/api/datasets/{ds['id']}/documents/{d1['id']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["content"] == DOC_A
    assert body["name"] == "a.txt"
    # 404：不存在 / 跨库
    assert client.get(f"/api/datasets/{ds['id']}/documents/999").status_code == 404
    ds2 = _mk_hq_dataset(client)
    assert client.get(f"/api/datasets/{ds2['id']}/documents/{d1['id']}").status_code == 404


def test_update_document(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    resp = client.patch(
        f"/api/datasets/{ds['id']}/documents/{d1['id']}", json={"name": "新名.txt"}
    )
    assert resp.status_code == 200
    assert resp.json()["name"] == "新名.txt"
    assert resp.json()["enabled"] is True
    assert client.patch(f"/api/datasets/{ds['id']}/documents/999", json={"name": "x"}).status_code == 404


def test_delete_document_cascade(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    upload_file = FILES_ROOT / str(ds["id"]) / f"{d1['id']}_a.txt"
    assert len(_db_segments(ds["id"], d1["id"])) == d1["chunk_count"]
    with Session(engine) as session:
        assert session.exec(
            select(KeywordIndex).where(KeywordIndex.document_id == d1["id"])
        ).all()
    resp = client.delete(f"/api/datasets/{ds['id']}/documents/{d1['id']}")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    with Session(engine) as session:
        assert session.get(DatasetDocument, d1["id"]) is None
        assert not session.exec(
            select(DocumentSegment).where(DocumentSegment.document_id == d1["id"])
        ).all()
        assert not session.exec(
            select(KeywordIndex).where(KeywordIndex.document_id == d1["id"])
        ).all()
    assert not upload_file.exists()
    # 库统计回落
    item = client.get(f"/api/datasets/{ds['id']}").json()
    assert item["doc_count"] == 0
    assert item["segment_count"] == 0
    assert item["status"] == "none"
    # 404
    assert client.delete(f"/api/datasets/{ds['id']}/documents/999").status_code == 404


def test_disabled_document_excluded_from_retrieval(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    d2 = upload_text_doc(client, ds["id"], "alpha 仅出现于此段。", name="b.txt")
    client.patch(f"/api/datasets/{ds['id']}/documents/{d2['id']}", json={"enabled": False})
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "keyword"},
    )
    assert resp.status_code == 200
    assert resp.json()["total"] == 0 or all(
        h["document_id"] != d2["id"] for h in resp.json()["hits"]
    )


# ---------------------------------------------------------------------------
# 预览 / 重建
# ---------------------------------------------------------------------------
def test_preview_uses_doc_content_and_custom_config(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    # 缺省：用文档 content + 库级 index_config（chunk_size=600）→ 单块
    resp = client.post(f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview", json={})
    assert resp.status_code == 200
    default = resp.json()
    assert default["total"] == 1
    assert default["chunks"][0]["index"] == 1
    assert "content" in default["chunks"][0] and "tokens" in default["chunks"][0]
    # 自定义 index_config：chunk_size 变小 → 块数增多
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview",
        json={"index_config": {"chunk_size": 50, "chunk_overlap": 0}},
    )
    small = resp.json()
    assert small["total"] > default["total"]
    # 自定义 content 优先
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview",
        json={"content": "自定义内容。"},
    )
    assert resp.json()["chunks"][0]["content"] == "自定义内容。"
    # 404
    assert client.post(f"/api/datasets/{ds['id']}/documents/999/preview", json={}).status_code == 404


def test_preview_invalid_chunk_size(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview",
        json={"index_config": {"chunk_size": 10}},
    )
    assert resp.status_code == 400
    assert "chunk_size" in resp.json()["detail"]


def test_preview_parent_chunk_two_level(client):
    """P2: 启用 parent_chunk 的 preview 返回两级结构（parents 存在、chunks 为子块）；
    未启用时不返回 parents（旧响应字节兼容）。"""
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    # 未启用：响应不含 parents 键
    resp = client.post(f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview", json={})
    assert resp.status_code == 200
    assert "parents" not in resp.json()
    # 启用：三段内容（\n\n 分隔，每段 200+ 字符）→ 每段一个父块，段内按 50 字符切子块
    long_content = "\n\n".join(f"第{i}段" + "内容填充" * 50 for i in range(3))
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/{d1['id']}/preview",
        json={
            "content": long_content,
            "index_config": {
                "chunk_size": 50,
                "chunk_overlap": 0,
                "parent_chunk": {"enabled": True, "chunk_size": 300,
                                 "separators": ["\n\n", "\n"]},
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "parents" in body
    assert "chunks" in body
    assert body["total"] == len(body["chunks"])
    assert len(body["parents"]) == 3
    assert all({"index", "content", "tokens"} <= set(p) for p in body["parents"])
    # chunks 为子块（父块切分后的子片段），子块数 > 父块数
    assert len(body["chunks"]) > len(body["parents"])
    assert all({"index", "content", "tokens"} <= set(c) for c in body["chunks"])
    assert all(c["content"] != p["content"] for c in body["chunks"] for p in body["parents"])


def test_extract_text_output_too_large_raises():
    """P2: 解析后文本超过 500 万字符 → ValueError 中文提示（txt 分支同样受上限约束）。"""
    from app.core.rag.extractors import MAX_EXTRACT_CHARS, extract_text

    with pytest.raises(ValueError) as ei:
        extract_text("big.txt", b"a" * (MAX_EXTRACT_CHARS + 1))
    assert "500 万字符" in str(ei.value)


def test_reindex_document_content_changed(client):
    ds = _mk_hq_dataset(client)
    d1 = upload_text_doc(client, ds["id"], "短文一。", name="a.txt")
    assert d1["chunk_count"] == 1
    old_seg = _db_segments(ds["id"], d1["id"])[0]
    long_content = "。".join(f"第{i}段内容介绍量子检索技术要点。" for i in range(60))
    _set_doc_content(d1["id"], long_content)
    resp = client.post(f"/api/datasets/{ds['id']}/documents/{d1['id']}/reindex")
    assert resp.status_code == 200
    assert resp.json()["chunk_count"] > 1
    segs = _db_segments(ds["id"], d1["id"])
    assert len(segs) == resp.json()["chunk_count"]
    # 旧内容被替换（sqlite 无 AUTOINCREMENT 时 rowid 会复用，故按内容断言）
    assert all(s.content != old_seg.content for s in segs)
    assert all(s.position == i for i, s in enumerate(segs))
    assert client.post(f"/api/datasets/{ds['id']}/documents/999/reindex").status_code == 404


def test_reindex_dataset(client):
    ds = _mk_hq_dataset(client)
    upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    create_text_doc(client, ds["id"], DOC_B, name="b.txt")
    resp = client.post(f"/api/datasets/{ds['id']}/reindex")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "documents": 2}
    assert client.post("/api/datasets/999/reindex").status_code == 404


# ---------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------
def test_segments_pagination_and_filter(client):
    ds = _mk_hq_dataset(client)
    long_content = "。".join(f"第{i}段内容介绍量子检索技术要点。" for i in range(60))
    d1 = upload_text_doc(client, ds["id"], long_content, name="a.txt")
    d2 = create_text_doc(client, ds["id"], DOC_B, name="b.txt")
    total = d1["chunk_count"] + d2["chunk_count"]
    resp = client.get(f"/api/datasets/{ds['id']}/segments", params={"page_size": 3})
    body = resp.json()
    assert body["total"] == total
    assert len(body["items"]) == 3
    assert set(body["items"][0]) == {
        "id", "dataset_id", "document_id", "document_name", "chunk_index",
        "content", "tokens", "enabled",
    }
    assert body["items"][0]["dataset_id"] == ds["id"]
    # document_id 过滤
    resp = client.get(
        f"/api/datasets/{ds['id']}/segments", params={"document_id": d2["id"]}
    )
    body2 = resp.json()
    assert body2["total"] == d2["chunk_count"]
    assert all(i["document_id"] == d2["id"] for i in body2["items"])
    assert all(i["document_name"] == "b.txt" for i in body2["items"])
    # 分页
    resp = client.get(
        f"/api/datasets/{ds['id']}/segments",
        params={"document_id": d1["id"], "page": 2, "page_size": 5},
    )
    body3 = resp.json()
    assert body3["total"] == d1["chunk_count"]
    assert len(body3["items"]) == min(5, max(0, d1["chunk_count"] - 5))
    assert client.get("/api/datasets/999/segments").status_code == 404


def test_list_segments_returns_enabled(client):
    """P1-6 PATCH 禁用切片后 GET /segments 须回显 enabled=false。"""
    ds = _mk_hq_dataset(client)
    a = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    seg = _first_segment(ds["id"], a["id"])
    items = client.get(f"/api/datasets/{ds['id']}/segments").json()["items"]
    assert all(i["enabled"] is True for i in items)
    resp = client.patch(f"/api/datasets/{ds['id']}/segments/{seg.id}", json={"enabled": False})
    assert resp.status_code == 200
    items = client.get(f"/api/datasets/{ds['id']}/segments").json()["items"]
    by_id = {i["id"]: i for i in items}
    assert by_id[seg.id]["enabled"] is False
    assert all(i["enabled"] is True for i in items if i["id"] != seg.id)


# ---------------------------------------------------------------------------
# retrieve
# ---------------------------------------------------------------------------
def _seed_two_docs(client, name_a="a.txt", name_b="b.txt"):
    ds = _mk_hq_dataset(client)
    a = upload_text_doc(client, ds["id"], DOC_A, name=name_a)
    b = upload_text_doc(client, ds["id"], DOC_B, name=name_b)
    return ds, a, b


def test_retrieve_keyword(client):
    ds, a, b = _seed_two_docs(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "keyword"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "alpha"
    assert body["config_used"]["search_method"] == "keyword"
    assert body["total"] > 0
    assert all(h["document_id"] == a["id"] for h in body["hits"])
    assert all(h["source"] == "keyword" for h in body["hits"])
    assert all(h["score"] > 0 for h in body["hits"])
    assert set(body["hits"][0]) == {
        "segment_id", "document_id", "document_name", "chunk_index", "content", "score", "source",
    }


def test_retrieve_vector(client):
    ds, a, b = _seed_two_docs(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha 量子计算基础教程", "search_method": "vector"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] > 0
    hits = body["hits"]
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)          # 降序
    assert hits[0]["document_id"] == a["id"]                # 相关文档排第一
    assert all(h["source"] == "vector" for h in hits)


def test_retrieve_hybrid(client):
    ds, a, b = _seed_two_docs(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha 量子计算基础教程", "search_method": "hybrid"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] > 0
    assert all(h["source"] == "hybrid" for h in body["hits"])
    scores = [h["score"] for h in body["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert body["hits"][0]["document_id"] == a["id"]


def test_retrieve_default_config_used(client):
    ds, a, b = _seed_two_docs(client)
    # 不传任何参数 → 用库级 retrieve_config（hybrid/top_k=5/score_threshold=0.3/fusion=rrf）
    resp = client.post(f"/api/datasets/{ds['id']}/retrieve", json={"query": "alpha"})
    assert resp.status_code == 200
    cfg = resp.json()["config_used"]
    assert cfg == {
        "search_method": "hybrid",
        "top_k": 5,
        "score_threshold": 0.3,
        "fusion": "rrf",
    }
    assert resp.json()["total"] > 0
    # 显式覆盖
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "top_k": 1, "score_threshold": None, "search_method": "keyword"},
    )
    cfg = resp.json()["config_used"]
    assert cfg["top_k"] == 1 and cfg["search_method"] == "keyword"
    assert resp.json()["total"] == 1


def test_retrieve_fusion_minmax_echo(client):
    ds, a, b = _seed_two_docs(client)
    # 库级显式 fusion=minmax → config_used 回显 minmax
    resp = client.patch(f"/api/datasets/{ds['id']}", json={"retrieve_config": {"fusion": "minmax"}})
    assert resp.status_code == 200
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha 量子计算基础教程", "search_method": "hybrid"},
    )
    assert resp.status_code == 200
    cfg = resp.json()["config_used"]
    assert cfg["fusion"] == "minmax"
    assert resp.json()["total"] > 0


def test_retrieve_fusion_invalid_echoes_rrf(client):
    """P2: 配置 fusion=fancy（非法）→ retriever 实际回落 rrf，config_used 回显 rrf（与生效一致）。"""
    ds, a, b = _seed_two_docs(client)
    resp = client.patch(f"/api/datasets/{ds['id']}", json={"retrieve_config": {"fusion": "fancy"}})
    assert resp.status_code == 200
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha 量子计算基础教程", "search_method": "hybrid"},
    )
    assert resp.status_code == 200
    assert resp.json()["config_used"]["fusion"] == "rrf"
    assert resp.json()["total"] > 0


def test_retrieve_score_threshold(client):
    ds, a, b = _seed_two_docs(client)
    # score_threshold=0 → 不设过滤，全量返回
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "score_threshold": 0, "search_method": "keyword"},
    )
    assert resp.json()["total"] > 0
    # 高阈值 → 全部过滤
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "score_threshold": 999, "search_method": "keyword"},
    )
    body = resp.json()
    assert body["total"] == 0
    assert body["hits"] == []
    assert body["config_used"]["score_threshold"] == 999


def test_retrieve_invalid_search_method(client):
    ds, a, b = _seed_two_docs(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "fancy"},
    )
    assert resp.status_code == 400
    assert "keyword / vector / hybrid" in resp.json()["detail"]


def test_retrieve_economy_vector_rejected(client):
    provider = make_provider(client)
    ds = make_dataset(client, provider_id=provider["id"], indexing_technique="economy")
    upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    # keyword 可用
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "keyword"},
    )
    assert resp.status_code == 200 and resp.json()["total"] > 0
    # vector/hybrid → 400
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "vector"},
    )
    assert resp.status_code == 400
    assert "economy" in resp.json()["detail"]
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "hybrid"},
    )
    assert resp.status_code == 400


def test_retrieve_economy_default_downgrade_to_keyword(client):
    """economy 库（默认 retrieve_config hybrid）不传 search_method →
    config_used 回显 keyword 且 hits source == keyword（与 retriever 降级一致）。"""
    provider = make_provider(client)
    ds = make_dataset(client, provider_id=provider["id"], indexing_technique="economy")
    assert ds["retrieve_config"]["search_method"] == "hybrid"
    upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    resp = client.post(f"/api/datasets/{ds['id']}/retrieve", json={"query": "alpha"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["config_used"]["search_method"] == "keyword"
    assert body["total"] > 0
    assert all(h["source"] == "keyword" for h in body["hits"])
    # 显式传 hybrid 仍按现状 400
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "hybrid"},
    )
    assert resp.status_code == 400
    assert "economy" in resp.json()["detail"]


def test_retrieve_high_quality_default_echoes_hybrid(client):
    """high_quality 库不传 search_method → config_used 回显配置值 hybrid。"""
    ds, a, _ = _seed_two_docs(client)
    resp = client.post(f"/api/datasets/{ds['id']}/retrieve", json={"query": "alpha"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["config_used"]["search_method"] == "hybrid"
    assert body["total"] > 0
    assert all(h["source"] == "hybrid" for h in body["hits"])


def test_retrieve_dim_mismatch(client):
    ds, a, b = _seed_two_docs(client)
    with Session(engine) as session:
        d = session.get(Dataset, ds["id"])
        d.embedding_dim = 999
        session.add(d)
        session.commit()
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "vector"},
    )
    assert resp.status_code == 400
    assert "维度不一致" in resp.json()["detail"]


def test_retrieve_dataset_not_found(client):
    resp = client.post("/api/datasets/999/retrieve", json={"query": "alpha"})
    assert resp.status_code == 404


def test_retrieve_hit_count_increment(client):
    ds, a, b = _seed_two_docs(client)
    for _ in range(2):
        resp = client.post(
            f"/api/datasets/{ds['id']}/retrieve",
            json={"query": "alpha", "search_method": "keyword", "top_k": 1},
        )
        assert resp.status_code == 200
    with Session(engine) as session:
        seg = session.exec(
            select(DocumentSegment)
            .where(DocumentSegment.dataset_id == ds["id"], DocumentSegment.document_id == a["id"])
        ).all()[0]
        assert seg.hit_count == 2
        total_hits = sum(
            s.hit_count
            for s in session.exec(
                select(DocumentSegment).where(DocumentSegment.dataset_id == ds["id"])
            ).all()
        )
        assert total_hits == 2


# ---------------------------------------------------------------------------
# P1-1 chunk 级管理（启停 / 删除）
# ---------------------------------------------------------------------------
def _first_segment(dataset_id: int, document_id: int) -> DocumentSegment:
    with Session(engine) as session:
        return session.exec(
            select(DocumentSegment).where(
                DocumentSegment.dataset_id == dataset_id,
                DocumentSegment.document_id == document_id,
            )
        ).first()


def test_patch_segment_enable_disable(client):
    ds = _mk_hq_dataset(client)
    a = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    seg = _first_segment(ds["id"], a["id"])
    # 停用 → keyword / vector 检索均不返回
    resp = client.patch(f"/api/datasets/{ds['id']}/segments/{seg.id}", json={"enabled": False})
    assert resp.status_code == 200
    assert resp.json() == {"id": seg.id, "dataset_id": ds["id"],
                           "document_id": a["id"], "enabled": False}
    for method in ("keyword", "vector"):
        resp = client.post(
            f"/api/datasets/{ds['id']}/retrieve",
            json={"query": "alpha 量子计算", "search_method": method},
        )
        assert resp.status_code == 200
        assert all(h["segment_id"] != seg.id for h in resp.json()["hits"])
    # 重新启用 → 恢复检索
    resp = client.patch(f"/api/datasets/{ds['id']}/segments/{seg.id}", json={"enabled": True})
    assert resp.status_code == 200
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "alpha", "search_method": "keyword"},
    )
    assert any(h["segment_id"] == seg.id for h in resp.json()["hits"])


def test_patch_segment_404_and_validation(client):
    ds = _mk_hq_dataset(client)
    ds2 = _mk_hq_dataset(client)
    a = upload_text_doc(client, ds["id"], DOC_A, name="a.txt")
    seg = _first_segment(ds["id"], a["id"])
    # 跨库 404
    resp = client.patch(f"/api/datasets/{ds2['id']}/segments/{seg.id}", json={"enabled": False})
    assert resp.status_code == 404
    # 不存在 404
    assert client.patch(f"/api/datasets/{ds['id']}/segments/999999",
                        json={"enabled": False}).status_code == 404
    # enabled 必填
    resp = client.patch(f"/api/datasets/{ds['id']}/segments/{seg.id}", json={})
    assert resp.status_code == 400
    assert "enabled" in resp.json()["detail"]


def test_delete_segment_recomputes_stats(client):
    ds = _mk_hq_dataset(client)
    long_content = "。".join(f"第{i}段内容介绍量子检索技术要点。" for i in range(60))
    a = upload_text_doc(client, ds["id"], long_content, name="a.txt")
    segs = _db_segments(ds["id"], a["id"])
    assert len(segs) == a["chunk_count"] > 1
    target = segs[1]
    with Session(engine) as session:
        assert session.exec(
            select(KeywordIndex).where(KeywordIndex.segment_id == target.id)
        ).all()
    resp = client.delete(f"/api/datasets/{ds['id']}/segments/{target.id}")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    with Session(engine) as session:
        assert session.get(DocumentSegment, target.id) is None
        assert not session.exec(
            select(KeywordIndex).where(KeywordIndex.segment_id == target.id)
        ).all()
        doc = session.get(DatasetDocument, a["id"])
        assert doc.chunk_count == len(segs) - 1
    item = client.get(f"/api/datasets/{ds['id']}").json()
    assert item["segment_count"] == len(segs) - 1
    # 删除后剩余段仍可检索
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "量子检索技术", "search_method": "keyword"},
    )
    assert resp.json()["total"] > 0


def test_delete_segment_404(client):
    ds = _mk_hq_dataset(client)
    assert client.delete(f"/api/datasets/{ds['id']}/segments/999999").status_code == 404
    ds2 = _mk_hq_dataset(client)
    a = upload_text_doc(client, ds2["id"], DOC_A, name="a.txt")
    seg = _first_segment(ds2["id"], a["id"])
    assert client.delete(f"/api/datasets/{ds['id']}/segments/{seg.id}").status_code == 404


# ---------------------------------------------------------------------------
# P0-5 多格式解析（docx / pdf 真实字节）
# ---------------------------------------------------------------------------
def _make_docx_bytes() -> bytes:
    """python-docx 内存构造真实 docx 字节。"""
    from io import BytesIO

    from docx import Document

    bio = BytesIO()
    doc = Document()
    doc.add_paragraph("python-docx 生成的第一段正文")
    doc.add_paragraph("包含 docx关键词 的第二段")
    doc.save(bio)
    return bio.getvalue()


def _make_pdf_bytes(text: str) -> bytes:
    """手写最小合法 PDF（含文本对象），pypdf 可提取 text。"""
    content = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF").encode()
    return bytes(out)


def test_upload_docx_parsed_and_indexed(client):
    ds = _mk_hq_dataset(client)
    raw = _make_docx_bytes()
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("a.docx", raw,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert resp.status_code == 200, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    assert doc["size_bytes"] == len(raw)
    assert (FILES_ROOT / str(ds["id"]) / f"{doc['id']}_a.docx").is_file()
    detail = client.get(f"/api/datasets/{ds['id']}/documents/{doc['id']}").json()
    assert "python-docx 生成的第一段正文" in detail["content"]
    assert "docx关键词" in detail["content"]
    # 解析文本可检索
    resp = client.post(
        f"/api/datasets/{ds['id']}/retrieve",
        json={"query": "docx关键词", "search_method": "keyword"},
    )
    assert resp.json()["total"] > 0


def test_upload_pdf_parsed_and_indexed(client):
    ds = _mk_hq_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("a.pdf", _make_pdf_bytes("hello pdf extract"), "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    detail = client.get(f"/api/datasets/{ds['id']}/documents/{doc['id']}").json()
    assert "hello pdf extract" in detail["content"]


def test_upload_empty_pdf_400(client):
    ds = _mk_hq_dataset(client)
    # 空白页 PDF（无可提取文本）→ 400 扫描件提示
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("blank.pdf", _make_pdf_bytes(""), "application/pdf")},
    )
    assert resp.status_code == 400
    assert "扫描件或无文本层" in resp.json()["detail"]


def test_upload_corrupt_docx_400(client):
    ds = _mk_hq_dataset(client)
    resp = client.post(
        f"/api/datasets/{ds['id']}/documents/upload",
        files={"file": ("bad.docx", b"not a real docx", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "文件解析失败" in resp.json()["detail"]
