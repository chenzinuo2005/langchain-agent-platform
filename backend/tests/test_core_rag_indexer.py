# -*- coding: utf-8 -*-
"""app.core.rag.indexer 全分支单元测试（索引流水线 + 统计聚合，自建临时 sqlite）。"""
import hashlib
import logging
import uuid

import pytest
from sqlmodel import Session, SQLModel, create_engine, delete, select

from app.core.rag import indexer
from app.core.rag.indexer import (
    _embed_chunks,
    _index_config,
    clean_text,
    estimate_tokens,
    index_document,
    preview_chunks,
    refresh_dataset_stats,
)
from app.core.rag.store import load_vectors
from app.models import (
    Dataset,
    DatasetDocument,
    DocumentSegment,
    KeywordIndex,
    Provider,
)

CONTENT = "人工智能正在改变世界，深度学习是热门方向。"


def _hashvec(text: str, dim: int = 8) -> list[float]:
    """确定性 8 维哈希向量（bigram），与 conftest 的假 embedding 同款思路。"""
    import math
    import re

    t = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (text or "").lower())
    vec = [0.0] * dim
    for i in range(len(t) - 1):
        bigram = t[i : i + 2]
        h = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


class _FakeEmbedder:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.model = "fake"
        self.calls: list[list[str]] = []
        self.fail = False
        self.fail_msg = "boom-embed"
        self.empty = False
        self.bad_vec = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError(self.fail_msg)
        if self.empty:
            return []
        vecs = [_hashvec(t, self.dim) for t in texts]
        if self.bad_vec and len(vecs) > 1:
            vecs[1] = vecs[1][:-1]
        return vecs


@pytest.fixture()
def session(tmp_path):
    url = "sqlite:///" + str(tmp_path / "idx.db").replace("\\", "/")
    engine = create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


@pytest.fixture()
def fake_embedder(monkeypatch):
    fake = _FakeEmbedder()
    monkeypatch.setattr("app.core.rag.indexer.build_cache_embedding", lambda *a, **k: fake)
    return fake


def _seed(session, technique="high_quality", provider=True, content=CONTENT):
    p = None
    if provider:
        p = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(p)
        session.commit()
        session.refresh(p)
    ds = Dataset(name="ds", indexing_technique=technique,
                 provider_id=p.id if p else 999999)
    session.add(ds)
    session.commit()
    session.refresh(ds)
    doc = DatasetDocument(dataset_id=ds.id, name="d.txt", content=content)
    session.add(doc)
    session.commit()
    session.refresh(doc)
    return ds, doc


def _segments(session, doc_id):
    return session.exec(
        select(DocumentSegment).where(DocumentSegment.document_id == doc_id)
        .order_by(DocumentSegment.position)
    ).all()


class TestCleanText:
    def test_strips_leading_symbols_per_line(self):
        assert clean_text("  #标题\n*正文\n>第三行") == "标题\n正文\n第三行"

    def test_strips_trailing_whitespace(self):
        assert clean_text("  你好  \n") == "你好"

    def test_empty_and_none(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""


class TestEstimateTokens:
    def test_round(self):
        assert estimate_tokens("abc") == 4      # 3 * 1.3 = 3.9 → 4
        assert estimate_tokens("abcdef") == 8   # 7.8 → 8
        assert estimate_tokens("") == 0


class TestIndexConfig:
    def test_default(self, session):
        ds = Dataset(name="d", provider_id=1)
        session.add(ds)
        session.commit()
        assert _index_config(ds) == {"chunk_size": 600, "chunk_overlap": 60, "separators": None}

    def test_none_index_config(self, session):
        ds = Dataset(name="d", provider_id=1, index_config=None)
        session.add(ds)
        session.commit()
        assert _index_config(ds)["chunk_size"] == 600

    def test_custom(self, session):
        ds = Dataset(name="d", provider_id=1,
                     index_config='{"chunk_size": 100, "chunk_overlap": 20, "separators": ["，"]}')
        session.add(ds)
        session.commit()
        cfg = _index_config(ds)
        assert cfg["chunk_size"] == 100
        assert cfg["chunk_overlap"] == 20
        assert cfg["separators"] == ["，"]


class TestPreviewChunks:
    def test_default(self):
        out = preview_chunks(CONTENT, {})
        assert len(out) == 1
        assert out[0]["index"] == 1
        assert out[0]["content"] == CONTENT
        assert out[0]["tokens"] == estimate_tokens(CONTENT)

    def test_index_config_override(self):
        content = "苹果" * 25 + "，" + "香蕉" * 25
        out = preview_chunks(content, {"chunk_size": 50, "chunk_overlap": 10, "separators": ["，"]})
        assert [o["index"] for o in out] == [1, 2, 3]
        assert out[0]["content"] == "苹果" * 25
        assert out[0]["tokens"] == 65
        assert len(out[1]["content"]) == 50
        assert out[1]["content"].startswith("，")
        assert len(out[2]["content"]) == 11
        assert out[2]["tokens"] == estimate_tokens(out[2]["content"])

    def test_index_config_none(self):
        assert preview_chunks(CONTENT, None) == [{"index": 1, "content": CONTENT,
                                                  "tokens": estimate_tokens(CONTENT)}]

    def test_empty_content(self):
        assert preview_chunks("", {}) == []

    def test_symbol_only_content_skipped(self):
        assert preview_chunks("#\n*\n", {}) == []


class TestIndexDocumentEconomy:
    def test_segments_keywords_no_embedding(self, session, fake_embedder):
        ds, doc = _seed(session, technique="economy")
        index_document(session, ds, doc)
        segs = _segments(session, doc.id)
        assert len(segs) == 1
        seg = segs[0]
        assert seg.embedding is None
        assert seg.content == CONTENT
        assert seg.doc_hash == hashlib.sha256(CONTENT.encode("utf-8")).hexdigest()
        assert seg.token_count == estimate_tokens(CONTENT)
        assert seg.position == 0
        assert seg.dataset_id == ds.id
        assert seg.document_id == doc.id
        assert seg.index_node_id
        # 关键词倒排写入
        kws = session.exec(select(KeywordIndex).where(KeywordIndex.document_id == doc.id)).all()
        assert len(kws) == 10
        assert "智能" in {k.keyword for k in kws}
        assert fake_embedder.calls == []  # economy 不调 embedding
        # 文档状态与库统计
        session.refresh(doc)
        assert doc.status == "ready"
        assert doc.error == ""
        assert doc.chunk_count == 1
        session.refresh(ds)
        assert ds.status == "ready"
        assert ds.segment_count == 1
        assert ds.doc_count == 1
        assert ds.embedding_dim == 0


class TestIndexDocumentHighQuality:
    def test_embedding_written_and_dim_backfilled(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        index_document(session, ds, doc)
        seg = _segments(session, doc.id)[0]
        assert seg.embedding is not None
        assert len(seg.embedding) == 8 * 4
        mat = load_vectors([seg.embedding])
        assert mat.shape == (1, 8)
        assert float(mat[0] @ mat[0]) == pytest.approx(1.0)
        session.refresh(ds)
        assert ds.embedding_dim == 8
        assert fake_embedder.calls == [[CONTENT]]

    def test_multi_batch_embedding(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        segments = [
            DocumentSegment(dataset_id=ds.id, document_id=doc.id,
                            index_node_id=str(uuid.uuid4()), content=f"内容{i}",
                            position=i, token_count=10)
            for i in range(33)
        ]
        session.add_all(segments)
        session.commit()
        blobs = _embed_chunks(session, ds, segments)
        assert len(blobs) == 33
        assert [len(c) for c in fake_embedder.calls] == [32, 1]
        assert ds.embedding_dim == 8

    def test_existing_dim_matches(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        ds.embedding_dim = 8
        session.add(ds)
        session.commit()
        segments = [
            DocumentSegment(dataset_id=ds.id, document_id=doc.id,
                            index_node_id=str(uuid.uuid4()), content="内容",
                            position=0, token_count=10)
        ]
        session.add_all(segments)
        session.commit()
        blobs = _embed_chunks(session, ds, segments)
        assert len(blobs) == 1

    def test_atomic_replace(self, session, fake_embedder):
        ds, doc = _seed(session, technique="economy",
                        content="苹果" * 25 + "，" + "香蕉" * 24)
        ds.index_config = '{"chunk_size": 50, "chunk_overlap": 0, "separators": ["，"]}'
        session.add(ds)
        session.commit()
        index_document(session, ds, doc)
        segs1 = _segments(session, doc.id)
        assert [s.content for s in segs1] == ["苹果" * 25, "，" + "香蕉" * 24]
        assert {s.position for s in segs1} == {0, 1}
        # 二次索引同文档 → 旧 segment 清空、新 segment 生效
        doc.content = "西瓜" * 24 + "，" + "草莓" * 24
        session.add(doc)
        session.commit()
        index_document(session, ds, doc)
        segs2 = _segments(session, doc.id)
        assert [s.content for s in segs2] == ["西瓜" * 24, "，" + "草莓" * 24]
        assert all(s.document_id == doc.id for s in segs2)
        kws = session.exec(select(KeywordIndex).where(KeywordIndex.document_id == doc.id)).all()
        kw_set = {k.keyword for k in kws}
        assert "苹果" not in kw_set
        assert "西瓜" in kw_set
        session.refresh(doc)
        assert doc.chunk_count == 2
        session.refresh(ds)
        assert ds.segment_count == 2


class TestIndexDocumentFailures:
    def _last_error(self, session, doc):
        session.refresh(doc)
        return doc.error

    def test_embedding_failure_rollback_keeps_old(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        index_document(session, ds, doc)  # 首次成功
        segs_before = _segments(session, doc.id)
        kws_before = session.exec(
            select(KeywordIndex).where(KeywordIndex.document_id == doc.id)
        ).all()
        fake_embedder.fail = True
        doc.content = "深度学习是未来趋势。"
        session.add(doc)
        session.commit()
        index_document(session, ds, doc)
        # 旧数据保留（DELETE/INSERT 被回滚）
        segs_after = _segments(session, doc.id)
        assert [s.content for s in segs_after] == [s.content for s in segs_before]
        assert len(session.exec(
            select(KeywordIndex).where(KeywordIndex.document_id == doc.id)
        ).all()) == len(kws_before)
        # 文档失败状态 + 错误信息 + 库级聚合
        assert doc.status == "failed"
        assert "embedding 调用失败：boom-embed" in self._last_error(session, doc)
        session.refresh(ds)
        assert ds.status == "failed"
        assert ds.segment_count == len(segs_before)

    def test_provider_missing(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality", provider=False)
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "provider 不存在" in self._last_error(session, doc)

    def test_embedding_empty_result(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        fake_embedder.empty = True
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "embedding 返回空结果" in self._last_error(session, doc)

    def test_embedding_dim_mismatch_dataset(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        ds.embedding_dim = 7  # 模型返回 8 维
        session.add(ds)
        session.commit()
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "embedding 维度不一致" in self._last_error(session, doc)

    def test_vectorize_valueerror_wrapped(self, session, fake_embedder):
        # 多 chunk 文档触发 vectorize 维度校验失败（第二个向量少一维）
        ds, doc = _seed(session, technique="high_quality",
                        content="苹果" * 25 + "，" + "香蕉" * 25)
        ds.index_config = '{"chunk_size": 50, "chunk_overlap": 0, "separators": ["，"]}'
        session.add(ds)
        session.commit()
        fake_embedder.bad_vec = True
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "embedding 维度校验失败" in self._last_error(session, doc)

    def test_whitespace_document(self, session, fake_embedder):
        ds, doc = _seed(session, technique="economy", content="   \n  ")
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "文档内容为空" in self._last_error(session, doc)

    def test_symbol_only_document(self, session, fake_embedder):
        ds, doc = _seed(session, technique="economy", content="#\n*")
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert "文档内容为空" in self._last_error(session, doc)

    def test_error_truncated_to_500(self, session, fake_embedder):
        ds, doc = _seed(session, technique="high_quality")
        fake_embedder.fail = True
        fake_embedder.fail_msg = "x" * 800
        index_document(session, ds, doc)
        assert doc.status == "failed"
        assert len(self._last_error(session, doc)) == 500

    def test_mark_failed_inner_exception_logged(self, session, fake_embedder, monkeypatch, caplog):
        ds, doc = _seed(session, technique="high_quality")
        fake_embedder.fail = True
        orig_get = session.get

        def raising_get(entity, ident):
            if entity is DatasetDocument:
                raise RuntimeError("get boom")
            return orig_get(entity, ident)

        monkeypatch.setattr(session, "get", raising_get)
        with caplog.at_level(logging.ERROR, logger="app.rag.indexer"):
            index_document(session, ds, doc)
        assert any("标记文档失败状态出错" in r.message for r in caplog.records)
        # 标记失败本身失败 → doc 保持 pending，库状态聚合为 indexing
        session.refresh(doc)
        assert doc.status == "pending"
        session.refresh(ds)
        assert ds.status == "indexing"


class TestRefreshDatasetStats:
    def _dataset(self, session):
        ds = Dataset(name="ds", provider_id=1)
        session.add(ds)
        session.commit()
        session.refresh(ds)
        return ds

    def test_missing_dataset_noop(self, session):
        refresh_dataset_stats(session, 99999)  # 不应抛异常

    def test_no_docs(self, session):
        ds = self._dataset(session)
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "none"
        assert ds.doc_count == 0
        assert ds.segment_count == 0

    def test_ready_with_segments(self, session):
        ds = self._dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x", status="ready")
        seg = DocumentSegment(dataset_id=ds.id, document_id=1,
                              index_node_id=str(uuid.uuid4()), content="x", position=0)
        session.add_all([doc, seg])
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "ready"
        assert ds.doc_count == 1
        assert ds.segment_count == 1

    def test_pending_counts_as_indexing(self, session):
        ds = self._dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x", status="pending")
        session.add(doc)
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "indexing"

    def test_indexing_status(self, session):
        ds = self._dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x", status="indexing")
        session.add(doc)
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "indexing"

    def test_failed_priority_over_ready(self, session):
        ds = self._dataset(session)
        ok = DatasetDocument(dataset_id=ds.id, name="a", content="x", status="ready")
        bad = DatasetDocument(dataset_id=ds.id, name="b", content="x", status="failed")
        seg = DocumentSegment(dataset_id=ds.id, document_id=1,
                              index_node_id=str(uuid.uuid4()), content="x", position=0)
        session.add_all([ok, bad, seg])
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "failed"

    def test_ready_no_segments_none(self, session):
        ds = self._dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x", status="ready")
        session.add(doc)
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.status == "none"

    def test_multiple_docs_count(self, session):
        ds = self._dataset(session)
        session.add_all([
            DatasetDocument(dataset_id=ds.id, name="a", content="x", status="ready"),
            DatasetDocument(dataset_id=ds.id, name="b", content="x", status="ready"),
        ])
        session.commit()
        refresh_dataset_stats(session, ds.id)
        session.refresh(ds)
        assert ds.doc_count == 2


class TestParentChunk:
    _SENT = "段落一包含第一句与第二句的内容填充，这里继续补充句子内容让段落足够长以便切分出多个子块，末尾再来一句填充让段落超过五十字符。"
    PARENT_CONTENT = "苹果" + _SENT + "\n\n" + "香蕉" + _SENT + "\n\n" + "樱桃" + _SENT
    CHILD_CFG = '{"chunk_size": 50, "chunk_overlap": 0, "separators": ["，"], ' \
                '"parent_chunk": {"enabled": true, "chunk_size": 70, "separators": ["\\n\\n", "\\n"]}}'

    def _seed(self, session, technique="economy", content=PARENT_CONTENT, index_config=CHILD_CFG):
        ds, doc = _seed(session, technique=technique, content=content)
        ds.index_config = index_config
        session.add(ds)
        session.commit()
        return ds, doc

    def test_disabled_by_default_all_level1(self, session, fake_embedder):
        # 默认关闭：单层切分，所有段 level=1、parent_id=None（与现有一致）
        ds, doc = _seed(session, technique="economy")
        index_document(session, ds, doc)
        segs = _segments(session, doc.id)
        assert len(segs) == 1
        assert segs[0].level == 1
        assert segs[0].parent_id is None

    def test_two_level_split_relations(self, session, fake_embedder):
        ds, doc = self._seed(session, technique="economy")
        index_document(session, ds, doc)
        segs = _segments(session, doc.id)
        parents = [s for s in segs if s.level == 0]
        children = [s for s in segs if s.level == 1]
        assert len(parents) == 3
        assert len(children) == 6
        parent_ids = {p.id for p in parents}
        assert all(c.parent_id in parent_ids for c in children)
        # 父块：position 按父块序号、embedding NULL、无关键词倒排
        assert [p.position for p in parents] == list(range(len(parents)))
        assert all(p.embedding is None for p in parents)
        kw_seg_ids = {
            r.segment_id
            for r in session.exec(
                select(KeywordIndex).where(KeywordIndex.document_id == doc.id)
            ).all()
        }
        assert parent_ids.isdisjoint(kw_seg_ids)
        # 子块：position 全局序号连续
        assert [c.position for c in children] == list(range(len(children)))
        # doc.chunk_count = 子块数；dataset.segment_count = 全量行（含父块）
        session.refresh(doc)
        assert doc.chunk_count == len(children)
        session.refresh(ds)
        assert ds.segment_count == len(segs) == len(parents) + len(children)

    def test_parent_without_children_skipped(self, session, fake_embedder):
        # 父块内子块清洗后全为空 → 该父块整体跳过（不产生孤立父行）
        ds, doc = self._seed(
            session,
            content="#\n*\n\n正文段落内容。",
            index_config='{"chunk_size": 50, "chunk_overlap": 0, "separators": ["，"], '
                         '"parent_chunk": {"enabled": true, "chunk_size": 70, '
                         '"separators": ["\\n\\n", "\\n"]}}',
        )
        index_document(session, ds, doc)
        segs = _segments(session, doc.id)
        parents = [s for s in segs if s.level == 0]
        assert len(parents) == 1
        assert parents[0].content == "正文段落内容。"
        assert len([s for s in segs if s.level == 1]) == 1

    def test_parent_chunk_high_quality_embeds_children_only(self, session, fake_embedder):
        ds, doc = self._seed(session, technique="high_quality")
        index_document(session, ds, doc)
        segs = _segments(session, doc.id)
        parents = [s for s in segs if s.level == 0]
        children = [s for s in segs if s.level == 1]
        assert len(children) == 6
        assert all(p.embedding is None for p in parents)
        assert all(c.embedding is not None for c in children)
        assert len(fake_embedder.calls) == 1
        assert len(fake_embedder.calls[0]) == len(children)
        session.refresh(ds)
        assert ds.embedding_dim == 8
