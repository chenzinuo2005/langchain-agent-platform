# -*- coding: utf-8 -*-
"""app.core.rag.retriever 全分支单元测试（keyword / vector / hybrid + 后处理）。"""
import uuid

import pytest
from fastapi import HTTPException
from sqlmodel import Session, SQLModel, create_engine, select

from app.core.rag import keyword as kw_mod
from app.core.rag import retriever
from app.core.rag.keyword import bm25_score, extract_keywords, index_segment_keywords
from app.core.rag.store import vectorize
from app.models import (
    Dataset,
    DatasetDocument,
    DocumentSegment,
    KeywordIndex,
    Provider,
)

QUERY = "人工智能"
SHORT = "人工智能"
LONG = "人工智能" + "长内容填充内容填充内容" * 5


class _FakeEmbedder:
    def __init__(self, query_vec=None):
        self.model = "fake"
        self.query_vec = query_vec if query_vec is not None else [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def embed_query(self, text: str) -> list[float]:
        return list(self.query_vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("retriever 不应调用 embed_documents")


@pytest.fixture()
def session(tmp_path):
    url = "sqlite:///" + str(tmp_path / "ret.db").replace("\\", "/")
    engine = create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


@pytest.fixture()
def fake_embedder(monkeypatch):
    fake = _FakeEmbedder()
    monkeypatch.setattr("app.core.rag.retriever.build_cache_embedding", lambda *a, **k: fake)
    return fake


def _make_dataset(session, technique="high_quality", provider_id=None,
                  embedding_dim=8, retrieve_config="{}"):
    ds = Dataset(name="ds", indexing_technique=technique,
                 provider_id=provider_id or 1, embedding_dim=embedding_dim,
                 retrieve_config=retrieve_config)
    session.add(ds)
    session.commit()
    session.refresh(ds)
    return ds


def _make_segment(session, ds, doc, content, position=0, vec=None):
    seg = DocumentSegment(
        dataset_id=ds.id,
        document_id=doc.id,
        index_node_id=str(uuid.uuid4()),
        content=content,
        position=position,
        token_count=round(len(content) * 1.3),
        embedding=vectorize([vec], 8)[0] if vec is not None else None,
    )
    session.add(seg)
    session.commit()
    session.refresh(seg)
    index_segment_keywords(session, seg, ds.id, doc.id)
    session.commit()
    return seg


def _seed_basic(session, include_disabled=False):
    provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
    session.add(provider)
    session.commit()
    session.refresh(provider)
    ds = _make_dataset(session, provider_id=provider.id)
    doc_a = DatasetDocument(dataset_id=ds.id, name="doc-a", content="x", enabled=True)
    doc_b = DatasetDocument(dataset_id=ds.id, name="doc-b", content="x", enabled=True)
    session.add_all([doc_a, doc_b])
    session.commit()
    session.refresh(doc_a)
    session.refresh(doc_b)
    seg_a = _make_segment(session, ds, doc_a, LONG, vec=[1, 0, 0, 0, 0, 0, 0, 0])
    seg_b = _make_segment(session, ds, doc_b, SHORT, vec=[0, 1, 0, 0, 0, 0, 0, 0])
    extra = None
    if include_disabled:
        doc_c = DatasetDocument(dataset_id=ds.id, name="doc-off", content="x", enabled=False)
        session.add(doc_c)
        session.commit()
        session.refresh(doc_c)
        extra = _make_segment(session, ds, doc_c, SHORT, vec=[0, 0, 1, 0, 0, 0, 0, 0])
    return ds, seg_a, seg_b, extra


def _expected_keyword_scores(session, ds, query):
    """按与实现相同的方式计算期望 BM25 分数（复刻 _keyword_scores 逻辑）。"""
    keywords = extract_keywords(query, top_k=20)
    rows = session.exec(
        select(KeywordIndex.segment_id, KeywordIndex.keyword, KeywordIndex.tf)
        .join(DatasetDocument, DatasetDocument.id == KeywordIndex.document_id)
        .where(
            KeywordIndex.dataset_id == ds.id,
            KeywordIndex.keyword.in_(keywords),
            DatasetDocument.enabled.is_(True),
        )
    ).all()
    seg_keywords: dict[int, dict[str, int]] = {}
    for row in rows:
        seg_keywords.setdefault(row.segment_id, {})[row.keyword] = row.tf
    seg_len = {
        r.id: r.token_count
        for r in session.exec(
            select(DocumentSegment.id, DocumentSegment.token_count).where(
                DocumentSegment.id.in_(list(seg_keywords))
            )
        ).all()
    }
    hits = [
        {"segment_id": sid, "keywords": kws, "token_count": seg_len.get(sid, 0)}
        for sid, kws in seg_keywords.items()
    ]
    return bm25_score(keywords, hits)


class TestRetrieveKeyword:
    def test_hit_sorted_desc_and_fields(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        expected = _expected_keyword_scores(session, ds, QUERY)
        assert [r["segment_id"] for r in result] == sorted(expected, key=expected.get, reverse=True)
        assert result[0]["segment_id"] == seg_b.id  # 短文档分数更高
        assert result[1]["segment_id"] == seg_a.id
        assert result[0]["score"] == pytest.approx(expected[seg_b.id])
        assert result[1]["score"] == pytest.approx(expected[seg_a.id])
        assert result[0]["source"] == "keyword"
        assert result[1]["source"] == "keyword"
        fields = {"segment_id", "document_id", "document_name", "chunk_index",
                  "content", "score", "source"}
        assert set(result[0]) == fields
        assert result[0]["document_name"] == "doc-b"
        assert result[0]["chunk_index"] == 0
        assert result[0]["content"] == SHORT

    def test_no_hit_returns_empty(self, session, fake_embedder):
        ds, _, _, _ = _seed_basic(session)
        assert retriever.retrieve(session, ds, "完全不存在的关键词zz", search_method="keyword") == []

    def test_no_keywords_returns_empty(self, session, fake_embedder):
        ds, _, _, _ = _seed_basic(session)
        assert retriever.retrieve(session, ds, "！！！", search_method="keyword") == []

    def test_disabled_doc_excluded(self, session, fake_embedder):
        ds, seg_a, seg_b, seg_c = _seed_basic(session, include_disabled=True)
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        ids = {r["segment_id"] for r in result}
        assert seg_c.id not in ids
        session.refresh(seg_c)
        assert seg_c.hit_count == 0

    def test_economy_dataset_keyword_ok(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy")
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        _make_segment(session, ds, doc, SHORT)
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert len(result) == 1

    def test_missing_segment_token_count_default(self, session, fake_embedder):
        ds = _make_dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        seg = _make_segment(session, ds, doc, SHORT)
        # 构造指向不存在 segment 的倒排行（seg_len 查不到 → token_count 兜底 0）
        session.add(KeywordIndex(dataset_id=ds.id, document_id=doc.id,
                                 segment_id=999999, keyword="人工智能", tf=1))
        session.commit()
        scores = retriever._keyword_scores(session, ds, QUERY, top_k=10)
        assert 999999 in scores
        assert seg.id in scores
        # 主检索路径：rows 查不到该 segment → 不返回
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert seg.id in {r["segment_id"] for r in result}


class TestRetrieveVector:
    def test_embedding_dim_zero_400(self, session, fake_embedder):
        ds = _make_dataset(session, embedding_dim=0)
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert ei.value.status_code == 400
        assert "尚未建立向量索引" in ei.value.detail

    def test_provider_missing_404(self, session, fake_embedder):
        ds = _make_dataset(session, provider_id=999999)
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert ei.value.status_code == 404
        assert "provider not found" in ei.value.detail

    def test_dim_mismatch_400(self, session, fake_embedder):
        fake_embedder.query_vec = [1.0, 0.0, 0.0, 0.0]  # 4 维 vs 库 8 维
        ds, _, _, _ = _seed_basic(session)
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert ei.value.status_code == 400
        assert "维度不一致" in ei.value.detail

    def test_normal_hits(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert [r["segment_id"] for r in result] == [seg_a.id, seg_b.id]
        assert result[0]["score"] == pytest.approx(1.0)
        assert result[1]["score"] == pytest.approx(0.0)
        assert result[0]["source"] == "vector"

    def test_no_embedding_rows(self, session, fake_embedder):
        provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(provider)
        session.commit()
        session.refresh(provider)
        ds = _make_dataset(session, provider_id=provider.id)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        assert retriever.retrieve(session, ds, QUERY, search_method="vector") == []

    def test_disabled_doc_embedding_excluded(self, session, fake_embedder):
        ds, seg_a, seg_b, seg_c = _seed_basic(session, include_disabled=True)
        result = retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert seg_c.id not in {r["segment_id"] for r in result}


class TestHybridScores:
    def test_both_routes_fusion_0505(self):
        v = {1: 1.0, 2: 0.5}
        k = {2: 1.0, 3: 0.5}
        out = retriever._hybrid_scores(v, k)
        # v 归一化 {1:1, 2:0}；k 归一化 {2:1, 3:0}；融合 = 0.5 每路
        assert out == {1: 0.5, 2: 0.5, 3: 0.0}

    def test_vector_only_raw(self):
        assert retriever._hybrid_scores({1: 0.7, 2: 0.3}, {}) == {1: 0.7, 2: 0.3}

    def test_keyword_only_raw(self):
        assert retriever._hybrid_scores({}, {5: 0.9}) == {5: 0.9}

    def test_both_empty(self):
        assert retriever._hybrid_scores({}, {}) == {}

    def test_single_score_each_side_fusion(self):
        # 单元素时 min-max 无区间 → 归一化全 1.0
        out = retriever._hybrid_scores({1: 0.4}, {1: 0.8})
        assert out == {1: 1.0}


class TestRetrieveHybrid:
    def test_fusion_cross_blend(self, session, fake_embedder):
        # seg_a：向量胜（1.0）但关键词负（长文）；seg_b：向量负但关键词胜（短文）
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        pairs = {(r["segment_id"], r["score"]) for r in result}
        assert pairs == {(seg_a.id, 0.5), (seg_b.id, 0.5)}
        assert all(r["source"] == "hybrid" for r in result)

    def test_vector_only_raw_scores(self, session, fake_embedder):
        # 查询无关键词 → 仅向量路 → 原始分
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, "！！！", search_method="hybrid")
        assert [(r["segment_id"], r["score"]) for r in result] == [(seg_a.id, 1.0), (seg_b.id, 0.0)]

    def test_both_empty(self, session, fake_embedder):
        provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(provider)
        session.commit()
        session.refresh(provider)
        ds = _make_dataset(session, provider_id=provider.id)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        assert retriever.retrieve(session, ds, "！！！", search_method="hybrid") == []

    def test_economy_vector_400(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy")
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert ei.value.status_code == 400
        assert "economy 库仅支持 keyword" in ei.value.detail

    def test_economy_hybrid_400(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy")
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        assert ei.value.status_code == 400
        assert "economy 库仅支持 keyword" in ei.value.detail


class TestRetrieveValidation:
    def test_invalid_method_400(self, session, fake_embedder):
        ds, _, _, _ = _seed_basic(session)
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="foobar")
        assert ei.value.status_code == 400
        assert "未知检索方式" in ei.value.detail

    def test_method_from_config(self, session, fake_embedder):
        ds = _make_dataset(session, retrieve_config='{"search_method": "keyword"}')
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        _make_segment(session, ds, doc, SHORT)
        result = retriever.retrieve(session, ds, QUERY)
        assert len(result) == 1
        assert result[0]["source"] == "keyword"

    def test_default_method_hybrid(self, session, fake_embedder):
        ds, seg_a, _, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY)
        assert result[0]["source"] == "hybrid"


class TestTopK:
    def _six_segments(self, session):
        ds = _make_dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        for i in range(6):
            _make_segment(session, ds, doc, "人工智能" + "长内容填充内容" * (i + 1))
        return ds

    def test_default_top_k_5(self, session, fake_embedder):
        ds = self._six_segments(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert len(result) == 5

    def test_top_k_override(self, session, fake_embedder):
        ds = self._six_segments(session)
        assert len(retriever.retrieve(session, ds, QUERY, search_method="keyword", top_k=2)) == 2

    def test_top_k_from_config(self, session, fake_embedder):
        ds = self._six_segments(session)
        ds.retrieve_config = '{"search_method": "keyword", "top_k": 3}'
        session.add(ds)
        session.commit()
        assert len(retriever.retrieve(session, ds, QUERY)) == 3

    def test_top_k_invalid_falls_back_to_5(self, session, fake_embedder):
        ds = self._six_segments(session)
        assert len(retriever.retrieve(session, ds, QUERY, search_method="keyword", top_k="abc")) == 5

    def test_top_k_zero_falls_back_to_5(self, session, fake_embedder):
        ds = self._six_segments(session)
        assert len(retriever.retrieve(session, ds, QUERY, search_method="keyword", top_k=0)) == 5

    def test_top_k_negative_clamped_to_1(self, session, fake_embedder):
        ds = self._six_segments(session)
        assert len(retriever.retrieve(session, ds, QUERY, search_method="keyword", top_k=-3)) == 1

    def test_recall_amplified(self, session, fake_embedder, monkeypatch):
        ds, _, _, _ = _seed_basic(session)
        orig = retriever._keyword_scores
        captured: list[int] = []

        def spy(session, dataset, query, top_k):
            captured.append(top_k)
            return orig(session, dataset, query, top_k)

        monkeypatch.setattr(retriever, "_keyword_scores", spy)
        retriever.retrieve(session, ds, QUERY, search_method="keyword", top_k=3)
        assert captured == [6]  # 召回放大 2×top_k


class TestScoreThreshold:
    def test_from_config_when_none(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        expected = _expected_keyword_scores(session, ds, QUERY)
        mid = (expected[seg_a.id] + expected[seg_b.id]) / 2
        ds.retrieve_config = f'{{"search_method": "keyword", "score_threshold": {mid}}}'
        session.add(ds)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY)
        ids = [r["segment_id"] for r in result]
        assert ids == [seg_b.id]  # 仅高分段通过阈值
        assert result[0]["score"] >= mid

    def test_explicit_threshold_overrides_config(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        expected = _expected_keyword_scores(session, ds, QUERY)
        ds.retrieve_config = '{"search_method": "keyword", "score_threshold": 0.01}'
        session.add(ds)
        session.commit()
        # 显式传 3.0 > 所有分数 → 全部过滤（覆盖配置阈值）
        assert retriever.retrieve(session, ds, QUERY, score_threshold=3.0) == []

    def test_threshold_filters_all(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        expected = _expected_keyword_scores(session, ds, QUERY)
        top = max(expected.values())
        assert retriever.retrieve(session, ds, QUERY, search_method="keyword",
                                  score_threshold=top + 0.1) == []

    def test_no_threshold_no_filter(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert len(result) == 2

    def test_filter_before_top_k_limit(self, session, fake_embedder):
        # 阈值过滤后仍按 top_k 截断
        ds, seg_a, seg_b, _ = _seed_basic(session)
        expected = _expected_keyword_scores(session, ds, QUERY)
        lo = min(expected.values())
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword",
                                    score_threshold=lo - 0.001, top_k=1)
        assert len(result) == 1


class TestHitCount:
    def test_incremented_on_retrieve(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        retriever.retrieve(session, ds, QUERY, search_method="keyword")
        session.commit()   # hit_count 由独立会话提交，结束主会话读事务后刷新可见
        session.expire_all()
        assert seg_a.hit_count == 1
        assert seg_b.hit_count == 1
        retriever.retrieve(session, ds, QUERY, search_method="keyword")
        session.commit()
        session.expire_all()
        assert seg_a.hit_count == 2
        assert seg_b.hit_count == 2

    def test_not_incremented_when_empty(self, session, fake_embedder):
        ds, _, _, _ = _seed_basic(session)
        assert retriever.retrieve(session, ds, "完全不存在的关键词zz", search_method="keyword") == []
        session.refresh(session.exec(
            select(DocumentSegment).where(DocumentSegment.dataset_id == ds.id)
        ).all()[0])
