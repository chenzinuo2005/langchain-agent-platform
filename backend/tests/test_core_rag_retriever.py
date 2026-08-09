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
    """按与实现相同的方式计算期望 BM25 分数（复刻 _keyword_scores 逻辑，含段表 join + enabled 过滤）。"""
    keywords = extract_keywords(query, top_k=20)
    rows = session.exec(
        select(KeywordIndex.segment_id, KeywordIndex.keyword, KeywordIndex.tf)
        .join(DatasetDocument, DatasetDocument.id == KeywordIndex.document_id)
        .join(DocumentSegment, DocumentSegment.id == KeywordIndex.segment_id)
        .where(
            KeywordIndex.dataset_id == ds.id,
            KeywordIndex.keyword.in_(keywords),
            DatasetDocument.enabled.is_(True),
            DocumentSegment.enabled.is_(True),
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

    def test_orphan_keyword_rows_excluded_by_join(self, session, fake_embedder):
        ds = _make_dataset(session)
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        seg = _make_segment(session, ds, doc, SHORT)
        # 指向不存在 segment 的孤儿倒排行（join 段表后被过滤，不再参与打分）
        session.add(KeywordIndex(dataset_id=ds.id, document_id=doc.id,
                                 segment_id=999999, keyword="人工智能", tf=1))
        session.commit()
        scores = retriever._keyword_scores(session, ds, QUERY, top_k=10)
        assert 999999 not in scores
        assert seg.id in scores
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert seg.id in {r["segment_id"] for r in result}

    def test_disabled_segment_excluded_keyword(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        seg_b.enabled = False
        session.add(seg_b)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert seg_a.id in {r["segment_id"] for r in result}
        assert seg_b.id not in {r["segment_id"] for r in result}

    def test_disabled_segment_excluded_vector(self, session, fake_embedder):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        seg_b.enabled = False
        session.add(seg_b)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY, search_method="vector")
        assert [r["segment_id"] for r in result] == [seg_a.id]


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
    def test_both_routes_fusion_0505_minmax(self):
        v = {1: 1.0, 2: 0.5}
        k = {2: 1.0, 3: 0.5}
        out = retriever._hybrid_scores(v, k, method="minmax")
        # v 归一化 {1:1, 2:0}；k 归一化 {2:1, 3:0}；融合 = 0.5 每路
        assert out == {1: 0.5, 2: 0.5, 3: 0.0}

    def test_rrf_ranks_union(self):
        # v 排名 {1:1, 2:2}，k 排名 {2:1, 3:2} → 贡献 1/(60+rank)：
        # sid1 = 1/61（v1），sid2 = 1/62 + 1/61（v2+k1），sid3 = 1/62（k2）
        v = {1: 1.0, 2: 0.5}
        k = {2: 1.0, 3: 0.5}
        out = retriever._rrf_scores(v, k)
        assert set(out) == {1, 2, 3}
        assert out[1] == pytest.approx(1.0 / 61)
        assert out[2] == pytest.approx(1.0 / 61 + 1.0 / 62)
        assert out[3] == pytest.approx(1.0 / 62)
        assert out[2] == max(out.values())
        assert out[1] > out[3]
        hybrid = retriever._hybrid_scores(v, k)   # 默认 rrf（归一化后）
        assert hybrid[2] == max(hybrid.values())
        assert hybrid[1] > hybrid[3]

    def test_rrf_scales_insensitive(self):
        # 两路分数差 100 倍，仍按 rank 融合（排名不变 → 融合结果不变）
        v1, k1 = {1: 1.0, 2: 0.5}, {2: 1.0, 3: 0.5}
        v2, k2 = {1: 100.0, 2: 50.0}, {2: 100.0, 3: 50.0}
        assert retriever._rrf_scores(v1, k1) == retriever._rrf_scores(v2, k2)

    def test_rrf_one_route_empty_union(self):
        # 单路有结果 → 直接透传原始分（不做 RRF）
        out = retriever._rrf_scores({1: 0.7, 2: 0.3}, {})
        assert out == {1: 1.0 / 61, 2: 1.0 / 62}

    def test_vector_only_raw(self):
        assert retriever._hybrid_scores({1: 0.7, 2: 0.3}, {}) == {1: 0.7, 2: 0.3}

    def test_keyword_only_raw(self):
        assert retriever._hybrid_scores({}, {5: 0.9}) == {5: 0.9}

    def test_both_empty(self):
        assert retriever._hybrid_scores({}, {}) == {}

    def test_single_score_each_side_fusion(self):
        # 双路都有结果（单元素）→ rrf 归一化后全 1.0
        out = retriever._hybrid_scores({1: 0.4}, {1: 0.8})
        assert out == {1: 1.0}


class TestRetrieveHybrid:
    def test_fusion_cross_blend_minmax(self, session, fake_embedder):
        # 显式 fusion="minmax"：seg_a 向量胜（1.0）但关键词负（长文）；seg_b 反之 → 各 0.5
        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = '{"fusion": "minmax"}'
        session.add(ds)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        pairs = {(r["segment_id"], r["score"]) for r in result}
        assert pairs == {(seg_a.id, 0.5), (seg_b.id, 0.5)}
        assert all(r["source"] == "hybrid" for r in result)

    def test_fusion_rrf_default_cross_blend(self, session, fake_embedder):
        # 默认 rrf：两段在两路各占第 1/2 名 → 融合分相等（排名对称）
        ds, seg_a, seg_b, _ = _seed_basic(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        ids = {r["segment_id"] for r in result}
        assert ids == {seg_a.id, seg_b.id}
        by_id = {r["segment_id"]: r["score"] for r in result}
        assert by_id[seg_a.id] == pytest.approx(by_id[seg_b.id])   # RRF 对称 → 等分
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


class TestEconomyDefaultDowngrade:
    """economy 库默认 retrieve_config.search_method=hybrid：调用方未显式指定时应降级 keyword。"""

    def test_economy_no_search_method_downgrades_to_keyword(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy",
                           retrieve_config='{"search_method": "hybrid"}')
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        _make_segment(session, ds, doc, SHORT)
        result = retriever.retrieve(session, ds, QUERY)   # 不传 search_method → 不再 400
        assert len(result) == 1
        assert result[0]["source"] == "keyword"

    def test_economy_no_search_method_empty_config(self, session, fake_embedder):
        # 无 retrieve_config 时兜底默认 hybrid → 同样降级 keyword
        ds = _make_dataset(session, technique="economy")
        doc = DatasetDocument(dataset_id=ds.id, name="d", content="x")
        session.add(doc)
        session.commit()
        session.refresh(doc)
        _make_segment(session, ds, doc, SHORT)
        result = retriever.retrieve(session, ds, QUERY)
        assert result and result[0]["source"] == "keyword"

    def test_economy_explicit_hybrid_still_400(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy",
                           retrieve_config='{"search_method": "hybrid"}')
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        assert ei.value.status_code == 400
        assert "economy 库仅支持 keyword" in ei.value.detail

    def test_economy_explicit_vector_still_400(self, session, fake_embedder):
        ds = _make_dataset(session, technique="economy",
                           retrieve_config='{"search_method": "hybrid"}')
        with pytest.raises(HTTPException) as ei:
            retriever.retrieve(session, ds, QUERY, search_method="vector")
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

    def test_string_threshold_from_config_coerced(self, session, fake_embedder):
        """P2 配置 score_threshold 为字符串（如 "0.5"）→ 强转 float 后过滤生效，检索不 500。"""
        ds, seg_a, seg_b, _ = _seed_basic(session)
        expected = _expected_keyword_scores(session, ds, QUERY)
        mid = (expected[seg_a.id] + expected[seg_b.id]) / 2
        ds.retrieve_config = f'{{"search_method": "keyword", "score_threshold": "{mid}"}}'
        session.add(ds)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY)
        assert [r["segment_id"] for r in result] == [seg_b.id]   # 仅高分段通过阈值

    def test_invalid_string_threshold_no_filter(self, session, fake_embedder):
        """P2 非法字符串阈值（无法转 float）→ 视为未配置，不过滤、不抛错。"""
        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = '{"search_method": "keyword", "score_threshold": "abc"}'
        session.add(ds)
        session.commit()
        assert len(retriever.retrieve(session, ds, QUERY)) == 2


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

    def test_hit_count_commit_failure_does_not_break_retrieve(
        self, session, fake_embedder, monkeypatch, caplog
    ):
        """P1-3 独立会话 hit_count 提交失败 → 仅告警，检索仍正常返回。"""
        import logging

        ds, seg_a, seg_b, _ = _seed_basic(session)
        orig_session = retriever.Session

        class _BoomCommitSession(orig_session):
            """只影响 hit_count 的独立会话（retrieve 内新建），外部 fixture 会话不受影响。"""

            def commit(self):
                raise RuntimeError("sqlite 锁冲突（模拟）")

        monkeypatch.setattr(retriever, "Session", _BoomCommitSession)
        with caplog.at_level(logging.WARNING, logger="app.rag.retriever"):
            result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert [r["segment_id"] for r in result] == [seg_b.id, seg_a.id]
        assert any("hit_count 累计失败" in r.message for r in caplog.records)


def _make_parent_child(session, ds, doc, parent_content, child_contents, start=0, vec=None):
    """构造父块 + 子块（子块带向量与关键词），返回 (parent, children)。"""
    parent = DocumentSegment(
        dataset_id=ds.id, document_id=doc.id, index_node_id=str(uuid.uuid4()),
        content=parent_content, position=start, token_count=round(len(parent_content) * 1.3),
        level=0, parent_id=None, embedding=None,
    )
    session.add(parent)
    session.commit()
    session.refresh(parent)
    children = []
    for i, c in enumerate(child_contents):
        seg = DocumentSegment(
            dataset_id=ds.id, document_id=doc.id, index_node_id=str(uuid.uuid4()),
            content=c, position=start + 1 + i, token_count=round(len(c) * 1.3),
            level=1, parent_id=parent.id,
            embedding=vectorize([vec], 8)[0] if vec is not None else None,
        )
        session.add(seg)
        session.commit()
        session.refresh(seg)
        index_segment_keywords(session, seg, ds.id, doc.id)
        session.commit()
        children.append(seg)
    return parent, children


class TestParentBackfill:
    def _seed(self, session):
        provider = Provider(name="p", base_url="http://b", api_key="k", model_name="m")
        session.add(provider)
        session.commit()
        session.refresh(provider)
        ds = _make_dataset(session, provider_id=provider.id)
        doc = DatasetDocument(dataset_id=ds.id, name="doc-p", content="x", enabled=True)
        session.add(doc)
        session.commit()
        session.refresh(doc)
        parent, children = _make_parent_child(
            session, ds, doc,
            "父块全文：人工智能与深度学习的关系总述。",
            [LONG, LONG],   # 两个子块都命中关键词 人工智能
            vec=[1, 0, 0, 0, 0, 0, 0, 0],
        )
        return ds, doc, parent, children

    def test_backfill_replaces_group_when_min_hits_met(self, session, fake_embedder):
        ds, doc, parent, children = self._seed(session)
        ds.retrieve_config = (
            '{"search_method": "hybrid", "parent_backfill": {"enabled": true, "min_hits": 2}}'
        )
        session.add(ds)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY)
        assert len(result) == 1
        hit = result[0]
        assert hit["content"] == parent.content
        assert hit["segment_id"] in {c.id for c in children}   # 保留子段 id（最高分子段）
        assert hit["document_id"] == doc.id
        assert hit["document_name"] == "doc-p"
        assert hit["chunk_index"] == min(c.position for c in children)   # 组内最小 position
        assert "+parent" in hit["source"]
        assert hit["score"] > 0

    def test_backfill_skipped_when_min_hits_not_met(self, session, fake_embedder):
        ds, doc, parent, children = self._seed(session)
        ds.retrieve_config = (
            '{"search_method": "hybrid", "parent_backfill": {"enabled": true, "min_hits": 3}}'
        )
        session.add(ds)
        session.commit()
        result = retriever.retrieve(session, ds, QUERY)
        # 组内 2 < min_hits=3 → 不回填，返回两个子段
        assert {r["segment_id"] for r in result} == {c.id for c in children}
        assert all("+parent" not in r["source"] for r in result)

    def test_backfill_disabled_by_default(self, session, fake_embedder):
        ds, doc, parent, children = self._seed(session)
        result = retriever.retrieve(session, ds, QUERY, search_method="hybrid")
        assert {r["segment_id"] for r in result} == {c.id for c in children}
        assert all("+parent" not in r["source"] for r in result)


class TestRerank:
    def test_rerank_enabled_reorders_and_replaces_score(self, session, fake_embedder, monkeypatch):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = (
            '{"search_method": "keyword", "rerank": {"enabled": true, "top_n": 5}}'
        )
        session.add(ds)
        session.commit()

        def fake_rerank(query, items, top_n, keep, model=None):
            # 确定性假 rerank：按 segment_id 升序打分（与 BM25 降序相反 → 排序被改写）
            ranked = sorted(items, key=lambda x: x["segment_id"])
            return [
                {**it, "score": 1.0 - i / 10.0, "source": it["source"] + "+rerank"}
                for i, it in enumerate(ranked[:keep])
            ]

        monkeypatch.setattr(retriever, "rerank", fake_rerank)
        result = retriever.retrieve(session, ds, QUERY)
        assert [r["segment_id"] for r in result] == [seg_a.id, seg_b.id]   # rerank 后顺序反转
        assert all("+rerank" in r["source"] for r in result)
        assert result[0]["score"] == 1.0   # score 替换为 rerank 分

    def test_rerank_disabled_untouched(self, session, fake_embedder, monkeypatch):
        ds, seg_a, seg_b, _ = _seed_basic(session)
        called = []
        monkeypatch.setattr(retriever, "rerank", lambda *a, **k: called.append(1) or [])
        result = retriever.retrieve(session, ds, QUERY, search_method="keyword")
        assert called == []
        assert len(result) == 2
        assert all("+rerank" not in r["source"] for r in result)

    def test_rerank_exception_degrades_to_skip(self, session, fake_embedder, monkeypatch, caplog):
        import logging

        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = '{"search_method": "keyword", "rerank": {"enabled": true}}'
        session.add(ds)
        session.commit()

        def boom(*a, **k):
            raise ValueError("reranker 模型不存在")

        monkeypatch.setattr(retriever, "rerank", boom)
        with caplog.at_level(logging.WARNING, logger="app.rag.retriever"):
            result = retriever.retrieve(session, ds, QUERY)
        assert len(result) == 2   # 降级不阻塞，返回原排序
        assert any("rerank 不可用" in r.message for r in caplog.records)

    def test_rerank_model_passed_through(self, session, fake_embedder, monkeypatch):
        """P1-2 新结构 model 键须原样透传给 rerank。"""
        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = (
            '{"search_method": "keyword", "rerank": '
            '{"enabled": true, "model": "bge-reranker-v2-m3", "top_n": 5}}'
        )
        session.add(ds)
        session.commit()
        seen = {}

        def spy(query, items, top_n, keep, model=None):
            seen["model"] = model
            return items

        monkeypatch.setattr(retriever, "rerank", spy)
        retriever.retrieve(session, ds, QUERY)
        assert seen["model"] == "bge-reranker-v2-m3"

    def test_rerank_model_falls_back_to_model_name(self, session, fake_embedder, monkeypatch):
        """P1-2 旧结构 model_name 键兜底（无 model 键时）。"""
        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = (
            '{"search_method": "keyword", "rerank": '
            '{"enabled": true, "model_name": "legacy-reranker"}}'
        )
        session.add(ds)
        session.commit()
        seen = {}

        def spy(query, items, top_n, keep, model=None):
            seen["model"] = model
            return items

        monkeypatch.setattr(retriever, "rerank", spy)
        retriever.retrieve(session, ds, QUERY)
        assert seen["model"] == "legacy-reranker"

    def test_rerank_model_empty_uses_default(self, session, fake_embedder, monkeypatch):
        """P1-2 配置 model 为空（新库未配置/旧结构空值）→ 兜底默认模型名。"""
        from app.core.rag.reranker import DEFAULT_RERANKER_MODEL

        ds, seg_a, seg_b, _ = _seed_basic(session)
        ds.retrieve_config = (
            '{"search_method": "keyword", "rerank": {"enabled": true}}'
        )
        session.add(ds)
        session.commit()
        seen = {}

        def spy(query, items, top_n, keep, model=None):
            seen["model"] = model
            return items

        monkeypatch.setattr(retriever, "rerank", spy)
        retriever.retrieve(session, ds, QUERY)
        assert seen["model"] == DEFAULT_RERANKER_MODEL
