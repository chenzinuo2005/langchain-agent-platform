# -*- coding: utf-8 -*-
"""app.core.rag.keyword 全分支单元测试（extract_keywords / index_segment_keywords / bm25_score）。"""
import math
import uuid

import pytest
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

import jieba

from app.core.rag import keyword as kw
from app.models import DocumentSegment, KeywordIndex

TEXT_MIXED = "人工智能正在改变世界，深度学习是热门方向。"


class TestExtractKeywords:
    def test_mixed_chinese(self):
        # cut_for_search 生成子词：人工/智能/人工智能 各自成词
        assert kw.extract_keywords(TEXT_MIXED) == [
            "人工", "智能", "人工智能", "正在", "改变", "世界",
            "深度", "学习", "热门", "方向",
        ]

    def test_stopwords_filtered(self):
        result = kw.extract_keywords("我和你在学习中，他是的。")
        assert not any(w in result for w in ("我", "你", "他", "的", "了", "是", "中", "在"))

    def test_single_char_filtered(self):
        assert kw.extract_keywords("abc 你好") == ["abc", "你好"]
        assert kw.extract_keywords("！！！！") == []

    def test_english(self):
        assert kw.extract_keywords("i love you") == ["love"]
        assert kw.extract_keywords("deep learning is great") == ["deep", "learning", "great"]

    def test_mixed_chinese_english(self):
        assert kw.extract_keywords("OpenAI 发布了 GPT5 模型") == ["openai", "发布", "gpt5", "模型"]

    def test_top_k_truncation(self):
        assert kw.extract_keywords(TEXT_MIXED, top_k=3) == ["人工", "智能", "人工智能"]
        assert kw.extract_keywords(TEXT_MIXED, top_k=0) == []

    def test_empty_text(self):
        assert kw.extract_keywords("") == []
        assert kw.extract_keywords(None) == []

    def test_all_stopwords(self):
        assert kw.extract_keywords("的了的") == []
        assert kw.extract_keywords("  ") == []

    def test_non_word_token_filtered(self, monkeypatch):
        # 覆盖 _WORD_RE 分支：无 [0-9a-z\u4e00-\u9fff] 字符且长度>=2 的 token 被丢弃
        monkeypatch.setattr(jieba, "cut_for_search", lambda s: ["好词", "！！！", "ab12"])
        assert kw.extract_keywords("任意") == ["好词", "ab12"]

    def test_duplicate_word_tf_order(self):
        # 频次降序优先于出现顺序；同频次按出现顺序
        result = kw.extract_keywords("人工智能 人工智能 学习 学习 学习")
        assert result == ["学习", "人工", "智能", "人工智能"]


@pytest.fixture()
def session(tmp_path):
    url = "sqlite:///" + str(tmp_path / "kw.db").replace("\\", "/")
    engine = create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _segment(content: str, sid: int | None = None) -> DocumentSegment:
    return DocumentSegment(
        id=sid,
        dataset_id=1,
        document_id=1,
        index_node_id=str(uuid.uuid4()),
        content=content,
        position=0,
        token_count=10,
    )


class TestIndexSegmentKeywords:
    def _rows(self, session):
        return session.exec(
            select(KeywordIndex.dataset_id, KeywordIndex.document_id, KeywordIndex.segment_id,
                   KeywordIndex.keyword, KeywordIndex.tf)
        ).all()

    def test_normal_write_with_tf(self, session):
        # tf = 段内真实频次（cut_for_search：人工智能×2 → 人工×2/智能×2/人工智能×2；学习×3）
        seg = _segment("人工智能 人工智能 学习 学习 学习")
        session.add(seg)
        session.commit()
        kw.index_segment_keywords(session, seg, dataset_id=7, document_id=3)
        session.commit()
        rows = self._rows(session)
        by_kw = {r.keyword: r.tf for r in rows}
        assert by_kw == {"学习": 3, "人工": 2, "智能": 2, "人工智能": 2}
        assert all(r.dataset_id == 7 and r.document_id == 3 and r.segment_id == seg.id for r in rows)

    def test_unique_conflict_skipped_idempotent(self, session):
        seg = _segment("人工智能 学习")
        session.add(seg)
        session.commit()
        kw.index_segment_keywords(session, seg, 1, 1)
        kw.index_segment_keywords(session, seg, 1, 1)  # 幂等：二次插入被 UNIQUE 忽略
        session.commit()
        rows = self._rows(session)
        assert len(rows) == 4  # 人工/智能/人工智能/学习 各一行，未重复插入

    def test_same_keyword_different_segments(self, session):
        seg1 = _segment("人工智能")
        seg2 = _segment("人工智能")
        session.add_all([seg1, seg2])
        session.commit()
        kw.index_segment_keywords(session, seg1, 1, 1)
        kw.index_segment_keywords(session, seg2, 1, 1)
        session.commit()
        rows = self._rows(session)
        assert len(rows) == 6  # 每个 segment 都写 人工/智能/人工智能 三行
        assert {r.segment_id for r in rows} == {seg1.id, seg2.id}

    def test_no_keywords_early_return(self, session):
        seg = _segment("的了的")
        session.add(seg)
        session.commit()
        kw.index_segment_keywords(session, seg, 1, 1)
        session.commit()
        assert self._rows(session) == []

    def test_lowercase_normalized(self, session):
        seg = _segment("HELLO WORLD")
        session.add(seg)
        session.commit()
        kw.index_segment_keywords(session, seg, 1, 1)
        session.commit()
        rows = self._rows(session)
        assert sorted(r.keyword for r in rows) == ["hello", "world"]


class TestBM25Score:
    HITS = [
        {"segment_id": 1, "keywords": {"算法": 1}, "token_count": 100},
        {"segment_id": 2, "keywords": {"算法": 1}, "token_count": 400},
    ]

    def test_normal_ordering(self):
        scores = kw.bm25_score(["算法"], self.HITS)
        assert set(scores) == {1, 2}
        assert scores[1] > scores[2]  # 短文档分更高
        assert scores[1] == pytest.approx(1.25 / (1 + 1.5 * (0.25 + 0.75 * 100 / 250)))
        assert scores[2] == pytest.approx(1.25 / (1 + 1.5 * (0.25 + 0.75 * 400 / 250)))

    def test_idf_clamped_not_negative(self):
        # 所有命中段都含该词（n == total）→ idf 钳位到 0.5，分数仍为正
        scores = kw.bm25_score(["算法"], self.HITS)
        assert all(v > 0 for v in scores.values())
        # 直接验证钳位：构造 n==total 场景
        hits = [{"segment_id": 1, "keywords": {"共同": 2}, "token_count": 50}]
        s = kw.bm25_score(["共同"], hits)[1]
        raw = math.log(0.5 / 1.5) + 1.0
        assert raw < 0.5
        assert s == pytest.approx(0.5 * 2 * 2.5 / (2 + 1.5 * 1.0))

    def test_empty_hits(self):
        assert kw.bm25_score(["算法"], []) == {}

    def test_empty_keywords(self):
        assert kw.bm25_score([], self.HITS) == {}

    def test_query_keyword_not_in_hits_skipped(self):
        scores = kw.bm25_score(["算法", "不存在"], self.HITS)
        assert set(scores) == {1, 2}
        assert scores[1] == pytest.approx(1.25 / (1 + 1.5 * (0.25 + 0.75 * 100 / 250)))

    def test_multi_keyword_sums(self):
        hits = [
            {"segment_id": 1, "keywords": {"a": 1, "b": 1}, "token_count": 100},
            {"segment_id": 2, "keywords": {"a": 1}, "token_count": 100},
        ]
        scores = kw.bm25_score(["a", "b"], hits)
        single = kw.bm25_score(["a"], hits)[1]
        assert scores[1] > single
        assert scores[2] == single

    def test_zero_token_count_avg_len_fallback(self):
        hits = [
            {"segment_id": 1, "keywords": {"a": 1}, "token_count": 0},
            {"segment_id": 2, "keywords": {"a": 1}, "token_count": 0},
        ]
        scores = kw.bm25_score(["a"], hits)
        assert set(scores) == {1, 2}  # avg_len 兜底 1.0，无除零

    def test_score_zero_excluded(self):
        # tf=0（仅 query 出现）→ 该词贡献为 0 → 总分为 0 → 不返回
        hits = [{"segment_id": 1, "keywords": {}, "token_count": 50}]
        assert kw.bm25_score(["缺失"], hits) == {}


class TestSQLRaw:
    def test_insert_or_ignore_constraint(self, session):
        seg = _segment("人工智能")
        session.add(seg)
        session.commit()
        session.execute(
            text(
                "INSERT OR IGNORE INTO keywordindex "
                "(dataset_id, document_id, segment_id, keyword, tf) "
                "VALUES (:d, :doc, :s, :k, :tf)"
            ),
            {"d": 1, "doc": 1, "s": seg.id, "k": "人工智能", "tf": 1},
        )
        session.execute(
            text(
                "INSERT OR IGNORE INTO keywordindex "
                "(dataset_id, document_id, segment_id, keyword, tf) "
                "VALUES (:d, :doc, :s, :k, :tf)"
            ),
            {"d": 1, "doc": 1, "s": seg.id, "k": "人工智能", "tf": 9},
        )
        session.commit()
        rows = session.exec(
            select(KeywordIndex).where(KeywordIndex.keyword == "人工智能")
        ).all()
        assert len(rows) == 1
        assert rows[0].tf == 1
