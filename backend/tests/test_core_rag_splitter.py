# -*- coding: utf-8 -*-
"""app.core.rag.splitter 全分支单元测试（纯函数，无 DB）。"""
import pytest

from app.core.rag.splitter import (
    _merge_splits,
    _split_recursive,
    _split_with_regex,
    split_text,
)


def _dedup_join(chunks: list[str], max_overlap: int = 10) -> str:
    """滑过去重：后一块仅追加与前文不重叠（最多 max_overlap）的部分。"""
    joined = chunks[0]
    for c in chunks[1:]:
        for k in range(min(max_overlap, len(c)), -1, -1):
            if joined.endswith(c[:k]):
                joined += c[k:]
                break
    return joined


class TestValidate:
    def test_chunk_size_below_50(self):
        with pytest.raises(ValueError, match="chunk_size 必须在 50~4000"):
            split_text("测试文本", chunk_size=49)

    def test_chunk_size_above_4000(self):
        with pytest.raises(ValueError, match="chunk_size 必须在 50~4000"):
            split_text("测试文本", chunk_size=4001)

    def test_overlap_negative(self):
        with pytest.raises(ValueError, match="chunk_overlap 必须小于 chunk_size"):
            split_text("测试文本", chunk_size=100, chunk_overlap=-1)

    def test_overlap_equal_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_overlap 必须小于 chunk_size"):
            split_text("测试文本", chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_chunk_size(self):
        with pytest.raises(ValueError):
            split_text("测试文本", chunk_size=100, chunk_overlap=101)


class TestDefaultSplit:
    def test_short_text_single_chunk(self):
        assert split_text("短文本。") == ["短文本。"]

    def test_multi_sentence_merged_into_one(self):
        text = "第一句。第二句！第三句？"
        assert split_text(text, chunk_size=600) == [text]

    def test_long_text_multiple_chunks(self):
        text = "这是一个很长的测试文本，" * 40 + "结尾。"
        chunks = split_text(text, chunk_size=100, chunk_overlap=0)
        assert len(chunks) == 6
        assert all(len(c) <= 100 for c in chunks)
        assert "，" in chunks[0]
        assert "".join(chunks) == text

    def test_keep_separator_punctuation_retained(self):
        # keep_separator=True：分隔符（句末标点）随片段保留，可完整拼回原文
        text = "第一句话。" + "这是第二句话内容。" * 30
        chunks = split_text(text, chunk_size=100, chunk_overlap=0)
        assert "".join(chunks) == text
        assert all("。" in c for c in chunks)

    def test_no_separator_long_text_falls_back_to_char_split(self):
        # 无任何可切分隔符 → 兜底单字符切分
        chunks = split_text("a" * 200, chunk_size=50, chunk_overlap=10)
        assert len(chunks) == 5
        assert chunks[:4] == ["a" * 50] * 4
        assert chunks[4] == "a" * 40
        assert all(len(c) <= 50 for c in chunks)
        # 重叠去重后应完整还原原文
        dedup = chunks[0] + "".join(c[10:] for c in chunks[1:])
        assert dedup == "a" * 200

    def test_exact_overlap(self):
        text = "a" * 60 + "b" * 60
        chunks = split_text(text, chunk_size=50, chunk_overlap=10)
        assert len(chunks) == 3
        assert chunks[0] == "a" * 50
        assert all(len(c) <= 50 for c in chunks)
        assert chunks[0][-10:] == chunks[1][:10]
        assert chunks[1][-10:] == chunks[2][:10]
        assert _dedup_join(chunks) == text


class TestCustomSeparators:
    def test_custom_separator_splits_and_recurses(self):
        text = "测" * 60 + "，" + "试" * 60
        chunks = split_text(text, chunk_size=50, chunk_overlap=10, separators=["，"])
        assert chunks == ["测" * 50, "测" * 20, "，" + "试" * 49, "试" * 21]
        assert all(len(c) <= 50 for c in chunks)
        assert chunks[0][-10:] == chunks[1][:10]
        assert _dedup_join(chunks) == text

    def test_empty_separator_list_appends_fallback(self):
        assert split_text("abcdefghij", chunk_size=50, chunk_overlap=10, separators=[]) == ["abcdefghij"]

    def test_separator_list_without_trailing_empty_gets_fallback(self):
        # ["x"] 不存在于文本 → 兜底按字符切
        assert split_text("abcdefghij", chunk_size=50, chunk_overlap=10, separators=["x"]) == ["abcdefghij"]

    def test_string_separator_arg_accepted(self):
        # separators 传 str 会被 list() 包一层
        chunks = split_text("甲，乙，丙", chunk_size=50, chunk_overlap=10, separators="，")
        assert chunks == ["甲，乙，丙"]


class TestEmptyAndWhitespace:
    def test_empty_string(self):
        assert split_text("") == []

    def test_whitespace_only(self):
        assert split_text("   \n  ") == []

    def test_pure_punctuation(self):
        assert split_text("，。！？") == ["，。！？"]


class TestPrivateFunctions:
    def test_split_with_regex_keep_separator_odd_parts(self):
        assert _split_with_regex("a。b。c", "。", True) == ["a", "。b", "。c"]

    def test_split_with_regex_keep_separator_trailing(self):
        assert _split_with_regex("a。b。", "。", True) == ["a", "。b", "。"]

    def test_split_with_regex_not_keep_separator(self):
        assert _split_with_regex("a。b。c", "。", False) == ["a", "b", "c"]

    def test_split_with_regex_not_keep_separator_empty_parts_filtered(self):
        assert _split_with_regex("。。", "。", False) == []

    def test_split_with_regex_empty_separator_chars(self):
        assert _split_with_regex("abc", "", True) == ["a", "b", "c"]

    def test_split_with_regex_keep_separator_empty_results_filtered(self):
        assert _split_with_regex("。", "。", True) == ["。"]

    def test_split_recursive_single_separator_append_branch(self):
        # new_separators 为空且超长片段无法再切 → 直接 append（兜底分支）
        out = _split_recursive("a" * 200 + "x", ["x"], 50, 10)
        assert out == ["a" * 200, "x"]

    def test_split_recursive_flush_good_before_long_split(self):
        # 短片段堆积后遇到超长片段 → 先 flush good 再 append 超长片段（good 非空分支）
        out = _split_recursive("ab" + "x" + "c" * 200, ["x"], 50, 10)
        assert out == ["ab", "x" + "c" * 200]

    def test_merge_splits_chunk_size_boundary(self):
        assert _merge_splits(["a" * 20] * 6, "", 50, 40) == ["a" * 40] * 5

    def test_merge_splits_single_current_no_separator(self):
        assert _merge_splits(["abc"], "", 50, 10) == ["abc"]
