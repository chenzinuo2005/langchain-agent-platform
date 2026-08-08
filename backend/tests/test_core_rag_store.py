# -*- coding: utf-8 -*-
"""app.core.rag.store 全分支单元测试（向量 BLOB 打包 / 加载 / 余弦检索）。"""
import numpy as np
import pytest

from app.core.rag.store import cosine_search, load_vectors, vectorize


class TestVectorize:
    def test_normalization_unit_norm(self):
        blobs = vectorize([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dim=3)
        # [3,4,0] 归一化 → [0.6, 0.8, 0]
        mat = load_vectors(blobs)
        assert mat.shape == (2, 3)
        np.testing.assert_allclose(mat[0], [0.6, 0.8, 0.0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(mat[0]), 1.0, atol=1e-6)
        np.testing.assert_allclose(mat[1], [0.0, 0.0, 0.0])

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="向量维度不一致：期望 3，收到 2"):
            vectorize([[1.0, 2.0]], dim=3)

    def test_zero_vector_not_divided(self):
        blobs = vectorize([[0.0, 0.0, 0.0]], dim=3)
        np.testing.assert_allclose(load_vectors(blobs), [[0.0, 0.0, 0.0]])

    def test_float32_precision(self):
        blobs = vectorize([[1.0, 2.0, 3.0]], dim=3)
        mat = load_vectors(blobs)
        assert mat.dtype == np.float32
        norm = float(np.linalg.norm(mat[0]))
        assert norm == pytest.approx(1.0, abs=1e-6)

    def test_packer_cache_reuse_same_dim(self):
        # 同维度复用 _packer lru 缓存（行为等价即可）
        b1 = vectorize([[1.0, 0.0]], dim=2)
        b2 = vectorize([[0.5, 0.5]], dim=2)
        assert load_vectors(b1 + b2).shape == (2, 2)

    def test_multi_vector_roundtrip(self):
        vecs = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        mat = load_vectors(vectorize(vecs, 3))
        assert mat.shape == (3, 3)
        np.testing.assert_allclose(
            np.linalg.norm(mat, axis=1), [1.0, 1.0, 1.0], atol=1e-6
        )


class TestLoadVectors:
    def test_empty_list(self):
        mat = load_vectors([])
        assert mat.shape == (0, 0)

    def test_multi_row_shape(self):
        blobs = vectorize([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dim=2)
        mat = load_vectors(blobs)
        assert mat.shape == (3, 2)
        assert mat.dtype == np.float32


class TestCosineSearch:
    def _blobs(self, rows):
        return vectorize(rows, 8)

    def test_empty_list(self):
        assert cosine_search([], [1.0, 0.0], 5) == []

    def test_top_k_greater_than_n(self):
        blobs = self._blobs([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        result = cosine_search(blobs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=10)
        assert len(result) == 2

    def test_known_scores_sorted_desc(self):
        blobs = self._blobs([
            [1, 0, 0, 0, 0, 0, 0, 0],   # 与 query 余弦 1.0
            [0, 1, 0, 0, 0, 0, 0, 0],   # 0.0
            [1, 1, 0, 0, 0, 0, 0, 0],   # 归一化后 ~0.707
            [0, 0, 0, 0, 0, 0, 0, 1],   # 0.0
        ])
        result = cosine_search(blobs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=4)
        assert result[0] == (0, pytest.approx(1.0))
        assert result[1] == (2, pytest.approx(1 / np.sqrt(2), abs=1e-5))
        assert {i for i, s in result[2:]} == {1, 3}
        assert all(s == pytest.approx(0.0) for i, s in result[2:])
        assert [s for i, s in result] == sorted([s for i, s in result], reverse=True)

    def test_top_k_truncation(self):
        blobs = self._blobs([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
        ])
        result = cosine_search(blobs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=2)
        assert len(result) == 2
        assert result[0][0] == 0
        assert result[0][1] == pytest.approx(1.0)

    def test_top_k_zero(self):
        blobs = self._blobs([[1, 0, 0, 0, 0, 0, 0, 0]])
        assert cosine_search(blobs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=0) == []

    def test_query_not_normalized_still_correct(self):
        blobs = self._blobs([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        result = cosine_search(blobs, [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=2)
        assert result[0] == (0, pytest.approx(1.0))
        assert result[1] == (1, pytest.approx(0.0))

    def test_zero_query_vector(self):
        # 零向量查询无区分度 → 直接返回空（产品行为）
        blobs = self._blobs([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        assert cosine_search(blobs, [0.0] * 8, top_k=2) == []

    def test_ties_all_returned(self):
        blobs = self._blobs([[1, 0, 0, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0, 0, 0]])
        result = cosine_search(blobs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], top_k=2)
        # [1,0,...] 归一化后仍是 [1,0] → 1.0；[0.5,0.5] 归一化为 [~0.707, ~0.707] → ~0.707
        assert len(result) == 2
        assert result[0][0] == 0
        assert result[1][0] == 1
        assert result[1][1] == pytest.approx(1 / np.sqrt(2), abs=1e-5)
