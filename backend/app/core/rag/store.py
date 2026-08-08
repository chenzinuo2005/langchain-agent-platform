"""向量存取唯一接口：BLOB 序列化 / numpy 零拷贝加载 / 余弦检索。"""
import struct
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def _packer(dim: int) -> struct.Struct:
    return struct.Struct(f"<{dim}f")


def vectorize(vectors: list[list[float]], dim: int) -> list[bytes]:
    """向量归一化后打包为 float32 小端 BLOB。"""
    pack = _packer(dim)
    blobs: list[bytes] = []
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"向量维度不一致：期望 {dim}，收到 {len(vec)}")
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        blobs.append(pack.pack(*arr.tolist()))
    return blobs


def load_vectors(rows: list[bytes]) -> np.ndarray:
    """numpy.frombuffer 零拷贝加载 BLOB 列表为 (n, dim) 矩阵。"""
    if not rows:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack([np.frombuffer(r, dtype=np.float32) for r in rows])


def cosine_search(
    embedding_bytes_list: list[bytes],
    query_vector: list[float],
    top_k: int,
) -> list[tuple[int, float]]:
    """全表余弦检索（向量已归一化，余弦 = 点积），返回 [(row_index, score)] 按分降序。"""
    mat = load_vectors(embedding_bytes_list)
    n_rows = mat.shape[0]
    if n_rows == 0:
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if norm == 0:
        return []   # 零向量查询无区分度，直接返回空，避免全 0 垃圾分
    q = q / norm
    scores = mat @ q
    k = min(top_k, n_rows)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]
