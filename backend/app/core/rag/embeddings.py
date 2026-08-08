"""Embedding 构建（复用 llm_factory.normalize_base_url）+ 进程内 LRU 缓存。"""
import hashlib
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from ..llm_factory import normalize_base_url


@lru_cache(maxsize=128)
def _build_embeddings_cached(base_url: str, api_key: str, model_name: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        base_url=normalize_base_url(base_url),
        api_key=api_key,
        model=model_name,
        timeout=120.0,
        max_retries=2,
        check_embedding_ctx_length=False,
    )


def build_embeddings(base_url: str, api_key: str, model_name: str) -> OpenAIEmbeddings:
    """按 (base_url, api_key, model) 复用 OpenAIEmbeddings 实例。"""
    return _build_embeddings_cached(base_url, api_key, model_name)


class CacheEmbedding:
    """进程内 LRU 缓存（dict 保持插入序，超容量淘汰最旧 10%）。"""

    def __init__(self, embeddings: OpenAIEmbeddings, capacity: int = 20000):
        self._embeddings = embeddings
        self._cache: dict[str, list[float]] = {}
        self._capacity = capacity

    def _key(self, text: str) -> str:
        model = getattr(self._embeddings, "model", "")
        return hashlib.md5(f"{model}:{text}".encode("utf-8")).hexdigest()

    def _put(self, key: str, vec: list[float]) -> None:
        if len(self._cache) >= self._capacity:
            for old in list(self._cache)[: max(1, self._capacity // 10)]:
                del self._cache[old]
        self._cache[key] = vec

    def embed_query(self, text: str) -> list[float]:
        key = self._key(text)
        if key in self._cache:
            return self._cache[key]
        vec = self._embeddings.embed_query(text)
        self._put(key, vec)
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            results = self._embeddings.embed_documents([texts[i] for i in missing])
            if len(results) != len(missing):
                raise ValueError(
                    f"embedding 返回条数不一致：请求 {len(missing)} 条，返回 {len(results)} 条"
                )
            for key, vec in zip(missing, results):
                self._put(keys[key], vec)
        return [self._cache[k] for k in keys]


@lru_cache(maxsize=64)
def _build_cache_cached(base_url: str, api_key: str, model_name: str) -> CacheEmbedding:
    return CacheEmbedding(_build_embeddings_cached(base_url, api_key, model_name))


def build_cache_embedding(base_url: str, api_key: str, model_name: str) -> CacheEmbedding:
    """按 (base_url, api_key, model) 复用 CacheEmbedding 实例。"""
    return _build_cache_cached(base_url, api_key, model_name)


def embed_query_cached(base_url: str, api_key: str, model_name: str, text: str) -> list[float]:
    return build_cache_embedding(base_url, api_key, model_name).embed_query(text)
