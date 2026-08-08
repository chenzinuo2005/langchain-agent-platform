# -*- coding: utf-8 -*-
"""app.core.rag.embeddings 全分支单元测试（构造 / LRU 复用 / CacheEmbedding 缓存）。"""
import pytest

from app.core.rag import embeddings as emb


class _FakeOpenAIEmbeddings:
    """记录构造参数，不发起真实网络调用。"""

    instances: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = kwargs.get("model", "m")
        _FakeOpenAIEmbeddings.instances.append(kwargs)

    def embed_query(self, text: str) -> list[float]:
        return [0.5, 0.5]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5]] * len(texts)


class _CountingEmbeddings:
    """计数底层调用，可注入异常/错误返回。"""

    def __init__(self):
        self.model = "m"
        self.query_calls = 0
        self.doc_calls: list[list[str]] = []
        self.query_result = [1.0, 0.0]
        self.doc_result: list[list[float]] | None = None
        self.doc_error: Exception | None = None

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self.query_result

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.doc_error:
            raise self.doc_error
        self.doc_calls.append(list(texts))
        if self.doc_result is None:
            return [[1.0, 0.0]] * len(texts)
        return self.doc_result


@pytest.fixture(autouse=True)
def _clear_caches():
    emb._build_embeddings_cached.cache_clear()
    emb._build_cache_cached.cache_clear()
    _FakeOpenAIEmbeddings.instances.clear()
    yield
    emb._build_embeddings_cached.cache_clear()
    emb._build_cache_cached.cache_clear()


class TestBuildEmbeddings:
    def test_construct_with_normalized_base_url(self, monkeypatch):
        monkeypatch.setattr(emb, "OpenAIEmbeddings", _FakeOpenAIEmbeddings)
        obj = emb.build_embeddings("http://localhost:9999/", "sk-1", "embed-1")
        kw = _FakeOpenAIEmbeddings.instances[-1]
        assert kw["base_url"] == "http://localhost:9999/v1"
        assert kw["api_key"] == "sk-1"
        assert kw["model"] == "embed-1"
        assert kw["timeout"] == 120.0
        assert kw["max_retries"] == 2
        assert kw["check_embedding_ctx_length"] is False
        assert isinstance(obj, _FakeOpenAIEmbeddings)

    def test_base_url_already_v1_unchanged(self, monkeypatch):
        monkeypatch.setattr(emb, "OpenAIEmbeddings", _FakeOpenAIEmbeddings)
        emb.build_embeddings("http://x/v1", "k", "m")
        assert _FakeOpenAIEmbeddings.instances[-1]["base_url"] == "http://x/v1"

    def test_lru_reuse_same_args(self, monkeypatch):
        monkeypatch.setattr(emb, "OpenAIEmbeddings", _FakeOpenAIEmbeddings)
        a = emb.build_embeddings("http://a", "k", "m")
        b = emb.build_embeddings("http://a", "k", "m")
        assert a is b
        assert len(_FakeOpenAIEmbeddings.instances) == 1

    def test_different_args_new_instance(self, monkeypatch):
        monkeypatch.setattr(emb, "OpenAIEmbeddings", _FakeOpenAIEmbeddings)
        a = emb.build_embeddings("http://a", "k", "m")
        b = emb.build_embeddings("http://a", "k2", "m")
        assert a is not b
        assert len(_FakeOpenAIEmbeddings.instances) == 2


class TestBuildCacheEmbedding:
    def test_lru_reuse(self, monkeypatch):
        monkeypatch.setattr(emb, "OpenAIEmbeddings", _FakeOpenAIEmbeddings)
        a = emb.build_cache_embedding("http://a", "k", "m")
        b = emb.build_cache_embedding("http://a", "k", "m")
        c = emb.build_cache_embedding("http://a", "k2", "m")
        assert isinstance(a, emb.CacheEmbedding)
        assert a is b
        assert a is not c

    def test_embed_query_cached(self, monkeypatch):
        # 走真实构建链路：OpenAIEmbeddings 打桩 → CacheEmbedding 缓存生效
        fake = _CountingEmbeddings()
        monkeypatch.setattr(emb, "OpenAIEmbeddings", lambda **kw: fake)
        assert emb.embed_query_cached("http://a", "k", "m", "你好") == [1.0, 0.0]
        assert fake.query_calls == 1
        emb.embed_query_cached("http://a", "k", "m", "你好")
        assert fake.query_calls == 1  # 缓存命中
        emb.embed_query_cached("http://a", "k", "m", "另一文本")
        assert fake.query_calls == 2


class TestCacheEmbeddingQuery:
    def test_cache_hit_single_underlying_call(self):
        fake = _CountingEmbeddings()
        cache = emb.CacheEmbedding(fake, capacity=10)
        v1 = cache.embed_query("同一文本")
        v2 = cache.embed_query("同一文本")
        assert v1 == v2 == [1.0, 0.0]
        assert fake.query_calls == 1

    def test_miss_on_new_text(self):
        fake = _CountingEmbeddings()
        cache = emb.CacheEmbedding(fake, capacity=10)
        cache.embed_query("a")
        cache.embed_query("b")
        assert fake.query_calls == 2

    def test_key_includes_model(self):
        fake = _CountingEmbeddings()
        fake.model = "m1"
        cache = emb.CacheEmbedding(fake, capacity=10)
        k1 = cache._key("文本")
        fake.model = "m2"
        k2 = cache._key("文本")
        assert k1 != k2


class TestCacheEmbeddingDocuments:
    def test_dedup_batch(self):
        fake = _CountingEmbeddings()
        cache = emb.CacheEmbedding(fake, capacity=10)
        r = cache.embed_documents(["t1", "t2", "t1"])
        assert len(r) == 3
        assert r[0] == r[2]
        assert fake.doc_calls == [["t1", "t2", "t1"]]  # 首次全部缺失 → 全量底层调用
        r2 = cache.embed_documents(["t1", "t2", "t1"])
        assert fake.doc_calls == [["t1", "t2", "t1"]]  # 全部缓存命中，不再调用
        r3 = cache.embed_documents(["t1", "t2", "t3"])
        assert fake.doc_calls == [["t1", "t2", "t1"], ["t3"]]  # 仅缺失部分
        assert len(r3) == 3

    def test_result_count_mismatch_raises(self):
        fake = _CountingEmbeddings()
        fake.doc_result = [[1.0, 0.0]]  # 请求 2 条只返回 1 条
        cache = emb.CacheEmbedding(fake, capacity=10)
        with pytest.raises(ValueError, match="embedding 返回条数不一致：请求 2 条，返回 1 条"):
            cache.embed_documents(["t1", "t2"])


class TestCacheEviction:
    def test_capacity_2_evicts_one_oldest(self):
        fake = _CountingEmbeddings()
        cache = emb.CacheEmbedding(fake, capacity=2)
        cache.embed_query("a")
        cache.embed_query("b")
        cache.embed_query("c")  # 超容量 → 淘汰最旧 1 条（a）
        assert fake.query_calls == 3
        cache.embed_query("a")  # a 已淘汰 → 重新调用底层，并淘汰 b
        assert fake.query_calls == 4
        cache.embed_query("b")  # b 已被淘汰 → 再次调用底层，并淘汰 c
        assert fake.query_calls == 5
        cache.embed_query("c")  # c 已被淘汰 → 再次调用底层
        assert fake.query_calls == 6

    def test_capacity_20_evicts_two(self):
        fake = _CountingEmbeddings()
        cache = emb.CacheEmbedding(fake, capacity=20)
        texts = [f"文本{i}" for i in range(21)]
        for t in texts:
            cache.embed_query(t)
        assert fake.query_calls == 21
        # 第 21 次插入时淘汰最旧 2 条（文本0/文本1）
        cache.embed_query("文本0")   # 已淘汰 → 底层调用（19→20 条未再淘汰）
        cache.embed_query("文本2")   # 仍在缓存
        assert fake.query_calls == 22
        cache.embed_query("文本1")   # 已被淘汰
        assert fake.query_calls == 23
