"""测试全局配置。

关键顺序：必须在导入 app.* 之前把 DATABASE_URL / RAG_FILES_DIR 指向临时目录，
否则 app.db 的模块级 engine 会连到开发库。
"""
import hashlib
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

_TMPDIR = tempfile.mkdtemp(prefix="agent_platform_test_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_TMPDIR, "test.db").replace("\\", "/")
os.environ["RAG_FILES_DIR"] = os.path.join(_TMPDIR, "rag_data").replace("\\", "/")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text as sa_text  # noqa: E402

from app.db import engine, init_db  # noqa: E402
from app.main import app  # noqa: E402

init_db()

TABLES = [
    "keywordindex",
    "documentsegment",
    "datasetdocument",
    "dataset",
    "workflow",
    "agent",
    "tool",
    "provider",
]
FILES_ROOT = Path(os.environ["RAG_FILES_DIR"]) / "files"


@pytest.fixture(autouse=True)
def clean_db():
    """每个用例前清空全部表（TRUNCATE 语义）+ 清空落盘文件目录。"""
    with engine.begin() as conn:
        for t in TABLES:
            conn.execute(sa_text(f"DELETE FROM {t}"))
    if FILES_ROOT.is_dir():
        shutil.rmtree(FILES_ROOT, ignore_errors=True)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 假 embedding：文本 bigram 哈希 → 8 维归一化向量（确定性，不发起真网络调用）
# ---------------------------------------------------------------------------
_EMBEDDING_DIM = 8


class _FakeEmbeddings:
    def __init__(self, dim=_EMBEDDING_DIM):
        self.dim = dim
        self.model = "fake-model"

    def _vec(self, text: str) -> list[float]:
        t = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (text or "").lower())
        vec = [0.0] * self.dim
        for i in range(len(t) - 1):
            bigram = t[i : i + 2]
            h = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def _fake_cache_embedding(base_url: str, api_key: str, model_name: str) -> _FakeEmbeddings:
    return _FakeEmbeddings()


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    """indexer/retriever 各自 `from .embeddings import build_cache_embedding`，
    名字绑定在各自模块命名空间，须按模块打点。"""
    monkeypatch.setattr("app.core.rag.indexer.build_cache_embedding", _fake_cache_embedding)
    monkeypatch.setattr("app.core.rag.retriever.build_cache_embedding", _fake_cache_embedding)


# ---------------------------------------------------------------------------
# 假 LLM：仅 providers/agents 的 test 端点需要（chat 只测错误路径，不触发 build_llm）
# ---------------------------------------------------------------------------
class _FakeLLMReply:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    def __init__(self, content: str = "成功"):
        self._content = content

    def invoke(self, *args, **kwargs) -> _FakeLLMReply:
        return _FakeLLMReply(self._content)


def _fake_build_llm(*args, **kwargs) -> _FakeLLM:
    return _FakeLLM()


@pytest.fixture
def fake_llm(monkeypatch):
    """workflows.py 未 import build_llm，不需要也不可 patch。"""
    monkeypatch.setattr("app.api.providers.build_llm", _fake_build_llm)
    monkeypatch.setattr("app.api.agents.build_llm", _fake_build_llm)
    monkeypatch.setattr("app.api.chat.build_llm", _fake_build_llm)
    return _fake_build_llm


# ---------------------------------------------------------------------------
# 假 Chat 模型（langchain BaseChatModel 子类）：可跑通 chat / agent test / workflow run 图
# ---------------------------------------------------------------------------
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402


class _FakeChatModel(BaseChatModel):
    """bind_tools 返回自身；_agenerate 时经 run_manager 发射 token 流事件
    （langgraph stream_mode="messages" 依赖 on_chat_model_stream 回调）。"""

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="成功回复"))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        content = "成功回复"
        if run_manager is not None:
            for tok in content:
                await run_manager.on_llm_new_token(tok)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _fake_build_chat_llm(*args, **kwargs) -> _FakeChatModel:
    return _FakeChatModel()


@pytest.fixture
def fake_chat_llm(monkeypatch):
    """chat/agents 端点经 app.api.*.build_llm；workflow run 走 core.workflows.build_llm。"""
    monkeypatch.setattr("app.api.chat.build_llm", _fake_build_chat_llm)
    monkeypatch.setattr("app.api.agents.build_llm", _fake_build_chat_llm)
    monkeypatch.setattr("app.core.workflows.build_llm", _fake_build_chat_llm)
    return _fake_build_chat_llm


class _FakeToolCallingChatModel(_FakeChatModel):
    """首次调用返回一次工具调用（double(21)），之后返回固定答案 —— 覆盖 tool_call/tool_result 事件。"""

    def __init__(self, tool_name: str = "double", tool_args: dict | None = None,
                 answer: str = "最终答案 42"):
        super().__init__()
        self._pending_tool_call = 1
        self._tool_name = tool_name
        self._tool_args = {"x": 21} if tool_args is None else tool_args
        self._answer = answer

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def _reply(self) -> AIMessage:
        if self._pending_tool_call > 0:
            self._pending_tool_call -= 1
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": self._tool_name, "args": self._tool_args, "id": "call_fake_1"}
                ],
            )
        return AIMessage(content=self._answer)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._reply())])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self._reply()
        if run_manager is not None and msg.content:
            for tok in msg.content:
                await run_manager.on_llm_new_token(tok)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _fake_build_tool_llm(*args, **kwargs) -> _FakeToolCallingChatModel:
    return _FakeToolCallingChatModel()


@pytest.fixture
def fake_tool_llm(monkeypatch):
    """会先发起一次 double(21) 工具调用、再给最终答案的假模型。"""
    monkeypatch.setattr("app.api.chat.build_llm", _fake_build_tool_llm)
    monkeypatch.setattr("app.api.agents.build_llm", _fake_build_tool_llm)
    monkeypatch.setattr("app.core.workflows.build_llm", _fake_build_tool_llm)
    return _fake_build_tool_llm


# ---------------------------------------------------------------------------
# 常用构造 helper（供测试模块 import）
# ---------------------------------------------------------------------------
def make_provider(client, **kw):
    body = {
        "name": kw.pop("name", "测试供应商"),
        "provider_type": "custom",
        "base_url": "http://localhost:9999/v1",
        "api_key": "sk-test-1234567890",
        "model_name": "fake-model",
    }
    body.update(kw)
    resp = client.post("/api/providers", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def make_dataset(client, provider_id=None, **kw):
    body = {"name": kw.pop("name", "测试知识库"), "provider_id": provider_id}
    body.update(kw)
    resp = client.post("/api/datasets", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def upload_text_doc(client, dataset_id, content, name="a.txt", **kw):
    resp = client.post(
        f"/api/datasets/{dataset_id}/documents/upload",
        files={"file": (name, content.encode("utf-8"), "text/markdown")},
        **kw,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def create_text_doc(client, dataset_id, content, **kw):
    body = {"content": content}
    body.update(kw)
    resp = client.post(f"/api/datasets/{dataset_id}/documents/text", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def make_tool(client, **kw):
    body = {"name": kw.pop("name", "测试工具"), "tool_type": "builtin",
            "config_json": {"code": "def double(x: int) -> int:\n    return x * 2"}}
    body.update(kw)
    resp = client.post("/api/tools", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def make_agent(client, provider_id, **kw):
    body = {"name": kw.pop("name", "测试Agent"), "provider_id": provider_id}
    body.update(kw)
    resp = client.post("/api/agents", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()
