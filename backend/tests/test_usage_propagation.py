"""P1-5 子调用 token 计量：顶层 astream config 挂真实 UsageCallbackHandler，
断言子层 LLM 调用（plan_execute 的 planner/executor、workflow 的子 Agent）计入 handler.calls。

结论以本文件实测为准：若 handler.calls 数量等于模型 invoke 总数 → 已传播，无需修复；
若子层调用缺失 → 需要在 factory/workflows 透传 config。
"""
import asyncio
import logging

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from sqlmodel import Session

from conftest import _FakeToolCallingChatModel, make_agent, make_provider
from app.core.agents.factory import agent_config, agent_input, build_agent
from app.core.usage import COST_PER_MTOKEN, UsageCallbackHandler, _merge_pricing_json, cost_for
from app.core.workflows import _safe_tool_name, load_workflow_supervisor
from app.db import engine
from app.models import Workflow


class _RecordingChatModel(BaseChatModel):
    """记录每次 invoke 的假模型：统计调用次数，经 run_manager 发射 token 流。"""

    @property
    def _llm_type(self) -> str:
        return "fake-recording-chat"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def __init__(self):
        super().__init__()
        # BaseChatModel 是 pydantic 模型，普通赋值会被字段校验拦截，需绕过
        object.__setattr__(self, "invoke_count", 0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        object.__setattr__(self, "invoke_count", self.invoke_count + 1)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="成功回复"))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        object.__setattr__(self, "invoke_count", self.invoke_count + 1)
        content = "成功回复"
        if run_manager is not None:
            for tok in content:
                await run_manager.on_llm_new_token(tok)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _collect_calls(graph, graph_input, config) -> UsageCallbackHandler:
    """顶层 astream 挂真实 UsageCallbackHandler，跑完整图后返回 handler。"""
    handler = UsageCallbackHandler()

    async def run():
        async for _ns, _mode, _value in graph.astream(
            graph_input,
            {**config, "callbacks": [handler]},
            stream_mode=["messages", "updates"],
            subgraphs=True,
        ):
            pass

    asyncio.run(run())
    return handler


# ---------------------------------------------------------------------------
# plan_execute：planner / executor / replan / finalizer 均为子调用
# ---------------------------------------------------------------------------
def test_plan_execute_subcalls_counted_by_top_level_handler():
    """planner（结构化链）+ executor 的 LLM 调用都应计入顶层 handler.calls。"""
    model = _RecordingChatModel()
    graph = build_agent("plan_execute", model, [], "你是助手", max_iterations=10)
    handler = _collect_calls(graph, agent_input("plan_execute", "你好"), agent_config(10))
    assert model.invoke_count >= 2   # planner 一次 + executor 一次（假模型计划为空走单轮回答）
    # 子层调用已传播：handler 记录的调用数 == 模型实际 invoke 数
    assert len(handler.calls) == model.invoke_count
    assert all(c["error"] == "" for c in handler.calls)


# ---------------------------------------------------------------------------
# workflow：子 Agent（工具内 graph.ainvoke）调用
# ---------------------------------------------------------------------------
def test_workflow_sub_agent_calls_counted_by_top_level_handler(client, monkeypatch):
    """编排器工具调用子 Agent → 子 Agent 的 LLM 调用计入顶层 handler.calls。

    factory 按构建顺序出模型：先子 Agent（记录型），后编排器（先发一次工具调用）。
    """
    p = make_provider(client)
    sub = make_agent(client, p["id"], name="子专家")
    orch = make_agent(client, p["id"], name="编排者")
    wf_id = client.post(
        "/api/workflows",
        json={"name": "流程", "orchestrator_agent_id": orch["id"], "child_agent_ids": [sub["id"]]},
    ).json()["id"]

    sub_model = _RecordingChatModel()
    sup_model = _FakeToolCallingChatModel(
        tool_name=_safe_tool_name(sub["id"], "子专家"),
        tool_args={"task": "请计算 21*2 并返回结果"},
    )
    models = iter([sub_model, sup_model])

    def factory(*a, **k):
        return next(models)

    monkeypatch.setattr("app.core.workflows.build_llm", factory)

    with Session(engine) as session:
        wf = session.get(Workflow, wf_id)

        async def run_with_supervisor():
            handler = UsageCallbackHandler()
            async with load_workflow_supervisor(wf, session) as supervisor:
                async for _ns, _mode, _value in supervisor.astream(
                    {"messages": [("user", "请调用子专家完成任务")]},
                    {"recursion_limit": 50, "callbacks": [handler]},
                    stream_mode=["messages", "updates"],
                    subgraphs=True,
                ):
                    pass
            return handler

        handler = asyncio.run(run_with_supervisor())
    # 编排器 2 次（工具调用 + 最终回答）+ 子 Agent 1 次 = 3
    assert sup_model._pending_tool_call == 0   # 工具调用已发出并返回
    assert sub_model.invoke_count == 1
    assert len(handler.calls) == 3
    assert sum(1 for c in handler.calls if c["error"] == "") == 3


# ---------------------------------------------------------------------------
# P1-2 on_llm_end 直接提取 token：on_llm_end 收到的是 LLMResult（usage 在 message 上），
# 兼容 usage_metadata（标准键）与 additional_kwargs["usage"]（OpenAI 风格键）两种形态
# ---------------------------------------------------------------------------
def _run_on_llm_end(handler: UsageCallbackHandler, result: ChatResult) -> dict:
    handler.on_llm_start({}, [["hi"]], run_id="r1",
                         invocation_params={"model": "deepseek-chat"})
    handler.on_llm_end(result, run_id="r1")
    assert len(handler.calls) == 1
    return handler.calls[0]


def test_on_llm_end_captures_tokens_from_usage_metadata():
    """usage_metadata（langchain-core 标准键 input_tokens/output_tokens）→ calls 正确捕获。"""
    handler = UsageCallbackHandler()
    msg = AIMessage(
        content="hi",
        usage_metadata=UsageMetadata(input_tokens=123, output_tokens=45, total_tokens=168),
    )
    call = _run_on_llm_end(handler, ChatResult(generations=[ChatGeneration(message=msg)]))
    assert call["prompt_tokens"] == 123
    assert call["completion_tokens"] == 45
    assert call["model"] == "deepseek-chat"
    assert call["error"] == ""


def test_on_llm_end_captures_tokens_from_additional_kwargs_usage():
    """additional_kwargs["usage"]（OpenAI 风格 prompt_tokens/completion_tokens）→ 正确捕获。"""
    handler = UsageCallbackHandler()
    msg = AIMessage(
        content="hi",
        additional_kwargs={"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
    )
    call = _run_on_llm_end(handler, ChatResult(generations=[ChatGeneration(message=msg)]))
    assert call["prompt_tokens"] == 10
    assert call["completion_tokens"] == 5


def test_on_llm_end_usage_metadata_dict_keys_compatible():
    """usage_metadata 以 dict 形态出现且用 OpenAI 风格键 → 仍正确捕获（键名双兼容）。

    AIMessage 构造器会对 usage_metadata 做 pydantic 校验，这里用 model_construct
    模拟个别集成直接塞原始 dict 的场景。
    """
    handler = UsageCallbackHandler()
    msg = AIMessage.model_construct(
        content="hi", usage_metadata={"prompt_tokens": 7, "completion_tokens": 3}
    )
    call = _run_on_llm_end(handler, ChatResult(generations=[ChatGeneration(message=msg)]))
    assert call["prompt_tokens"] == 7
    assert call["completion_tokens"] == 3


def test_on_llm_end_aggregates_multiple_generations():
    """多条 generation 各自带 usage → 汇总，不丢任一来源。"""
    handler = UsageCallbackHandler()
    msgs = [
        AIMessage(content="a", usage_metadata=UsageMetadata(input_tokens=100, output_tokens=20, total_tokens=120)),
        AIMessage(content="b", additional_kwargs={"usage": {"prompt_tokens": 30, "completion_tokens": 10}}),
    ]
    result = ChatResult(generations=[ChatGeneration(message=m) for m in msgs])
    call = _run_on_llm_end(handler, result)
    assert call["prompt_tokens"] == 130
    assert call["completion_tokens"] == 30


def test_on_llm_end_llm_output_token_usage_fallback():
    """消息无 usage 时兜底 llm_output.token_usage（原始 OpenAI usage dict）。"""
    handler = UsageCallbackHandler()
    msg = AIMessage(content="hi")
    result = ChatResult(
        generations=[ChatGeneration(message=msg)],
        llm_output={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}},
    )
    call = _run_on_llm_end(handler, result)
    assert call["prompt_tokens"] == 7
    assert call["completion_tokens"] == 3


def test_on_llm_end_nested_llm_result_shape():
    """真实回调形态：LLMResult.generations 是嵌套 list[list[ChatGeneration]]
    （agenerate 按 run 再包一层）→ 必须逐层展开，token 仍正确捕获。"""
    handler = UsageCallbackHandler()
    msg = AIMessage(
        content="hi",
        usage_metadata=UsageMetadata(input_tokens=200, output_tokens=80, total_tokens=280),
    )
    llm_result = LLMResult(
        generations=[[ChatGeneration(message=msg)]],
        llm_output={"model_name": "deepseek-chat"},
    )
    handler.on_llm_start({}, [["hi"]], run_id="r1",
                         invocation_params={"model": "deepseek-chat"})
    handler.on_llm_end(llm_result, run_id="r1")
    assert len(handler.calls) == 1
    call = handler.calls[0]
    assert call["prompt_tokens"] == 200
    assert call["completion_tokens"] == 80


def test_on_llm_end_without_usage_yields_zero_tokens():
    """无 usage 信息的消息 → 0 token 记录，不抛错。"""
    handler = UsageCallbackHandler()
    msg = AIMessage(content="hi")
    call = _run_on_llm_end(handler, ChatResult(generations=[ChatGeneration(message=msg)]))
    assert call["prompt_tokens"] == 0
    assert call["completion_tokens"] == 0


# ---------------------------------------------------------------------------
# P2 COST_PRICING_JSON 校验：非法项忽略 + warning，合法项生效，cost_for 不抛错
# ---------------------------------------------------------------------------
@pytest.fixture()
def _restore_pricing():
    saved = dict(COST_PER_MTOKEN)
    yield
    COST_PER_MTOKEN.clear()
    COST_PER_MTOKEN.update(saved)


def test_pricing_json_bad_values_ignored_valid_merge(caplog, _restore_pricing):
    """字符串价格/负数被忽略 + warning；合法项正常合并覆盖；cost_for 不抛错。"""
    COST_PER_MTOKEN["p2-custom"] = {"input": 1.0, "output": 2.0}
    with caplog.at_level(logging.WARNING, logger="app.core.usage"):
        _merge_pricing_json(
            '{"p2-custom": {"input": "abc", "output": -5}, "p2-extra": {"input": 0.5, "output": 3}}'
        )
    # 非法项被忽略：p2-custom 价格保持原值
    assert COST_PER_MTOKEN["p2-custom"] == {"input": 1.0, "output": 2.0}
    # 合法项生效
    assert COST_PER_MTOKEN["p2-extra"] == {"input": 0.5, "output": 3}
    # cost_for 按合法项计算，不抛错
    assert cost_for("p2-extra", 1_000_000, 1_000_000) == pytest.approx(3.5)
    assert cost_for("p2-custom", 0, 0) == 0.0
    warnings = [r.message for r in caplog.records]
    assert any("p2-custom].input 非法" in str(m) for m in warnings)
    assert any("p2-custom].output 为负数" in str(m) for m in warnings)


def test_pricing_json_partial_keys_optional(caplog, _restore_pricing):
    """input/output 键可选：只给 input 时 output 沿用内置/既有值。"""
    COST_PER_MTOKEN["p2-partial"] = {"input": 9.0, "output": 9.0}
    with caplog.at_level(logging.WARNING, logger="app.core.usage"):
        _merge_pricing_json('{"p2-partial": {"input": 0.1}}')
    assert COST_PER_MTOKEN["p2-partial"] == {"input": 0.1, "output": 9.0}
    assert cost_for("p2-partial", 2_000_000, 0) == pytest.approx(0.2)


def test_pricing_json_non_dict_ignored_with_warning(caplog, _restore_pricing):
    """整体非对象（数组/标量）→ 忽略 + warning，不改变现有定价。"""
    before = dict(COST_PER_MTOKEN)
    with caplog.at_level(logging.WARNING, logger="app.core.usage"):
        _merge_pricing_json("[1, 2, 3]")
    assert COST_PER_MTOKEN == before
    assert any("应为 JSON 对象" in r.message for r in caplog.records)


def test_pricing_json_model_value_not_object_ignored(caplog, _restore_pricing):
    """模型价格为非对象（如字符串）→ 忽略该模型 + warning。"""
    with caplog.at_level(logging.WARNING, logger="app.core.usage"):
        _merge_pricing_json('{"p2-str": "1.5"}')
    assert "p2-str" not in COST_PER_MTOKEN
    assert any("p2-str] 应为对象" in r.message for r in caplog.records)


def test_pricing_json_invalid_json_ignored(caplog, _restore_pricing):
    """整体 JSON 无法解析 → 忽略 + error（沿用既有行为）。"""
    before = dict(COST_PER_MTOKEN)
    with caplog.at_level(logging.ERROR, logger="app.core.usage"):
        _merge_pricing_json("{broken")
    assert COST_PER_MTOKEN == before
