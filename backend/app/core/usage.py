"""LLM 用量埋点回调 + 成本定价（每百万 token 美元，按模型前缀最长匹配）。"""
import json
import logging
import os
import time

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)

# 按模型前缀匹配的定价表（每百万 token 美元）；COST_PRICING_JSON 环境变量可合并覆盖
COST_PER_MTOKEN: dict[str, dict[str, float]] = {
    "deepseek-chat": {"input": 0.27, "output": 1.1},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
    "gpt-4o": {"input": 2.5, "output": 10},
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "text-embedding-3-small": {"input": 0.02, "output": 0.02},
    "text-embedding-3-large": {"input": 0.13, "output": 0.13},
    "bge-m3": {"input": 0.0, "output": 0.0},
}


def _merge_pricing_json(env_value: str | None) -> None:
    """把 COST_PRICING_JSON 内容合并进定价表，逐项校验合法性。

    - 整体非对象（JSON 数组/标量）→ 忽略 + warning；
    - 每个模型的 input/output 必须是 int/float 且 ≥0，非法项忽略 + warning，
      合法项照常覆盖合并（input/output 键可选）。
    """
    if not env_value:
        return
    try:
        parsed = json.loads(env_value)
    except Exception:
        logger.error("COST_PRICING_JSON 解析失败，忽略覆盖", exc_info=True)
        return
    if not isinstance(parsed, dict):
        logger.warning("COST_PRICING_JSON 应为 JSON 对象，忽略覆盖")
        return
    for key, prices in parsed.items():
        if not isinstance(prices, dict):
            logger.warning("COST_PRICING_JSON[%s] 应为对象，已忽略该模型", key)
            continue
        cleaned: dict[str, float] = {}
        for price_key in ("input", "output"):
            value = prices.get(price_key)
            if value is None:
                continue   # 键可选
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                logger.warning("COST_PRICING_JSON[%s].%s 非法（非数字），已忽略: %r", key, price_key, value)
                continue
            if value < 0:
                logger.warning("COST_PRICING_JSON[%s].%s 为负数，已忽略: %r", key, price_key, value)
                continue
            cleaned[price_key] = value
        if cleaned:
            COST_PER_MTOKEN[key] = {**COST_PER_MTOKEN.get(key, {}), **cleaned}


_merge_pricing_json(os.environ.get("COST_PRICING_JSON"))


def cost_for(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """按模型前缀最长匹配取价计算成本（美元）；未匹配返回 0.0。"""
    best_entry: dict[str, float] | None = None
    best_len = -1
    for prefix, prices in COST_PER_MTOKEN.items():
        if model and model.startswith(prefix) and len(prefix) > best_len:
            best_entry = prices
            best_len = len(prefix)
    if best_entry is None:
        return 0.0
    return (
        prompt_tokens * best_entry.get("input", 0)
        + completion_tokens * best_entry.get("output", 0)
    ) / 1_000_000


def _tokens_from_usage_metadata(um) -> tuple[int, int]:
    """从 usage_metadata（langchain-core UsageMetadata 模型或 dict）提取 (input, output)。

    键名双兼容：标准键 input_tokens/output_tokens 与 OpenAI 风格 prompt_tokens/completion_tokens。
    """
    if um is None:
        return 0, 0
    if isinstance(um, dict):
        inp = um.get("input_tokens", um.get("prompt_tokens"))
        out = um.get("output_tokens", um.get("completion_tokens"))
    else:
        inp = getattr(um, "input_tokens", None) or getattr(um, "prompt_tokens", None)
        out = getattr(um, "output_tokens", None) or getattr(um, "completion_tokens", None)
    return int(inp or 0), int(out or 0)


def _tokens_from_message(msg) -> tuple[int, int]:
    """从单条消息提取 (input, output)：优先 usage_metadata，兜底 additional_kwargs["usage"]。"""
    if msg is None:
        return 0, 0
    inp, out = _tokens_from_usage_metadata(getattr(msg, "usage_metadata", None))
    if inp or out:
        return inp, out
    raw_usage = (getattr(msg, "additional_kwargs", None) or {}).get("usage")
    if isinstance(raw_usage, dict):
        inp = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
        out = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
        return int(inp or 0), int(out or 0)
    return 0, 0


class UsageCallbackHandler(BaseCallbackHandler):
    """收集每次 LLM 调用的用量与耗时；全部 try/except 兜底，异常不上抛影响主流程。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._starts: dict[str, tuple[str, float]] = {}   # run_id -> (model, start_time)

    def _model_from(self, serialized, kwargs) -> str:
        ip = kwargs.get("invocation_params") or {}
        model = ip.get("model") or ip.get("model_name") or ""
        if not model:
            model = (kwargs.get("metadata") or {}).get("ls_model_name") or ""
        if not model:
            model = (serialized or {}).get("name") or ""
        return str(model)

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        try:
            run_id = str(kwargs.get("run_id") or "")
            self._starts[run_id] = (self._model_from(serialized, kwargs), time.monotonic())
        except Exception:
            logger.warning("on_llm_start 埋点失败", exc_info=True)

    def on_llm_end(self, response, **kwargs) -> None:
        try:
            run_id = str(kwargs.get("run_id") or "")
            start = self._starts.pop(run_id, None)
            model = start[0] if start else self._model_from({}, kwargs)
            # langchain-core 1.5 的 on_llm_end 收到 LLMResult：usage 挂在各条 generation 的
            # message 上（langchain-openai 1.4.x 由 _create_chat_result 把 openai SDK 响应
            # 的 usage 写入 message.usage_metadata；部分 provider 则放在
            # message.additional_kwargs["usage"]）。LLMResult 自身没有 usage_metadata 属性，
            # 且 generations 是嵌套 list[list[ChatGeneration]]（agenerate 按 run 再包一层），
            # 必须逐层展开提取（P1-2 修复点）。
            prompt_tokens = 0
            completion_tokens = 0
            generations = getattr(response, "generations", None)
            if generations:
                for item in generations:
                    for gen in (item if isinstance(item, (list, tuple)) else (item,)):
                        p, c = _tokens_from_message(getattr(gen, "message", None))
                        prompt_tokens += p
                        completion_tokens += c
            else:
                # 兜底：个别集成直接把单条消息传给 on_llm_end
                prompt_tokens, completion_tokens = _tokens_from_message(response)
            if not (prompt_tokens or completion_tokens):
                # 兜底：llm_output.token_usage（原始 OpenAI usage dict）
                llm_output = getattr(response, "llm_output", None) or {}
                token_usage = llm_output.get("token_usage")
                if isinstance(token_usage, dict):
                    prompt_tokens = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
                    completion_tokens = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
            latency_ms = int((time.monotonic() - start[1]) * 1000) if start else 0
            self.calls.append({
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
                "error": "",
            })
        except Exception:
            logger.warning("on_llm_end 埋点失败", exc_info=True)

    def on_llm_error(self, error, **kwargs) -> None:
        try:
            run_id = str(kwargs.get("run_id") or "")
            start = self._starts.pop(run_id, None)
            model = start[0] if start else ""
            latency_ms = int((time.monotonic() - start[1]) * 1000) if start else 0
            self.calls.append({
                "model": model,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": latency_ms,
                "error": str(error)[:500],
            })
        except Exception:
            logger.warning("on_llm_error 埋点失败", exc_info=True)


def build_usage_handler() -> UsageCallbackHandler:
    """便捷工厂：每个请求一个独立 handler，SSE 结束后读取 calls 落库。"""
    return UsageCallbackHandler()
