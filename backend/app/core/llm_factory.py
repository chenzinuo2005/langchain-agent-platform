import json
from functools import lru_cache

from langchain_openai import ChatOpenAI


def normalize_base_url(url: str) -> str:
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


@lru_cache(maxsize=128)
def _build_llm_cached(
    base_url: str,
    api_key: str,
    model_name: str,
    temperature: float,
    timeout: float,
    max_retries: int,
    reasoning_effort: str,
    extra_kwargs_json: str,
) -> ChatOpenAI:
    kwargs: dict = {}
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    extra = json.loads(extra_kwargs_json or "{}")
    if extra:
        kwargs["extra_body"] = extra
    return ChatOpenAI(
        base_url=normalize_base_url(base_url),
        api_key=api_key,
        model=model_name,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        **kwargs,
    )


def build_llm(
    base_url: str,
    api_key: str,
    model_name: str,
    temperature: float = 0.7,
    timeout: float = 120.0,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
    extra_llm_kwargs: dict | None = None,
) -> ChatOpenAI:
    """按 (base_url, api_key, model, temperature, reasoning_effort, extra_kwargs) 复用 LLM 实例。

    reasoning_effort: none|minimal|low|medium|high|xhigh，None 不传（模型默认，兼容性最好）。
    extra_llm_kwargs: 透传供应商特定请求体参数（如 {"thinking": {"type": "enabled",
                      "budget_tokens": 16000}}），通过 extra_body 注入请求体。
    """
    return _build_llm_cached(
        base_url,
        api_key,
        model_name,
        temperature,
        timeout,
        max_retries,
        reasoning_effort or "",
        json.dumps(extra_llm_kwargs or {}, ensure_ascii=False, sort_keys=True),
    )


def resolve_reasoning(provider, agent=None) -> dict:
    """从 Provider（及可选的 Agent 覆盖）读取推理参数，供 build_llm 展开。"""
    effort = getattr(agent, "reasoning_effort", None) or getattr(provider, "reasoning_effort", None)
    extra = json.loads(getattr(provider, "extra_llm_kwargs", "{}") or "{}") or None
    return {"reasoning_effort": effort, "extra_llm_kwargs": extra}
