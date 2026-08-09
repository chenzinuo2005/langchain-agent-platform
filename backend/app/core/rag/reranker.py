"""本地 BGE reranker（FlagReranker 惰性单例，模型目录/默认模型可环境变量覆盖）。"""
import logging
import os
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

# 默认模型目录：backend 包根(backend/app)下 data/reranker；RERANKER_MODEL_DIR 可覆盖
RERANKER_MODEL_DIR = Path(
    os.environ.get("RERANKER_MODEL_DIR")
    or (Path(__file__).resolve().parents[2] / "data" / "reranker")
)

DEFAULT_RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "bge-reranker-v2-m3")


@lru_cache(maxsize=8)
def get_reranker(model: str):
    """按模型名进程内单例（FlagReranker，CPU fp32）；模型缺失/加载失败抛 ValueError（中文）。"""
    model_dir = RERANKER_MODEL_DIR / model
    if not model_dir.is_dir():
        raise ValueError(
            f"reranker 模型不存在: {model_dir}，请先用 huggingface-cli 下载到该目录"
        )
    try:
        from FlagEmbedding import FlagReranker

        return FlagReranker(str(model_dir), use_fp16=False)
    except Exception as exc:
        raise ValueError(f"reranker 模型加载失败: {model} - {exc}") from exc


def rerank(query: str, items: list[dict], top_n: int = 30, keep: int = 5,
           model: str | None = None) -> list[dict]:
    """对前 top_n 条 (query, content) 打分，score 替换为 rerank 分，降序取 keep 条。

    保留原 item 其余字段，source 追加 "+rerank"；空 items 返回 []；
    model 缺省/空串用 DEFAULT_RERANKER_MODEL；
    get_reranker 抛异常由上层调用方负责降级（本函数不 catch）。
    """
    if not items:
        return []
    top = items[:top_n]
    pairs = [(query, str(item.get("content") or "")) for item in top]
    scores = get_reranker(model or DEFAULT_RERANKER_MODEL).compute_score(pairs, normalize=True)
    # FlagReranker 单条返回 float，多条返回 list
    scores = [scores] if isinstance(scores, float) else list(scores)
    if len(scores) != len(top):
        logger.warning("rerank 打分条数不一致: %s != %s，按 0 分兜底", len(scores), len(top))
        scores = [0.0] * len(top)
    results = []
    for item, score in zip(top, scores):
        results.append({
            **item,
            "score": float(score),
            "source": f"{item.get('source', '')}+rerank",
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:keep]
