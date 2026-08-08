"""jieba 关键词提取、倒排写入与 BM25 打分。"""
import math
import re
from collections import Counter

import jieba
from sqlalchemy import text
from sqlmodel import Session

from ...models import DocumentSegment

# 内置常用中文/英文停用词小表
STOPWORDS = {
    # 中文
    "的", "了", "是", "在", "我", "有", "就", "不", "人", "都", "一", "一个", "上", "也",
    "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
    "他", "她", "它", "我们", "你们", "他们", "这个", "那个", "这些", "那些", "什么", "怎么",
    "为什么", "因为", "所以", "但是", "如果", "虽然", "而且", "或者", "然后", "还是", "已经",
    "可以", "现在", "有些", "不是", "只是", "就是", "可是", "之后", "之前", "方面", "进行",
    "通过", "对于", "关于", "根据", "随着", "由于", "其中", "分别", "并且", "以及", "因而",
    "从而", "例如", "比如", "包括", "等", "及", "与", "之", "于", "而", "且", "若", "如",
    "其他", "这么", "那么", "一样", "起来", "出来", "下来",
    "里面", "时候", "地方", "东西", "事情", "问题", "时间", "今天", "明天", "昨天", "现在",
    # 英文
    "a", "an", "the", "of", "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "to", "in", "on", "for", "with", "by", "from", "at", "as", "it", "its", "this", "that",
    "these", "those", "we", "you", "they", "he", "she", "him", "her", "his", "their", "our",
    "your", "not", "no", "do", "does", "did", "can", "could", "will", "would", "should",
    "may", "might", "must", "have", "has", "had", "what", "which", "who", "whom", "when",
    "where", "why", "how", "i", "me", "my", "all", "any", "each", "few", "more", "most",
    "other", "some", "such", "only", "own", "same", "so", "than", "too", "very", "just",
    "about", "into", "over", "under", "out", "up", "down", "off", "above", "below", "then",
    "once", "here", "there", "s", "t", "don", "now", "ll", "re", "ve", "about",
}

_WORD_RE = re.compile(r"[0-9a-z\u4e00-\u9fff]")


def extract_keywords_with_freq(text: str, top_k: int = 10) -> list[tuple[str, int]]:
    """jieba.cut_for_search + 停用词过滤 + lower + 长度过滤（>=2 字符），
    返回 [(词, 段内频次)]，按频次降序、首现顺序稳定，限 top_k。"""
    freq: Counter = Counter()
    order: dict[str, int] = {}
    for word in jieba.cut_for_search(text or ""):
        word = word.strip().lower()
        if len(word) < 2 or word in STOPWORDS or not _WORD_RE.search(word):
            continue
        if word not in order:
            order[word] = len(order)
        freq[word] += 1
    ranked = sorted(freq, key=lambda w: (-freq[w], order[w]))[:top_k]
    return [(w, freq[w]) for w in ranked]


def extract_keywords(text: str, top_k: int = 10) -> list[str]:
    """去重词表（供查询用），按频次降序返回。"""
    return [w for w, _ in extract_keywords_with_freq(text, top_k)]


def index_segment_keywords(
    session: Session,
    segment: DocumentSegment,
    dataset_id: int,
    document_id: int,
) -> None:
    """写 KeywordIndex 倒排（tf=段内真实频次，UNIQUE 冲突自动跳过）。"""
    counts = extract_keywords_with_freq(segment.content, top_k=10)
    if not counts:
        return
    session.execute(
        text(
            "INSERT OR IGNORE INTO keywordindex "
            "(dataset_id, document_id, segment_id, keyword, tf) "
            "VALUES (:dataset_id, :document_id, :segment_id, :keyword, :tf)"
        ),
        [
            {
                "dataset_id": dataset_id,
                "document_id": document_id,
                "segment_id": segment.id,
                "keyword": kw,
                "tf": tf,
            }
            for kw, tf in counts
        ],
    )


def bm25_score(query_keywords: list[str], hits: list[dict]) -> dict[int, float]:
    """命中集内 BM25 打分。

    hits: [{"segment_id": int, "keywords": {kw: tf}, "token_count": int}]，
    idf = ln((N - n + 0.5)/(n + 0.5)) + 1，k1=1.5, b=0.75，段长用 token_count 近似。
    返回 {segment_id: score}（score > 0 的段）。
    """
    if not hits:
        return {}
    total = len(hits)
    avg_len = sum(h["token_count"] for h in hits) / total or 1.0
    doc_freq: dict[str, int] = {}
    for h in hits:
        for kw in h["keywords"]:
            doc_freq[kw] = doc_freq.get(kw, 0) + 1
    k1, b = 1.5, 0.75
    scores: dict[int, float] = {}
    for h in hits:
        sid = h["segment_id"]
        dl = h["token_count"]
        s = 0.0
        for kw in query_keywords:
            tf = h["keywords"].get(kw, 0)
            if not tf:
                continue
            n = doc_freq.get(kw, 0)
            idf = max(0.5, math.log((total - n + 0.5) / (n + 0.5)) + 1.0)   # 下限 0.5，避免小命中集全命中时零贡献
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_len))
        if s > 0:
            scores[sid] = s
    return scores
