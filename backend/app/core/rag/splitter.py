"""中文感知递归切分器（字符计数，RecursiveCharacterTextSplitter 等价实现，纯同步无外部依赖）。"""
import re
from collections import deque

DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if not 50 <= chunk_size <= 4000:
        raise ValueError(f"chunk_size 必须在 50~4000 之间，收到 {chunk_size}")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(f"chunk_overlap 必须小于 chunk_size（0 <= overlap < {chunk_size}），收到 {chunk_overlap}")


def _split_with_regex(text: str, separator: str, keep_separator: bool = True) -> list[str]:
    """按分隔符切分；keep_separator=True 时标点随前片段保留。"""
    if not separator:
        return [c for c in text if c]
    if keep_separator:
        parts = re.split(f"({re.escape(separator)})", text)
        # 捕获组使 parts 恒为 [前文, sep, 文, sep, ...]（奇数个）；偶数长度分支不存在，已删除
        splits = [parts[i] + parts[i + 1] for i in range(1, len(parts), 2)]
        splits = [parts[0]] + splits
    else:
        splits = re.split(separator, text)
    return [s for s in splits if s]


def _merge_splits(
    splits: list[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """把短片段合并进 chunk_size 上限的块；超限时从头弹出直到满足 overlap。

    current 用 deque：左侧弹出 O(1)，避免逐字复制列表的 O(n²)。
    """
    separator_len = len(separator)
    docs: list[str] = []
    current: deque[str] = deque()
    total = 0
    for piece in splits:
        piece_len = len(piece)
        if total + piece_len + (separator_len if current else 0) > chunk_size:
            if current:
                docs.append(separator.join(current))
                while total > chunk_overlap or (
                    total + piece_len + (separator_len if current else 0) > chunk_size
                    and total > 0
                ):
                    total -= len(current[0]) + (separator_len if len(current) > 1 else 0)
                    current.popleft()
        current.append(piece)
        total += piece_len + (separator_len if len(current) > 1 else 0)
    if current:
        docs.append(separator.join(current))
    return docs


def _split_recursive(
    text: str,
    separators: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    # 选择文本中最早出现的分隔符作为本级切分点，剩余分隔符留给递归
    separator = separators[-1]
    new_separators: list[str] = []
    for i, s in enumerate(separators):
        if s == "":
            separator = s
            break
        if s in text:
            separator = s
            new_separators = separators[i + 1:]
            break
    splits = _split_with_regex(text, separator, keep_separator=True)

    final: list[str] = []
    good: list[str] = []
    for s in splits:
        if len(s) < chunk_size:
            good.append(s)
        else:
            if good:
                final.extend(_merge_splits(good, "", chunk_size, chunk_overlap))
                good = []
            if not new_separators:
                final.append(s)
            else:
                final.extend(_split_recursive(s, new_separators, chunk_size, chunk_overlap))
    if good:
        final.extend(_merge_splits(good, "", chunk_size, chunk_overlap))
    return final


def split_text(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 60,
    separators: list[str] | None = None,
) -> list[str]:
    """递归切分文本为 chunk 列表（字符计数）。

    默认 separators ["\\n\\n", "\\n", "。", "！", "？", "；", "，", "、", " ", ""]，
    keep_separator=True（句末标点随 chunk 保留）。返回不含纯空白 chunk。
    """
    chunk_size = int(chunk_size)
    chunk_overlap = int(chunk_overlap)
    _validate(chunk_size, chunk_overlap)
    if separators is None:
        separators = DEFAULT_SEPARATORS
    else:
        separators = list(separators)
        if not separators or separators[-1] != "":
            separators.append("")   # 兜底按字符切分
    if not text:
        return []
    return [c for c in _split_recursive(text, separators, chunk_size, chunk_overlap) if c.strip()]
