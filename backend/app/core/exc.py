def first_exception(exc: Exception) -> Exception:
    """递归解包 BaseExceptionGroup，返回第一个叶子异常（真实根因）。"""
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0] if exc.exceptions else exc
    return exc


def exc_message(exc: Exception) -> str:
    return str(first_exception(exc))
