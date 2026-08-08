import inspect
import json
import math
import random
import re
import time
from datetime import datetime

from fastmcp.tools import Tool as FastMcpTool
from langchain_core.tools import BaseTool, StructuredTool

BUILTIN_WHITELIST = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hash": hash,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

BUILTIN_EXCEPTIONS = {
    "ArithmeticError": ArithmeticError,
    "AttributeError": AttributeError,
    "EOFError": EOFError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "LookupError": LookupError,
    "MemoryError": MemoryError,
    "NameError": NameError,
    "NotImplementedError": NotImplementedError,
    "OSError": OSError,
    "OverflowError": OverflowError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "SyntaxError": SyntaxError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

# 尽力而为的隔离：显式覆盖 __builtins__ 白名单，屏蔽 __import__/open/eval 等逃逸路径；
# 注意 exec 无法防御纯语言层逃逸（如 __subclasses__），仅适用受信任内网。
BUILTIN_SANDBOX = {
    "math": math,
    "json": json,
    "random": random,
    "re": re,
    "time": time,
    "datetime": datetime,
    **BUILTIN_WHITELIST,
    **BUILTIN_EXCEPTIONS,
}


def _extract_function(code: str):
    namespace: dict = dict(BUILTIN_SANDBOX)
    namespace["__builtins__"] = dict({**BUILTIN_WHITELIST, **BUILTIN_EXCEPTIONS})
    try:
        compiled = compile(code, "<builtin_tool>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"代码语法错误: {exc}") from exc
    exec(compiled, namespace)
    functions = [v for v in namespace.values() if inspect.isfunction(v)]
    if not functions:
        raise ValueError("代码中未定义任何函数")
    return functions[-1]   # 约定：取最后定义的函数


def builtin_to_tool(code: str) -> BaseTool:
    fn = _extract_function(code)
    ftool = FastMcpTool.from_function(fn)        # fastmcp 解析校验（name/description/schema）
    return StructuredTool.from_function(
        func=fn,
        name=ftool.name,
        description=ftool.description or "builtin tool",
        args_schema=ftool.parameters,            # fastmcp 生成的 pydantic 模型
    )