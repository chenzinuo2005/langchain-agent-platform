"""向数据库写入常见内置工具与常用 MCP 服务器（幂等：按名称去重）。

用法（项目根目录）:
    uv run --project backend python backend/scripts/seed_tools.py
    或指定数据库路径: uv run --project backend python backend/scripts/seed_tools.py data/agent_platform.db
"""
import json
import sys
from pathlib import Path

from sqlmodel import SQLModel, Session, create_engine, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import Tool  # noqa: E402

# 内置工具代码运行在 BUILTIN_SANDBOX 中（无 __import__/eval），
# 只能使用已注入的 math/json/random/re/time/datetime 与白名单内建函数，
# 禁止写 import 语句。函数 docstring 会作为 LLM 看到的工具描述。
BUILTIN_TOOLS = [
    {
        "name": "calculate",
        "description": "计算器：安全计算数学表达式，支持 + - * / % 括号与负号。例: calculate('(3+5)*2-4/2') → 14.0",
        "config_json": {
            "code": '''def calculate(expression: str) -> float:
    """计算器：安全计算数学表达式，支持 + - * / % 括号与负号。例: (3+5)*2-4/2 → 14.0"""
    tokens = []
    num = ""
    for ch in expression:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            if num:
                tokens.append(float(num))
                num = ""
            if ch in "+-*/%()":
                tokens.append(ch)
    if num:
        tokens.append(float(num))
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        t = tokens[pos[0]]
        pos[0] += 1
        return t

    def factor():
        t = peek()
        if t == "-":
            take()
            return -factor()
        if t == "(":
            take()
            v = expr()
            take()
            return v
        if isinstance(t, float):
            return take()
        raise ValueError("表达式无效")

    def term():
        v = factor()
        while True:
            t = peek()
            if t == "*":
                take()
                v = v * factor()
            elif t == "/":
                take()
                d = factor()
                if d == 0:
                    raise ValueError("不能除以零")
                v = v / d
            elif t == "%":
                take()
                m = factor()
                if m == 0:
                    raise ValueError("不能对零取模")
                v = v % m
            else:
                break
        return v

    def expr():
        v = term()
        while True:
            t = peek()
            if t == "+":
                take()
                v = v + term()
            elif t == "-":
                take()
                v = v - term()
            else:
                break
        return v

    if not tokens:
        raise ValueError("表达式为空")
    result = expr()
    if pos[0] != len(tokens):
        raise ValueError("表达式无效")
    return result'''
        },
    },
    {
        "name": "get_current_time",
        "description": "当前时间：返回指定时区偏移（小时）下的当前日期时间字符串，默认 UTC+0，中国标准时间传 8",
        "config_json": {
            "code": '''def get_current_time(timezone_offset: int = 8) -> str:
    """当前时间：返回指定时区偏移（小时）下的当前日期时间字符串，默认中国标准时间 UTC+8"""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + timezone_offset * 3600))'''
        },
    },
    {
        "name": "date_math",
        "description": "日期加减：在 YYYY-MM-DD 日期上加减天数，返回新日期。例: date_math('2026-08-07', 3) → 2026-08-10",
        "config_json": {
            "code": '''def date_math(base_date: str, days: int) -> str:
    """日期加减：在 YYYY-MM-DD 日期上加减天数，返回新日期。例: date_math('2026-08-07', 3) → 2026-08-10"""
    y, m, d = [int(x) for x in base_date.split("-")]
    result = datetime.fromordinal(datetime(y, m, d).toordinal() + days)
    return "%04d-%02d-%02d" % (result.year, result.month, result.day)'''
        },
    },
    {
        "name": "time_diff",
        "description": "时间差：计算两个 'YYYY-MM-DD HH:MM:SS' 时间之间相差的秒数（end - start）",
        "config_json": {
            "code": '''def time_diff(start: str, end: str) -> float:
    """时间差：计算两个 YYYY-MM-DD HH:MM:SS 时间之间相差的秒数（end - start）"""
    def parse(s):
        date_part, time_part = s.split(" ")
        y, mo, d = [int(x) for x in date_part.split("-")]
        h, mi, sec = [int(x) for x in time_part.split(":")]
        return datetime(y, mo, d, h, mi, sec)
    return (parse(end) - parse(start)).total_seconds()'''
        },
    },
    {
        "name": "word_count",
        "description": "文本统计：统计文本的中英文单词数、字符数、行数与词频 Top10",
        "config_json": {
            "code": '''def word_count(text: str) -> dict:
    """文本统计：统计文本的中英文单词数、字符数、行数与词频 Top10"""
    words = re.findall(r"[\\w\\u4e00-\\u9fff]+", text)
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    top = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:10]
    return {"words": len(words), "chars": len(text), "lines": len(text.splitlines()), "top_words": dict(top)}'''
        },
    },
    {
        "name": "extract_numbers",
        "description": "数字提取：从文本中提取所有数字（含小数与负数），返回浮点数列表",
        "config_json": {
            "code": '''def extract_numbers(text: str) -> list:
    """数字提取：从文本中提取所有数字（含小数与负数），返回浮点数列表"""
    return [float(x) for x in re.findall(r"-?\\d+(?:\\.\\d+)?", text)]'''
        },
    },
    {
        "name": "regex_extract",
        "description": "正则提取：用正则表达式 pattern 从 text 中提取所有匹配内容，group=0 为整体匹配",
        "config_json": {
            "code": '''def regex_extract(text: str, pattern: str, group: int = 0) -> list:
    """正则提取：用 pattern 从 text 中提取所有匹配，group=0 为整体匹配"""
    out = []
    for m in re.finditer(pattern, text):
        try:
            out.append(m.group(group))
        except IndexError:
            out.append(None)
    return out'''
        },
    },
    {
        "name": "list_stats",
        "description": "列表统计：计算数字列表的总和、平均、最大、最小、中位数与个数",
        "config_json": {
            "code": '''def list_stats(numbers: list) -> dict:
    """列表统计：计算数字列表的总和、平均、最大、最小、中位数与个数"""
    if not numbers:
        return {"error": "空列表"}
    n = sorted(numbers)
    mid = len(n) // 2
    if len(n) % 2 == 1:
        median = n[mid]
    else:
        median = (n[mid - 1] + n[mid]) / 2
    return {"sum": sum(n), "avg": sum(n) / len(n), "max": max(n), "min": min(n), "median": median, "count": len(n)}'''
        },
    },
    {
        "name": "unique_and_sort",
        "description": "去重排序：对列表去重并排序，reverse=True 时降序。例: unique_and_sort([3, 1, 3, 2]) → [1, 2, 3]",
        "config_json": {
            "code": '''def unique_and_sort(items: list, reverse: bool = False) -> list:
    """去重排序：对列表去重并排序，reverse=True 时降序"""
    return sorted(set(items), reverse=reverse)'''
        },
    },
    {
        "name": "json_pretty",
        "description": "JSON 美化：解析 JSON 字符串并格式化输出，解析失败时返回错误信息",
        "config_json": {
            "code": '''def json_pretty(data: str, indent: int = 2) -> str:
    """JSON 美化：解析 JSON 字符串并格式化输出，解析失败时返回错误信息"""
    try:
        return json.dumps(json.loads(data), ensure_ascii=False, indent=indent)
    except json.JSONDecodeError as e:
        return "JSON 解析失败: " + str(e)'''
        },
    },
    {
        "name": "random_number",
        "description": "随机数：生成 [min_value, max_value] 区间内的随机整数，count>1 时返回多个不重复的随机数",
        "config_json": {
            "code": '''def random_number(min_value: int = 1, max_value: int = 100, count: int = 1) -> list:
    """随机数：生成 [min_value, max_value] 区间内的随机整数，count>1 时返回不重复的多个"""
    if count <= 1:
        return [random.randint(min_value, max_value)]
    pool = max_value - min_value + 1
    if count > pool:
        raise ValueError("随机范围不足")
    return random.sample(range(min_value, max_value + 1), count)'''
        },
    },
    {
        "name": "gen_uuid",
        "description": "UUID：生成随机 UUID v4 格式字符串",
        "config_json": {
            "code": '''def gen_uuid() -> str:
    """UUID：生成随机 UUID v4 格式字符串"""
    hex_chars = "0123456789abcdef"
    h = lambda n: "".join(random.choice(hex_chars) for _ in range(n))
    return h(8) + "-" + h(4) + "-4" + h(3) + "-" + random.choice("89ab") + h(3) + "-" + h(12)'''
        },
    },
    {
        "name": "convert_units",
        "description": "单位换算：长度(m/km/cm/mm/ft/in)、重量(kg/g/lb/oz)、温度(C/F/K)。例: convert_units(1, 'km', 'm') → 1000",
        "config_json": {
            "code": '''def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """单位换算：长度(m/km/cm/mm/ft/in)、重量(kg/g/lb/oz)、温度(C/F/K)"""
    length = {"m": 1, "km": 1000, "cm": 0.01, "mm": 0.001, "ft": 0.3048, "in": 0.0254}
    weight = {"kg": 1, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125}
    fu = from_unit.lower()
    tu = to_unit.lower()
    if fu in length and tu in length:
        return value * length[fu] / length[tu]
    if fu in weight and tu in weight:
        return value * weight[fu] / weight[tu]
    if fu == "c" and tu == "f":
        return value * 9 / 5 + 32
    if fu == "c" and tu == "k":
        return value + 273.15
    if fu == "f" and tu == "c":
        return (value - 32) * 5 / 9
    if fu == "f" and tu == "k":
        return (value - 32) * 5 / 9 + 273.15
    if fu == "k" and tu == "c":
        return value - 273.15
    if fu == "k" and tu == "f":
        return (value - 273.15) * 9 / 5 + 32
    raise ValueError("不支持的单位: " + from_unit + " -> " + to_unit)'''
        },
    },
    {
        "name": "is_prime",
        "description": "质数判断：判断整数是否为质数",
        "config_json": {
            "code": '''def is_prime(n: int) -> bool:
    """质数判断：判断整数是否为质数"""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i = i + 2
    return True'''
        },
    },
]

# 常用 MCP 服务器。公开端点需可联网；本地示例需自行启动对应服务。
# 官方参考服务器（filesystem/fetch/git/memory/time 等）均为 stdio 本地进程，
# 平台仅支持 SSE / Streamable HTTP 远程传输，故未预置，需用户自建进程托管。
# 新接入优先使用 Streamable HTTP（官方远程标准，SSE 已弃用仅作兼容）。
# 仅保留免认证、官方托管、开箱即用的端点；需认证（GitHub/Stripe/Cloudflare
# Radar/Browser 等）与本地进程型（filesystem/fetch/playwright 等）按需自建。
MCP_TOOLS = [
    {
        "name": "mcp-firecrawl",
        "description": "Firecrawl MCP（官方托管）：网页抓取、搜索、结构化抽取、文档/PDF 解析。免费档免 Key 但限速，完整功能需 firecrawl.dev 的 API Key",
        "config_json": {"transport": "http", "url": "https://mcp.firecrawl.dev/v2/mcp"},
    },
    {
        "name": "mcp-cloudflare-docs",
        "description": "Cloudflare 官方文档 MCP：Cloudflare 文档问答（可能需要 Cloudflare 账号登录）",
        "config_json": {"transport": "http", "url": "https://docs.mcp.cloudflare.com/mcp"},
    },
]

ALL_TOOLS = [*BUILTIN_TOOLS, *MCP_TOOLS]
BUILTIN_NAMES = {t["name"] for t in BUILTIN_TOOLS}


def seed(db_path: str) -> None:
    engine = create_engine(
        f"sqlite:///{Path(db_path).as_posix()}", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)
    added = 0
    with Session(engine) as session:
        existing = {t.name for t in session.exec(select(Tool)).all()}
        for item in ALL_TOOLS:
            if item["name"] in existing:
                continue
            session.add(
                Tool(
                    name=item["name"],
                    description=item["description"],
                    tool_type="builtin" if item["name"] in BUILTIN_NAMES else "mcp",
                    config_json=json.dumps(item["config_json"], ensure_ascii=False),
                )
            )
            added += 1
        session.commit()
    print(f"{db_path}: 新增 {added} 个工具（跳过已存在的 {len(existing)} 个）")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    targets = sys.argv[1:] or [
        str(root / "agent_platform.db"),
        str(root / "data" / "agent_platform.db"),
    ]
    for target in targets:
        seed(target)


if __name__ == "__main__":
    main()
