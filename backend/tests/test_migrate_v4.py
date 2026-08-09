"""migrate_v4 迁移脚本独立回归测试。

不依赖 conftest 的 app 环境（其 autouse fixture 只清空开发库临时表，
对本测试用 tmp_path 建库无影响）。直接 import backend/scripts 下的脚本，
用 sqlite3 手工构造 v3 旧库验证升级路径。
"""
import sqlite3
import sys
from pathlib import Path

# 将 backend/scripts 加入 sys.path（scripts 目录无 __init__.py，不能包导入）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from migrate_v3 import TABLES as V3_TABLES  # noqa: E402
from migrate_v3 import INDEXES as V3_INDEXES  # noqa: E402
from migrate_v4 import migrate  # noqa: E402

# v4 新增表（与 migrate_v4.TABLES 一致）
NEW_TABLES = [
    "conversation",
    "conversationmessage",
    "trace",
    "llmcalllog",
    "task",
    "promptversion",
    "evalrun",
]

# v3 旧库中 agent / documentsegment 应被补齐的新列及其默认值
AGENT_NEW_COLS = {
    "published": 0,
    "share_token": None,
    "variables_json": "[]",
}
SEGMENT_NEW_COLS = {
    "parent_id": None,
    "level": 0,
    "enabled": 1,
}

# v3 时代 agent 建表 DDL（无 published / share_token / variables_json）
OLD_AGENT_DDL = """
    CREATE TABLE agent (
        id INTEGER NOT NULL,
        name VARCHAR NOT NULL,
        description VARCHAR NOT NULL,
        system_prompt VARCHAR NOT NULL,
        reasoning_mode VARCHAR NOT NULL,
        provider_id INTEGER NOT NULL,
        tool_ids VARCHAR NOT NULL,
        max_iterations INTEGER NOT NULL,
        temperature FLOAT,
        created_at DATETIME NOT NULL,
        reasoning_effort TEXT,
        PRIMARY KEY (id)
    )
"""

# v3 时代 workflow 建表 DDL
OLD_WORKFLOW_DDL = """
    CREATE TABLE workflow (
        id INTEGER NOT NULL,
        name VARCHAR NOT NULL,
        description VARCHAR NOT NULL,
        orchestrator_agent_id INTEGER NOT NULL,
        child_agent_ids VARCHAR NOT NULL,
        max_iterations INTEGER NOT NULL,
        created_at DATETIME NOT NULL,
        max_sub_agent_calls INTEGER NOT NULL DEFAULT 20,
        PRIMARY KEY (id)
    )
"""

# v3 时代 provider 建表 DDL
OLD_PROVIDER_DDL = """
    CREATE TABLE provider (
        id INTEGER NOT NULL,
        name VARCHAR NOT NULL,
        provider_type VARCHAR NOT NULL,
        base_url VARCHAR NOT NULL,
        api_key VARCHAR NOT NULL,
        model_name VARCHAR NOT NULL,
        temperature_default FLOAT NOT NULL,
        enabled BOOLEAN NOT NULL,
        created_at DATETIME NOT NULL,
        reasoning_effort TEXT,
        extra_llm_kwargs TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (id)
    )
"""

# v3 时代 tool 建表 DDL
OLD_TOOL_DDL = """
    CREATE TABLE tool (
        id INTEGER NOT NULL,
        name VARCHAR NOT NULL,
        description VARCHAR NOT NULL,
        tool_type VARCHAR NOT NULL,
        config_json VARCHAR NOT NULL,
        enabled BOOLEAN NOT NULL,
        created_at DATETIME NOT NULL,
        PRIMARY KEY (id)
    )
"""

# v3 时代其余 RAG 表复用 migrate_v3 的建表 DDL
OLD_TABLES = {
    "agent": OLD_AGENT_DDL,
    "workflow": OLD_WORKFLOW_DDL,
    "provider": OLD_PROVIDER_DDL,
    "tool": OLD_TOOL_DDL,
    **{name: ddl for name, ddl in V3_TABLES.items()},
}

# 旧结构 evalrun 建表 DDL（无 prompt_version 列，模拟该列加入前已创建的库）
OLD_EVALRUN_DDL = """
    CREATE TABLE evalrun (
        id INTEGER PRIMARY KEY,
        agent_id INTEGER NOT NULL,
        judge_provider_id INTEGER,
        status VARCHAR NOT NULL DEFAULT 'pending',
        dataset_json VARCHAR NOT NULL DEFAULT '[]',
        scores_json VARCHAR NOT NULL DEFAULT '[]',
        created_at DATETIME NOT NULL
    )
"""


def _build_old_evalrun_db(path: str, with_data: bool = False) -> None:
    """构造"evalrun 表已存在但缺 prompt_version 列"的旧结构库（其余用 v3 旧表）。"""
    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        for name, ddl in OLD_TABLES.items():
            cur.execute(ddl)
        cur.execute(OLD_EVALRUN_DDL)
        if with_data:
            cur.execute(
                "INSERT INTO evalrun (agent_id, judge_provider_id, status,"
                " dataset_json, scores_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (1, 1, "pending", "[]", "[]", "2024-01-01 00:00:00"),
            )
        conn.commit()
    finally:
        conn.close()


def _build_v3_db(path: str) -> None:
    """用 v3 旧库 DDL（8 张旧表 + v3 索引）新建库。"""
    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        for name, ddl in OLD_TABLES.items():
            cur.execute(ddl)
        for index, cols in V3_INDEXES:
            cur.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {cols}")
        conn.commit()
    finally:
        conn.close()


def _cols(conn: sqlite3.Connection, table: str) -> dict:
    return {row[1]: row for row in conn.execute(f"PRAGMA table_info({table})")}


def _default_val(conn: sqlite3.Connection, table: str, col: str, expect=None) -> bool:
    """PRAGMA 的 dflt_value 恒为文本：None 对比 None，其余按 str 归一化。
    字符串字面量默认值 sqlite 会保留单引号（如 '[]'），需剥掉。"""
    raw = _cols(conn, table)[col][4]
    if raw is None:
        return expect is None
    if expect is None:
        return False
    return raw == str(expect) or raw.strip("'") == str(expect)


def test_v3_old_db_upgrade(tmp_path):
    """关键回归：v3 旧库 → migrate_v4 不抛异常，新表齐全、旧表新列就绪。"""
    db = str(tmp_path / "old.db")
    _build_v3_db(db)

    migrate(db)  # 不应抛 sqlite3.OperationalError

    conn = sqlite3.connect(db)
    try:
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        for name in NEW_TABLES:
            assert name in tables, f"新表 {name} 缺失"
        agent = _cols(conn, "agent")
        for col, default in AGENT_NEW_COLS.items():
            assert col in agent, f"agent.{col} 缺失"
            assert _default_val(conn, "agent", col, default), (
                f"agent.{col} 默认值错误"
            )
        seg = _cols(conn, "documentsegment")
        for col, default in SEGMENT_NEW_COLS.items():
            assert col in seg, f"documentsegment.{col} 缺失"
            assert _default_val(conn, "documentsegment", col, default), (
                f"documentsegment.{col} 默认值错误"
            )
    finally:
        conn.close()


def test_rerun_is_idempotent(tmp_path):
    """二次运行 migrate_v4 无异常（幂等，输出“无需迁移”）。"""
    db = str(tmp_path / "old.db")
    _build_v3_db(db)

    migrate(db)
    migrate(db)  # 二次运行不应报错


def test_fresh_empty_db(tmp_path):
    """全新空库运行 migrate_v4：无异常，migrate_v4 负责的 7 张新表全列就绪。
    旧表（agent 等 8 张）由应用 init_db 创建，不属 migrate_v4 职责。"""
    db = str(tmp_path / "fresh.db")
    sqlite3.connect(db).close()

    migrate(db)

    conn = sqlite3.connect(db)
    try:
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        for name in NEW_TABLES:
            assert name in tables, f"表 {name} 缺失"
        evalrun = _cols(conn, "evalrun")
        assert "prompt_version" in evalrun, "evalrun.prompt_version 缺失"
    finally:
        conn.close()


def test_existing_data_preserved(tmp_path):
    """旧库已有数据时迁移，数据完整保留。"""
    db = str(tmp_path / "old.db")
    _build_v3_db(db)

    # 迁移前插入一条 agent 记录（使用旧列集合）
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "INSERT INTO agent (name, description, system_prompt, reasoning_mode,"
            " provider_id, tool_ids, max_iterations, temperature, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("旧Agent", "desc", "sys", "tool_calling", 1, "[]", 10, 0.5, "2024-01-01 00:00:00"),
        )
        conn.commit()
    finally:
        conn.close()

    migrate(db)

    conn = sqlite3.connect(db)
    try:
        rows = conn.execute("SELECT id, name, published, variables_json FROM agent").fetchall()
        assert len(rows) == 1
        row = rows[0]
        assert row[0] == 1 and row[1] == "旧Agent"
        assert row[2] == 0 and row[3] == "[]"  # 新列默认值生效
    finally:
        conn.close()


def test_evalrun_table_exists_missing_prompt_version(tmp_path):
    """关键回归（P0）：evalrun 表已存在但缺 prompt_version 列（该列加入前建的库）
    时，migrate_v4 必须通过 ALTER TABLE 补上该列，且已有数据完整保留。"""
    db = str(tmp_path / "old_evalrun.db")
    _build_old_evalrun_db(db, with_data=True)

    # 迁移前确认列确实缺失（否则本测试失去意义）
    conn = sqlite3.connect(db)
    try:
        assert "prompt_version" not in _cols(conn, "evalrun")
    finally:
        conn.close()

    migrate(db)  # 不应抛 sqlite3.OperationalError

    conn = sqlite3.connect(db)
    try:
        evalrun = _cols(conn, "evalrun")
        assert "prompt_version" in evalrun, "evalrun.prompt_version 未被 ALTER 补上"
        rows = conn.execute(
            "SELECT id, agent_id, judge_provider_id, prompt_version FROM evalrun"
        ).fetchall()
        assert len(rows) == 1, "迁移后已有数据必须保留"
        assert rows[0][0] == 1 and rows[0][1] == 1 and rows[0][2] == 1
        assert rows[0][3] is None  # 新列对存量行取默认 NULL
    finally:
        conn.close()


def test_evalrun_missing_prompt_version_rerun_idempotent(tmp_path):
    """补列后再跑一次 migrate_v4：无异常、列保持存在（幂等，输出“无需迁移”）。"""
    db = str(tmp_path / "old_evalrun.db")
    _build_old_evalrun_db(db)

    migrate(db)
    migrate(db)  # 二次运行不应报错

    conn = sqlite3.connect(db)
    try:
        assert "prompt_version" in _cols(conn, "evalrun")
    finally:
        conn.close()
