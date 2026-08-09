"""为已有 SQLite 数据库补充 v4 新增列 / 新表（幂等，可重复执行）。

新增列：
    agent.published / agent.share_token / agent.variables_json
    documentsegment.parent_id / documentsegment.level / documentsegment.enabled

新增表（表名与 SQLModel create_all 自动生成一致）：
    conversation / conversationmessage / trace / llmcalllog
    task / promptversion / evalrun
    及配套索引（CREATE INDEX IF NOT EXISTS）

用法（项目根目录）:
    uv run --project backend python backend/scripts/migrate_v4.py
    或指定路径: uv run --project backend python backend/scripts/migrate_v4.py data/agent_platform.db
"""
import sqlite3
import sys
from pathlib import Path

MIGRATIONS = {
    "agent": [
        ("published", "BOOLEAN NOT NULL DEFAULT 0"),
        ("share_token", "TEXT"),
        ("variables_json", "TEXT NOT NULL DEFAULT '[]'"),
    ],
    "documentsegment": [
        ("parent_id", "INTEGER"),
        ("level", "INTEGER NOT NULL DEFAULT 0"),
        ("enabled", "BOOLEAN NOT NULL DEFAULT 1"),
    ],
    # evalrun.prompt_version 兼容条目（必须保留，勿删）：
    # 部分运行库的 evalrun 表是 create_all 在 prompt_version 列加入之前创建的，
    # 表已存在但缺该列；TABLES 的 CREATE TABLE IF NOT EXISTS 不会修改已存在的表，
    # 只有这里的 ALTER TABLE 才能把列补上（否则该库评测域一直 500）。
    # 安全双保险：① 迁移顺序保证先建表后加列——新建库由建表 DDL 覆盖该列，
    #    此处 PRAGMA 探测到列已存在时幂等跳过；② 表存在性防御——本条目表不存在时跳过，
    #    不会触发 no such table（理论上该表必被 TABLES 创建，防御仅兜底）。
    "evalrun": [
        ("prompt_version", "INTEGER"),
    ],
}

TABLES = {
    "conversation": """
        CREATE TABLE IF NOT EXISTS conversation (
            id INTEGER PRIMARY KEY,
            agent_id INTEGER NOT NULL,
            title VARCHAR NOT NULL DEFAULT '',
            variables_json VARCHAR NOT NULL DEFAULT '{}',
            active BOOLEAN NOT NULL DEFAULT 1,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
    """,
    "conversationmessage": """
        CREATE TABLE IF NOT EXISTS conversationmessage (
            id INTEGER PRIMARY KEY,
            conversation_id INTEGER NOT NULL,
            role VARCHAR NOT NULL,
            content VARCHAR NOT NULL,
            created_at DATETIME NOT NULL
        )
    """,
    "trace": """
        CREATE TABLE IF NOT EXISTS trace (
            id INTEGER PRIMARY KEY,
            request_id VARCHAR NOT NULL,
            target_type VARCHAR NOT NULL,
            target_id INTEGER NOT NULL,
            mode VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            error VARCHAR NOT NULL DEFAULT '',
            total_latency_ms INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            cost REAL NOT NULL DEFAULT 0.0,
            created_at DATETIME NOT NULL
        )
    """,
    "llmcalllog": """
        CREATE TABLE IF NOT EXISTS llmcalllog (
            id INTEGER PRIMARY KEY,
            trace_id INTEGER NOT NULL,
            agent_id INTEGER,
            model VARCHAR NOT NULL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            latency_ms INTEGER NOT NULL DEFAULT 0,
            error VARCHAR NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL
        )
    """,
    "task": """
        CREATE TABLE IF NOT EXISTS task (
            id INTEGER PRIMARY KEY,
            type VARCHAR NOT NULL,
            status VARCHAR NOT NULL DEFAULT 'pending',
            payload_json VARCHAR NOT NULL DEFAULT '{}',
            result_json VARCHAR NOT NULL DEFAULT '',
            error VARCHAR NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL,
            started_at DATETIME,
            finished_at DATETIME
        )
    """,
    "promptversion": """
        CREATE TABLE IF NOT EXISTS promptversion (
            id INTEGER PRIMARY KEY,
            agent_id INTEGER NOT NULL,
            version INTEGER NOT NULL,
            content VARCHAR NOT NULL,
            variables_json VARCHAR NOT NULL DEFAULT '[]',
            note VARCHAR NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL
        )
    """,
    "evalrun": """
        CREATE TABLE IF NOT EXISTS evalrun (
            id INTEGER PRIMARY KEY,
            agent_id INTEGER NOT NULL,
            judge_provider_id INTEGER,
            prompt_version INTEGER,
            status VARCHAR NOT NULL DEFAULT 'pending',
            dataset_json VARCHAR NOT NULL DEFAULT '[]',
            scores_json VARCHAR NOT NULL DEFAULT '[]',
            created_at DATETIME NOT NULL
        )
    """,
}

INDEXES = [
    ("idx_conversation_agent_id", "conversation(agent_id)"),
    ("idx_conversationmessage_conversation_id", "conversationmessage(conversation_id)"),
    ("idx_trace_target", "trace(target_type, target_id)"),
    ("idx_trace_created_at", "trace(created_at)"),
    ("idx_llmcalllog_trace_id", "llmcalllog(trace_id)"),
    ("idx_task_status", "task(status)"),
    ("idx_promptversion_agent_id", "promptversion(agent_id)"),
    ("idx_evalrun_agent_id", "evalrun(agent_id)"),
    ("idx_documentsegment_parent_id", "documentsegment(parent_id)"),
]


def migrate(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        changed = 0
        # 先建表（CREATE TABLE IF NOT EXISTS），确保 MIGRATIONS 列迁移的目标表存在
        for name, ddl in TABLES.items():
            is_new = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone() is None
            cur.execute(ddl)
            if is_new:
                print(f"{db_path}: 表 {name} 已创建")
                changed += 1
        for table, cols in MIGRATIONS.items():
            # 双保险：表不存在时跳过该表的列迁移（如旧库从未建过此表）
            exists = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if exists is None:
                print(f"{db_path}: 表 {table} 不存在，跳过其列迁移")
                continue
            existing = {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols:
                if name not in existing:
                    cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    print(f"{db_path}: {table}.{name} 已添加")
                    changed += 1
        for index, cols in INDEXES:
            # 防御：索引依赖的表不存在（如全新空库）时跳过，避免 no such table
            base_table = cols.split("(")[0].strip()
            exists = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (base_table,)
            ).fetchone()
            if exists is None:
                print(f"{db_path}: 表 {base_table} 不存在，跳过索引 {index}")
                continue
            cur.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {cols}")
        conn.commit()
        if not changed:
            print(f"{db_path}: 无需迁移")
    finally:
        conn.close()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    targets = sys.argv[1:] or [
        str(root / "agent_platform.db"),
        str(root / "data" / "agent_platform.db"),
        str(root / "backend" / "agent_platform.db"),
    ]
    for target in targets:
        if Path(target).exists():
            migrate(target)
        else:
            print(f"{target}: 不存在，跳过")


if __name__ == "__main__":
    main()
