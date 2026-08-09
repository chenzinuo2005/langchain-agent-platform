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
        for table, cols in MIGRATIONS.items():
            existing = {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols:
                if name not in existing:
                    cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    print(f"{db_path}: {table}.{name} 已添加")
                    changed += 1
        for name, ddl in TABLES.items():
            is_new = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone() is None
            cur.execute(ddl)
            if is_new:
                print(f"{db_path}: 表 {name} 已创建")
                changed += 1
        for index, cols in INDEXES:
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
