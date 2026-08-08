"""为已有 SQLite 数据库补充 v2 新增列（幂等，可重复执行）。

新增列：
    provider.reasoning_effort / provider.extra_llm_kwargs
    agent.reasoning_effort
    workflow.max_sub_agent_calls

用法（项目根目录）:
    uv run --project backend python backend/scripts/migrate_v2.py
    或指定路径: uv run --project backend python backend/scripts/migrate_v2.py data/agent_platform.db
"""
import sqlite3
import sys
from pathlib import Path

MIGRATIONS = {
    "provider": [
        ("reasoning_effort", "TEXT"),
        ("extra_llm_kwargs", "TEXT NOT NULL DEFAULT '{}'"),
    ],
    "agent": [
        ("reasoning_effort", "TEXT"),
    ],
    "workflow": [
        ("max_sub_agent_calls", "INTEGER NOT NULL DEFAULT 20"),
    ],
}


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
