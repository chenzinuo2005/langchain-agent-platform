"""为已有 SQLite 数据库补充 v3 新增 RAG 表（幂等，可重复执行）。

新增表：
    dataset / datasetdocument / documentsegment / keywordindex
    及配套索引（CREATE INDEX IF NOT EXISTS）

用法（项目根目录）:
    uv run --project backend python backend/scripts/migrate_v3.py
    或指定路径: uv run --project backend python backend/scripts/migrate_v3.py data/agent_platform.db
"""
import sqlite3
import sys
from pathlib import Path

TABLES = {
    "dataset": """
        CREATE TABLE IF NOT EXISTS dataset (
            id INTEGER PRIMARY KEY,
            name VARCHAR NOT NULL,
            description VARCHAR NOT NULL DEFAULT '',
            indexing_technique VARCHAR NOT NULL DEFAULT 'high_quality',
            provider_id INTEGER NOT NULL,
            embedding_model VARCHAR NOT NULL DEFAULT '',
            embedding_dim INTEGER NOT NULL DEFAULT 0,
            index_config VARCHAR NOT NULL DEFAULT '{}',
            retrieve_config VARCHAR NOT NULL DEFAULT '{}',
            status VARCHAR NOT NULL DEFAULT 'none',
            doc_count INTEGER NOT NULL DEFAULT 0,
            segment_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL
        )
    """,
    "datasetdocument": """
        CREATE TABLE IF NOT EXISTS datasetdocument (
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL,
            name VARCHAR NOT NULL,
            source_type VARCHAR NOT NULL DEFAULT 'upload',
            content VARCHAR NOT NULL DEFAULT '',
            status VARCHAR NOT NULL DEFAULT 'pending',
            error VARCHAR NOT NULL DEFAULT '',
            enabled BOOLEAN NOT NULL DEFAULT 1,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL
        )
    """,
    "documentsegment": """
        CREATE TABLE IF NOT EXISTS documentsegment (
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL,
            document_id INTEGER NOT NULL,
            index_node_id VARCHAR NOT NULL,
            doc_hash VARCHAR NOT NULL DEFAULT '',
            content VARCHAR NOT NULL DEFAULT '',
            position INTEGER NOT NULL DEFAULT 0,
            token_count INTEGER NOT NULL DEFAULT 0,
            embedding BLOB,
            hit_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL
        )
    """,
    "keywordindex": """
        CREATE TABLE IF NOT EXISTS keywordindex (
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL,
            document_id INTEGER NOT NULL,
            segment_id INTEGER NOT NULL,
            keyword VARCHAR NOT NULL,
            tf INTEGER NOT NULL DEFAULT 1,
            UNIQUE (dataset_id, segment_id, keyword)
        )
    """,
}

INDEXES = [
    ("idx_datasetdocument_dataset_id", "datasetdocument(dataset_id)"),
    ("idx_datasetdocument_dataset_id_status", "datasetdocument(dataset_id, status)"),
    ("idx_documentsegment_dataset_id", "documentsegment(dataset_id)"),
    ("idx_documentsegment_document_id", "documentsegment(document_id)"),
    ("idx_documentsegment_dataset_id_position", "documentsegment(dataset_id, position)"),
    ("idx_documentsegment_document_id_doc_hash", "documentsegment(document_id, doc_hash)"),
    ("idx_keywordindex_dataset_id_keyword", "keywordindex(dataset_id, keyword)"),
    ("idx_keywordindex_document_id", "keywordindex(document_id)"),
]


def migrate(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        changed = 0
        for name, ddl in TABLES.items():
            existing = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()
            cur.execute(ddl)
            if not existing:
                print(f"{db_path}: 表 {name} 已创建")
                changed += 1
        for index, cols in INDEXES:
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {index} ON {cols}"
            )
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
