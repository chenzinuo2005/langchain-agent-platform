import os

from sqlalchemy import event
from sqlmodel import SQLModel, Session, create_engine

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./agent_platform.db")

connect_args = {"check_same_thread": False}
if DATABASE_URL.startswith("sqlite"):
    connect_args["timeout"] = 30

engine = create_engine(DATABASE_URL, connect_args=connect_args)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    """每个连接开启 SQLite 外键约束（models.py 已补真实 FK + ON DELETE CASCADE）。

    注意：create_all 不会为已有库重建表——旧库（migrate_v3 时代建的表）无 FK 列约束，
    仅新库生效；旧库靠 endpoints 显式级联删除兜底，无行为回退。
    """
    if not DATABASE_URL.startswith("sqlite"):
        return
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    if DATABASE_URL.startswith("sqlite"):
        from sqlalchemy import text

        with engine.begin() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL"))
            conn.execute(text("PRAGMA busy_timeout=30000"))
            conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_agent_provider_id ON agent(provider_id)")
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_workflow_orchestrator_agent_id "
                    "ON workflow(orchestrator_agent_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_datasetdocument_dataset_id "
                    "ON datasetdocument(dataset_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_datasetdocument_dataset_id_status "
                    "ON datasetdocument(dataset_id, status)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documentsegment_dataset_id "
                    "ON documentsegment(dataset_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documentsegment_document_id "
                    "ON documentsegment(document_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documentsegment_dataset_id_position "
                    "ON documentsegment(dataset_id, position)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documentsegment_document_id_doc_hash "
                    "ON documentsegment(document_id, doc_hash)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_keywordindex_dataset_id_keyword "
                    "ON keywordindex(dataset_id, keyword)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_keywordindex_document_id "
                    "ON keywordindex(document_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_conversation_agent_id "
                    "ON conversation(agent_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_conversationmessage_conversation_id "
                    "ON conversationmessage(conversation_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_trace_target "
                    "ON trace(target_type, target_id)"
                )
            )
            conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_trace_created_at ON trace(created_at)")
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_llmcalllog_trace_id "
                    "ON llmcalllog(trace_id)"
                )
            )
            conn.execute(
                text("CREATE INDEX IF NOT EXISTS idx_task_status ON task(status)")
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_promptversion_agent_id "
                    "ON promptversion(agent_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_evalrun_agent_id "
                    "ON evalrun(agent_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documentsegment_parent_id "
                    "ON documentsegment(parent_id)"
                )
            )


def get_session():
    with Session(engine) as session:
        yield session