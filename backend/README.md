# Backend（FastAPI 后端）

> FastAPI + LangChain 1.3 + LangGraph 1.2.10 + SQLModel + SQLite（WAL）。Python ≥3.13，包管理用 uv（`backend/pyproject.toml`）。

## 目录结构

| 路径 | 说明 |
|---|---|
| `app/main.py` | FastAPI 入口：lifespan 初始化 DB、CORS/GZip 中间件、挂载全部 router |
| `app/db.py` | 引擎与 `init_db()`（WAL、busy_timeout=30s、外键约束、索引 CREATE IF NOT EXISTS） |
| `app/models.py` | SQLModel 表模型（Provider/Tool/Agent/Workflow/Dataset/DatasetDocument/DocumentSegment/Conversation/ConversationMessage/Trace/LLMCallLog/Task/PromptVersion/EvalRun/KeywordIndex） |
| `app/schemas.py` | Pydantic 请求/响应模型 |
| `app/api/` | HTTP 端点：`agents` / `chat` / `conversations` / `datasets` / `eval` / `observability` / `providers` / `share` / `tasks` / `tools` / `workflows` / `workflow_io` |
| `app/core/` | 核心逻辑：`agents/`（图构建）、`rag/`（splitter/embeddings/keyword/store/indexer/retriever/extractors/reranker/dataset_tool）、`tools/`（builtin/MCP/OpenAPI）、`persistence.py`（会话 checkpointer 单例）、`tasks.py`（任务队列）、`usage.py`（用量埋点+成本）、`workflows.py`（多 Agent 编排） |
| `scripts/` | 幂等迁移脚本 `migrate_v2.py` / `migrate_v3.py` / `migrate_v4.py`、`seed_tools.py` |

## 关键环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./agent_platform.db` | 仅支持 SQLite（会话 checkpointer 与业务表同库，多 worker 前须迁 Postgres） |
| `RAG_FILES_DIR` | `backend/data` | 上传文件存储根目录（Docker 部署指向挂载卷） |
| `COST_PRICING_JSON` | - | JSON 合并覆盖模型定价表（每百万 token 美元，按模型前缀匹配） |
| `RERANKER_MODEL_DIR` | `backend/data/reranker` | 本地 reranker 模型目录 |
| `RERANKER_MODEL` | `bge-reranker-v2-m3` | reranker 默认模型名 |

## 数据库迁移

`scripts/migrate_v2/v3/v4.py` 均为幂等脚本（可重复执行，只补已有库；新库由 `init_db()` 的 `create_all` 直接建表）：

- `migrate_v2.py`：provider/agent/workflow 新增列（reasoning_effort、extra_llm_kwargs、max_sub_agent_calls 等）
- `migrate_v3.py`：RAG 表（`dataset` / `datasetdocument` / `documentsegment` / `keywordindex`）
- `migrate_v4.py`：Agent / DocumentSegment 新增列 + 7 张新表（`conversation` / `conversationmessage` / `trace` / `llmcalllog` / `task` / `promptversion` / `evalrun`，无下划线）+ `evalrun.prompt_version` 列 + 配套索引

用法（项目根目录）：

```bash
uv run --project backend python backend/scripts/migrate_v4.py
```

## 测试

```bash
# backend 目录下运行（318 用例通过）
uv run python -m pytest -q
```
