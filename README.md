# Agent 搭建平台

> 版本：v2.0（2026-08-09）｜设计文档：`docs/OPTIMIZATION_PLAN.md`（P0/P1 优化实施）、`docs/RAG_DESIGN.md`（RAG 设计）

## 项目简介

一站式 Agent 搭建平台（FastAPI + LangChain/LangGraph 后端 + React 18/antd 5 前端，SQLite 单机部署）：可配置模型供应商（OpenAI 兼容）、工具（builtin / MCP / OpenAPI / 知识库检索）、Agent（tool_calling / react / plan_execute 三种推理模式）与 Workflow 多 Agent 编排；内置知识库（economy 关键词 / high_quality 向量+关键词双索引）与切分预览、检索调试等完整 RAG 能力。已落地 P0/P1 共 12 项实用性优化（见下方核心功能），后端 318 个用例、前端 47 个用例全部通过。

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | FastAPI、LangChain 1.3、LangGraph 1.2.10、SQLModel + SQLite（WAL + busy_timeout）、jieba、pypdf / python-docx / python-pptx / openpyxl |
| 前端 | React 18、antd 5、Vite、TypeScript |
| 部署 | 单 uvicorn worker + SQLite 单机（不引入 Postgres/Redis/Celery，详见 `docs/OPTIMIZATION_PLAN.md` 原则） |

## 目录结构

| 目录 | 说明 |
|---|---|
| `backend/` | FastAPI 后端：`app/api`（HTTP 端点）、`app/core`（RAG / 任务队列 / 会话持久化 / 用量埋点）、`scripts`（幂等迁移脚本）。详见 `backend/README.md` |
| `frontend/` | React 前端：`src/pages`（知识库/观测/分享等页面）、`src/test`（vitest 测试） |
| `docs/` | 设计文档：`OPTIMIZATION_PLAN.md`、`RAG_DESIGN.md` |

## 快速启动

```bash
# 后端（backend 目录；默认数据库 sqlite:///./agent_platform.db）
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000

# 前端（frontend 目录）
cd frontend
npm install
npm run dev
```

## 测试

```bash
# 后端（backend 目录，318 用例）
uv run python -m pytest -q

# 前端（frontend 目录，47 用例）
npm test        # 即 vitest run
```

## 核心功能（P0 / P1 新特性）

| 分类 | 功能 |
|---|---|
| P0 | 会话持久化与多轮记忆（checkpointer 落库）；链路日志与成本统计（Trace/LLMCallLog + 观测页）；应用发布/分享（含 OpenAI 兼容 `POST /api/v1/chat/completions`，非流式+流式）；RRF 检索融合；pdf/docx/pptx/xlsx 文档解析 |
| P1 | chunk 级启停/删除；父子块检索（parent_chunk / parent_backfill）；本地 BGE-reranker；异步任务队列（`?async=true`）；对话变量/表单；Agent/Workflow 导入导出；评测闭环 + prompt 版本对比 |

实现细节与设计偏差（配置键、端点、默认值）见 `docs/OPTIMIZATION_PLAN.md` 各节「实现说明」。

## 文档

- [docs/OPTIMIZATION_PLAN.md](docs/OPTIMIZATION_PLAN.md) —— P0/P1 优化实施方案（v2.0 已实施状态、实现说明、验收与迁移说明）
- [docs/RAG_DESIGN.md](docs/RAG_DESIGN.md) —— RAG 功能设计（表结构、索引/检索链路、API 与前端设计）
