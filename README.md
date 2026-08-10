# Agent 搭建平台

> 版本：v2.0（2026-08-09）

一站式 Agent 搭建平台：可配置模型供应商（OpenAI 兼容）、四类工具（自建 Python / MCP / OpenAPI / 知识库检索）、三种推理模式 Agent（tool_calling / react / plan_execute）、多 Agent Workflow 编排，内置知识库（economy 关键词 / high_quality 向量+关键词双索引）与切分预览、检索调试等完整 RAG 能力，并落地会话持久化、链路观测、应用分享、异步任务、评测闭环等实用性优化。

## 核心功能

| 分类 | 功能 |
|---|---|
| 模型管理 | OpenAI / DeepSeek / 通义千问 / 自定义 Provider；默认温度、`reasoning_effort` 档位、`extra_llm_kwargs` 透传（如 thinking budget）、连接测试、启用开关、API Key 列表脱敏 |
| 工具注册 | **builtin**：沙箱执行 Python 函数（白名单内建，禁 import）；**MCP**：SSE / Streamable HTTP 双传输；**OpenAPI**：URL/JSON/YAML 规范生成工具（$ref 解析、路径参数注入）；**知识库**：`kb_search_<dataset_id>` 检索工具；支持工具级配置覆盖与 selected_tools 过滤 |
| Agent 构建 | `tool_calling`（StateGraph + ToolNode）、`react`（LangChain create_agent）、`plan_execute`（规划→并行执行→重规划循环）三种推理模式；多轮对话记忆（checkpointer 落库）；对话变量/表单 |
| Workflow 编排 | 编排器将子 Agent 封装为可调度工具，支持并行派遣（并发 3）、子 Agent 调用预算、单次执行超时；编排器亦可绑定自身工具 |
| 知识库 RAG | 上传 txt/md/pdf/docx/pptx/xlsx（≤20MB）或纯文本（≤100KB）；中文感知递归切分（chunk 50~4000）；embedding 复用 Provider（批 32，进程内 LRU 缓存）；jieba 关键词倒排 + BM25；向量 numpy 余弦全表扫描；RRF / minmax 融合；父子块切分与回填；本地 BGE reranker；切片/文档级启停删除；切分预览与检索调试 |
| 会话与观测 | 会话创建/续接/归档（checkpointer 线程随归档删除）；Trace + LLMCallLog 链路埋点（token/成本按模型前缀定价）；观测页按 Agent 汇总 |
| 发布分享 | Agent 发布生成分享链接（分享页聊天）；OpenAI 兼容 `POST /api/v1/chat/completions`（非流式 + 流式，model 传 share_token 或 Bearer 头），错误按 OpenAI 惯例掩蔽 |
| 异步任务 | `?async=true` 上传/重建入队，进程内队列串行执行，任务状态可查 |
| 评测闭环 | CSV 评测集（question,reference ≤100 条），LLM-as-judge 逐题打分；prompt 版本快照与历史版本对比评测 |
| 导入导出 | Agent / Workflow 配置 JSON 导出导入（Provider 匹配、Tool 查重复用） |

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | FastAPI 0.141、LangChain 1.3、LangGraph 1.2.10、SQLModel + SQLite（WAL + busy_timeout + 外键约束）、jieba、numpy、pypdf / python-docx / python-pptx / openpyxl、FlagEmbedding（可选 reranker） |
| 前端 | React 18、antd 5、Vite、TypeScript、gsap / motion / ogl（动效） |
| 部署 | 单 uvicorn worker + SQLite 单机（Docker Compose），不引入 Postgres/Redis/Celery |

## 目录结构

```
project/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI 入口（lifespan 初始化、CORS/GZip、路由挂载）
│   │   ├── db.py            # 引擎 + init_db（WAL、外键、索引）
│   │   ├── models.py        # 16 张 SQLModel 表
│   │   ├── schemas.py       # Pydantic 请求/响应模型
│   │   ├── api/             # HTTP 端点（providers/tools/agents/chat/datasets/workflows/
│   │   │                    #   conversations/share/tasks/observability/eval/workflow_io）
│   │   └── core/
│   │       ├── agents/      # 三种推理模式的 LangGraph 图构建
│   │       ├── tools/       # builtin 沙箱 / MCP 客户端 / OpenAPI / 知识库工具
│   │       ├── rag/         # splitter/embeddings/keyword/store/indexer/retriever/
│   │       │                #   extractors/reranker/locks
│   │       ├── workflows.py # 多 Agent 编排图 + Trace 埋点
│   │       ├── persistence.py  # 会话 checkpointer 单例
│   │       ├── tasks.py     # 进程内异步任务队列
│   │       └── usage.py     # LLM 用量埋点 + 成本定价
│   ├── scripts/             # 幂等迁移 migrate_v2/v3/v4 + seed_tools
│   └── tests/               # 318 个用例（假 LLM / 假 embedding）
├── frontend/
│   ├── src/
│   │   ├── pages/           # Dashboard/Models/Tools/Datasets/Agents/TestChat/
│   │   │                    #   Workflows/Observability/Share
│   │   ├── api.ts / sse.ts  # fetch 封装 / SSE 帧解析器
│   │   ├── types.ts         # 全量类型定义
│   │   └── test/            # 47 个 vitest 用例
├── docs/                    # OPTIMIZATION_PLAN.md（P0/P1 实施方案）、RAG_DESIGN.md
└── docker-compose.yml
```

## 快速启动

```bash
# 后端（默认数据库 sqlite:///./agent_platform.db）
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000

# 前端（dev server 将 /api 代理到 :8000）
cd frontend
npm install
npm run dev
```

访问 `http://localhost:5173`，健康检查 `http://localhost:8000/health`，接口文档 `http://localhost:8000/docs`。

## 前端操作指南

左侧导航栏依次为：仪表盘 / 模型管理 / 工具管理 / 知识库 / Agent 构建 / 多 Agent 编排 / 观测 / 测试对话。推荐的操作顺序：**配置模型 → 注册工具 → 构建 Agent → 调试对话 → 发布 / 评测**。

### 1. 模型管理（/models）

- 「新增模型」填写名称、类型（OpenAI/DeepSeek/通义千问/自定义）、Base URL、API Key、模型 ID；可设置默认温度、推理档位（reasoning_effort）、透传参数（JSON，如 `{"thinking": {"type": "enabled", "budget_tokens": 16000}}`）。
- 卡片上的「测试连接」会真实调用一次模型（回复「成功」即通过）；「启用」开关控制该模型能否被 Agent 使用。
- 编辑时 API Key 留空表示不修改；列表页 Key 已脱敏，详情编辑弹窗会回填完整 Key。

### 2. 工具管理（/tools）

![工具管理页面](docs/screenshots/tools.png)

- 「新增工具」选择类型：
  - **自建工具**：粘贴带类型注解的 Python 函数（取最后定义的一个，运行于沙箱，禁 import），docstring 即 LLM 看到的工具描述；
  - **MCP 导入**：填 Server 地址，传输方式选 SSE 或 Streamable HTTP；
  - **OpenAPI 导入**：填规范 URL 或 JSON/YAML 内容，可选填工具名白名单（先「工具列表」查看生成的工具名再回来填写）；
  - **知识库检索**：选择已就绪的知识库，可覆盖 Top K 与分数阈值。
- 卡片操作：「工具列表」预览实际生成的工具名/描述/参数 Schema；「测试调用」按 Schema 填 JSON 参数发起真实调用。

### 3. 知识库（/datasets）

- 列表页「新建知识库」：选择 Embedding Provider（复用模型管理）、索引技术（高质量=向量+关键词 / 经济=仅关键词）；「切分配置」可调分块大小/重叠/分隔符/父块切分，「检索配置」可调方式（hybrid/vector/keyword）、Top K、阈值、融合方式（rrf/minmax）、父块回填、Rerank（本地 bge 模型）。
- 详情页三 Tab：
  - **文档管理**：拖拽上传或「文本创建」（≤100KB）；上传后自动切分并索引，异步任务完成后提示结果；「切分预览」按参数预演切分效果（不落库）；文档可启停、删除；
  - **切片管理**：分页查看已入库 chunk，可单独启停或删除（即时影响检索）；
  - **检索调试**：输入问题并可选覆盖检索方式/Top K/阈值，回显实际生效配置与命中片段（含分数）。

### 4. Agent 构建（/agents）

- 「新建 Agent」：填写名称、描述、系统提示词，选择推理模式（工具调用/ReAct/Plan-Execute）、绑定模型与工具、最大迭代轮数、温度、推理档位；可添加「对话变量」（表单定义，首次对话时弹出填写）。
- 卡片操作：**调试对话**（跳转测试对话页）、**评测**（粘贴 CSV 数据集 question,reference，可选手动保存 prompt 快照并对比历史版本）、**发布**（生成分享链接）、**导出/导入**（JSON 配置迁移）。
- 已发布 Agent 显示「已发布」标签，可查看/复制分享链接或撤销发布。

### 5. 多 Agent 编排（/workflows）

- 「新建 Workflow」：选择编排器（决定拆解与调度）、子 Agent（专家助手，可多选）、最大迭代轮数与子 Agent 派遣预算。
- 「运行」弹窗双栏展示：左侧**执行时间线**实时展示派遣/返回/工具调用/推理过程/计划步骤；右侧对话列仅展示用户目标与编排器最终答复；运行中可「停止」。
- 调度工具名 `agent_{id}_{slug}` 的调用在时间线中以子 Agent 名称展示；同一轮可并行派遣多个子 Agent。

### 6. 测试对话（/chat）

![测试对话页面](docs/screenshots/chat.png)

- 选择 Agent 与会话（默认新建会话，自动记录标题与消息历史）；切换 Agent 或会话会清空本地视图。
- 对话中实时展示流式回复、思考过程、工具调用/结果与知识库命中卡片（紫色高亮，含 top 3 片段与分数）。
- Agent 配置了必填变量时，首次发送会弹出表单填写；「删除会话」归档当前会话并清除其记忆线程。

### 7. 观测中心（/observability）

- 顶部卡片汇总近 7/30/90 天请求数、成功/失败、Token 消耗与成本（按 Agent 聚合）。
- 下方 Trace 列表可展开查看每次运行的 LLM 调用明细（模型、出入 Token、耗时、失败原因）。

### 8. 分享页（/share/:token）

- 打开 Agent 分享链接即可匿名对话（不消耗发布者 Token、不落会话）；运行日志默认折叠，可展开查看。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./agent_platform.db` | 仅支持 SQLite（checkpointer 与业务表同库；多 worker 部署前须迁 Postgres） |
| `RAG_FILES_DIR` | `backend/data` | 上传文件存储根目录（Docker 指向挂载卷） |
| `COST_PRICING_JSON` | - | JSON 合并覆盖模型定价表（每百万 token 美元，按模型前缀匹配） |
| `RERANKER_MODEL_DIR` | `backend/data/reranker` | 本地 reranker 模型目录 |
| `RERANKER_MODEL` | `bge-reranker-v2-m3` | reranker 默认模型名 |

## 数据库迁移与种子数据

```bash
# 幂等迁移（只补已有库；新库由 init_db 直接建表）
uv run --project backend python backend/scripts/migrate_v2.py
uv run --project backend python backend/scripts/migrate_v3.py
uv run --project backend python backend/scripts/migrate_v4.py

# 预置内置工具（计算器/时间/统计等）与常用 MCP 服务器
uv run --project backend python backend/scripts/seed_tools.py
```

## 测试

```bash
# 后端（318 用例；测试自动使用临时库与假 LLM/embedding，不发真实网络请求）
cd backend
uv run python -m pytest -q

# 前端（47 用例）
cd frontend
npm test        # 即 vitest run
```

## API 概览

| 分组 | 前缀 | 主要端点 |
|---|---|---|
| Providers | `/api/providers` | CRUD、`POST /{id}/test` 连接测试 |
| Tools | `/api/tools` | CRUD、`POST /{id}/preview` 工具列表、`POST /{id}/test` 真实调用 |
| Agents | `/api/agents` | CRUD、`POST /{id}/test`、发布/撤销、导出/导入、`POST /{id}/prompts` 版本快照 |
| Chat | `/api/chat/{agent_id}` | SSE 流式对话（自动建会话 / 续接 / 多轮记忆） |
| Workflows | `/api/workflows` | CRUD、`POST /{id}/run` SSE 编排运行、导出/导入 |
| Datasets | `/api/datasets` | CRUD、文档上传/文本创建/重建/预览（支持 `?async=true`）、切片列表/启停/删除、`POST /{id}/retrieve` 检索调试 |
| Conversations | `/api/conversations` | 创建、`/api/agents/{id}/conversations` 列表、消息、归档删除 |
| Share | `/api/share/{token}` | 元信息、`POST /{token}/chat` 分享对话、`POST /api/v1/chat/completions` OpenAI 兼容 |
| Tasks | `/api/tasks` | 异步任务状态查询 |
| Observability | `/api/observability` | Trace 分页/详情（含 LLM 调用明细）、按 Agent 汇总 |
| Eval | `/api/eval-runs` | 评测任务创建/查询、`/api/agents/{id}/prompts/{version}/compare` 版本对比 |

### SSE 事件协议（/api/chat 与 /api/workflows/{id}/run）

| 事件 | 数据 | 说明 |
|---|---|---|
| `token` | `{content}` | 回复流式文本（plan_execute 模式不推，改用 answer） |
| `reasoning` | `{content}` | 思考过程（reasoning_content，可能分多次推送） |
| `tool_call` | `{name, args, kind?}` | 工具调用；workflow 中 `kind=sub_agent` 表示派遣子 Agent |
| `tool_result` | `{name, output}` | 工具返回 |
| `kb_retrieval` | `{dataset_id, dataset_name, query, hits, top_hits}` | 知识库命中摘要（top 3 片段） |
| `plan` | `{steps}` | plan_execute 计划（修订时再次推送） |
| `step` | `{task, result}` | 计划步骤完成 |
| `answer` | `{content}` | plan_execute 最终回答 |
| `done` | `{}` | 正常结束 |
| `error` | `{message}` | 执行失败（HTTP 仍为 200） |

## 部署

```bash
docker compose up -d --build
# 数据落盘 ./data（agent_platform.db + 上传文件），端口 8000
```

## 文档

- `docs/OPTIMIZATION_PLAN.md` —— P0/P1 优化实施方案（设计、实现说明与设计偏差、迁移说明）
- `docs/RAG_DESIGN.md` —— RAG 功能设计（表结构、索引/检索链路、API 与前端设计）
- `backend/README.md` —— 后端目录结构、环境变量与迁移细节
