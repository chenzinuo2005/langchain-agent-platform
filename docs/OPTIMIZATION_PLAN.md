# Agent 平台实用性优化实施方案（P0 / P1）

> 版本：v2.0（2026-08-09）
> **实施状态：已实施** —— P0/P1 共 12 项全部落地；后端 `uv run --project backend pytest` **318 个用例通过**、前端 `npm test`（vitest run）**47 个用例通过**
> 基线代码：`D:\LangChain\project`（FastAPI + LangChain 1.3 + LangGraph 1.2.10 + SQLite + React 18/antd 5）
> 依据：4 个并行子 Agent 对 GitHub 的调研结论（Dify/FastGPT/n8n/Flowise/agno/agentstack、LangGraph/Mem0/Zep/Letta、Langfuse/Phoenix/DeepEval/OpenLIT、unstructured/MinerU/docling/llama_index/FlagEmbedding/hnswlib）
> 原则：贴合现有栈（纯 Python + SQLite 单机 + 单 uvicorn worker），不引入 Postgres/Redis/ClickHouse/Celery；重依赖一律做成可选开关
> 阅读说明：各节标题标注 [已实施] / [部分实施]；与设计初稿的偏差汇总在对应节末尾的「实现说明」子节，验收与迁移说明见 §13 / §14

---

## 0. 总览

| 里程碑 | 内容 | 预计工期 |
|---|---|---|
| M0（P0） | RRF 融合、轻量文档解析、会话持久化、链路日志与成本、应用发布/分享 | 约 2 周 |
| M1（P1） | chunk 级管理、父子块、本地 reranker、任务队列、对话变量/表单、导入导出、评测闭环 | 约 4~6 周 |

明确不做（调研结论）：可视化编排画布、插件市场、多租户完整体系、双向 MCP、MinerU（Windows 不支持 Python 3.13）、unstructured（Windows 系统依赖重）、RAPTOR、Langfuse/LangSmith 自托管（重型架构/商业 license）。

### 通用改动

1. **新迁移脚本 `backend/scripts/migrate_v4.py`**（幂等，沿用 migrate_v2/v3 模式），新增列与表：
   - 列：`agent.published` / `agent.share_token` / `agent.variables_json`、`documentsegment.parent_id` / `documentsegment.level` / `documentsegment.enabled`、`evalrun.prompt_version`
   - 表（实际表名为类名小写、**无下划线**）：`conversation` / `conversationmessage` / `trace` / `llmcalllog` / `task` / `promptversion` / `evalrun`
   - SQLModel 侧 `models.py` 同步加列与新模型；`db.py` 的 `init_db()` 对新增检索相关索引补 `CREATE INDEX IF NOT EXISTS`。
2. **依赖追加**（`backend/pyproject.toml`）：
   - P0：`langgraph-checkpoint-sqlite`（版本与 langgraph 1.2.10 / langgraph-checkpoint 4.x 匹配）、`aiosqlite`、`pypdf`、`python-docx`、`python-pptx`、`openpyxl`
   - P1（可选开关）：`onnxruntime`、`FlagEmbedding`（reranker）；`deep-eval`（评测，可选）
3. **测试更新点**：每个 P0/P1 项列出受影响的现有用例与新增用例，全部跑 `pytest`（后端）与 `vitest run`（前端）验证。

---

## 1. P0-1 会话持久化 + 多轮记忆（核心，先行） [已实施]

### 1.1 现状与目标

现状：`ChatRequest.history` 由前端携带（最近 20 条），无 checkpointer、无会话表。目标：会话落库、多轮续接、断点恢复，LangGraph 官方推荐路径 `SqliteSaver`。

### 1.2 设计

**依赖**：`langgraph-checkpoint-sqlite`（`AsyncSqliteSaver`，aiosqlite）。

**表结构**（`models.py` 新增）：

```python
class Conversation(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    agent_id: int = Field(foreign_key="agent.id", ondelete="CASCADE")
    title: str = ""
    variables_json: str = "{}"        # P1-8 会话级变量
    active: bool = True               # 归档 = False
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)

class ConversationMessage(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    conversation_id: int = Field(foreign_key="conversation.id", ondelete="CASCADE")
    role: str                         # user | assistant
    content: str
    created_at: datetime = Field(default_factory=now)
```

说明：LangGraph checkpointer 自己会建 `checkpoints / checkpoint_blobs / checkpoint_writes` 表（与 SQLModel 互不干扰，`AsyncSqliteSaver.setup()` 负责建表）；`messages` 表是应用层展示/恢复快照（只存每轮 user 输入与最终 assistant 回复，不存 token 流），plan_execute 模式无顶层 messages 通道，恢复历史统一走 `_history_input`，因此 messages 表必不可少。

**checkpointer 单例**（新增 `app/core/persistence.py`）：

```python
# 模块级，单 worker 下与 engine 同生命周期
async def get_saver() -> AsyncSqliteSaver:
    # AsyncSqliteSaver.from_conn_string(DB_PATH)，首次调用 setup()
    # 注意：与 app.db 的 sqlite 文件同库；checkpoint 表由 saver 自建
```

`build_agent`（`agents/factory.py`）增加 `checkpointer=None` 参数，`compile()` 时透传；`chat.py` / `agents.py` 的调用点改走 `app.core.persistence`。

**API 变更**（`app/api/chat.py`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/conversations` | body `{agent_id}` 创建会话（返回 id/title） |
| GET | `/api/agents/{agent_id}/conversations` | 会话列表（含 updated_at、消息数），排除已归档 |
| GET | `/api/conversations/{id}/messages` | 历史消息（恢复用） |
| DELETE | `/api/conversations/{id}` | 归档：`saver.adelete_thread(str(id))` + `active=False` |
| POST | `/api/chat/{agent_id}` | body 增加 `conversation_id: int | None`；缺省自动创建会话 |

**流式接入**：

- `graph.astream(..., config={**agent_config(max_iterations), "configurable": {"thread_id": str(conversation_id)}})`。
- 同一会话并发保护：`app/api/chat.py` 增加模块级 `_conv_locks: dict[int, asyncio.Lock]`（沿用 datasets.py 的 `_lock_for` 模式），锁内跑完整个 stream。
- 每轮结束（done 事件后）：写 `messages` 两行（user 原文 + assistant 最终内容），首轮时以 user 消息前 20 字生成 title，更新 `updated_at`。
- 异常时仍写 assistant 错误行（role=assistant，前端 error 态由前端标记，不落 error 列——MVP 简化）。

**前端**（`TestChat.tsx`）：

- Agent 选择器下方加"会话"下拉（新建 / 切换 / 删除）；按当前 agent_id 拉列表。
- `streamChat` 携带 `conversation_id`；切换会话时从 `GET /api/conversations/{id}/messages` 恢复渲染。
- 删除会话用 Popconfirm；切换 Agent 时清空会话列表（复用现有行为）。

### 1.3 风险与验证

- **风险**：SQLite 并发写锁——AsyncSqliteSaver 单连接串行化 + WAL + busy_timeout 已具备；per-conversation 锁防同会话并发；多 worker 前必须迁 Postgres（不在本次范围）。
- **风险**：checkpoint 无限增长（每 super-step 快照）——P1-2 治理（见 §2.2）。
- **测试**：新增 `test_api_conversations.py`（创建/列表/归档/删除）；`test_chat_success_stream` 等改造成带 `conversation_id` 复跑两轮断言第二轮能感知第一轮上下文（用假 LLM 在 messages 中计数断言）。

### 1.4 实现说明（v2.0 偏差补充）

- checkpointer 采用 **AsyncSqliteSaver 手动连接保持**：`from_conn_string` 的 `async with` 退出会关闭底层连接（"no active connection"），改为 `aiosqlite.connect` 手动打开并保持打开（第 1 轮初版存在连接生命周期 bug，已修复）；
- 会话锁按 `(lock, loop)` 存放、事件循环变化时重建（兼容 pytest TestClient 每用例新建事件循环）；
- 归档删除除业务表 `active=False` 外，同步 `saver.adelete_thread(str(id))` 清理 checkpoint（失败仅 warning）。

---

## 2. P0-2 链路日志与成本统计 [已实施]

### 2.1 设计

**表结构**：

```python
class Trace(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    request_id: str                    # uuid4，SSE 请求级
    target_type: str                   # agent | workflow
    target_id: int
    mode: str                          # tool_calling | react | plan_execute
    status: str                        # success | failed
    error: str = ""
    total_latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0                  # 美元
    created_at: datetime = Field(default_factory=now)

class LLMCallLog(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    trace_id: int = Field(foreign_key="trace.id", ondelete="CASCADE")
    agent_id: int | None = None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: str = ""
    created_at: datetime = Field(default_factory=now)
```

**定价表**：代码常量 `COST_PER_MTOKEN: dict[str, dict[str, float]]`（按模型前缀匹配，如 `{"deepseek-chat": {"input": 0.27, "output": 1.1}, ...}`），支持 `COST_PRICING_JSON` 环境变量覆盖；模型未匹配默认 0。

**埋点**（新增 `app/core/usage.py`）：

```python
class UsageCallbackHandler(BaseCallbackHandler):
    # on_llm_start 记 model + start_time
    # on_llm_end 取 response.usage_metadata（langchain 1.x：input_tokens/output_tokens）
    # on_llm_error 记错误
    # 收集到 handler.trace 的 calls 列表
```

接入：`chat.py` / `workflows.py` 的 `astream` config 增加 `{"callbacks": [handler]}`（langgraph config 会向子图传播，workflow 子 Agent 的 LLM 调用自动计入）。SSE 结束（done/error 分支）后：写 `Trace` 一行 + 每条 `LLMCallLog`；写库失败仅 `logger.warning`，不影响主流程。

**管理端点**（新增 `app/api/observability.py`，router 挂载进 `main.py`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/observability/traces?target_type=&target_id=&page=&page_size=` | 分页列表 |
| GET | `/api/observability/traces/{trace_id}` | 详情 + llm_call_logs |
| GET | `/api/observability/summary?days=&target_id=` | 按 agent 汇总：请求数/成功数/token/成本 |

**前端**：新增 `pages/Observability.tsx`（表格：时间/目标/模式/状态/token/成本/耗时，行展开看 LLM 调用明细；顶部汇总 StatCard），`App.tsx` 导航加"观测"项（path `/observability`）。

### 2.2 风险与验证

- **风险**：callback 抛错影响主流程 → 内部全 try/except；usage_metadata 缺失（部分供应商不返回）→ 记 0 不失败。
- **测试**：`test_api_observability.py`（一次假 LLM 聊天后 trace 存在且 token 正确累计、summary 汇总正确、失败请求 status=failed）。

### 2.3 实现说明（v2.0 偏差补充）

- Trace / LLMCallLog 落库由 **chat 与 workflow 双端实现**：`api/chat.py` 的 `_persist_turn`、`api/workflows.py` 调用 `core/workflows.py` 的 `persist_workflow_trace`；usage handler 经 astream config 向子图传播，workflow 子 Agent 的 LLM 调用自动计入；
- 观测端点位于 `/api/observability/*`：`GET /traces`（分页 + target_type/target_id 过滤）、`GET /traces/{id}`（含 `llm_call_logs` 明细）、`GET /summary`（按 Agent 汇总 + totals）；
- 定价按模型前缀最长匹配，`COST_PRICING_JSON` 环境变量合并覆盖，未匹配默认 0。

---

## 3. P0-3 应用发布 / 分享 [已实施]

### 3.1 设计

**模型**：`Agent` 加列 `published: bool = False`、`share_token: str | None = None`（uuid4 hex）。

**API**（`app/api/agents.py`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/agents/{id}/publish` | published=True，无 token 则生成；返回分享 URL |
| POST | `/api/agents/{id}/unpublish` | 撤销（token 保留或清空，MVP 清空） |
| GET | `/api/share/{token}` | 元信息 `{name, description}`；无效/未发布 → 404 |
| POST | `/api/share/{token}/chat` | body `{message, history}`；校验 token 后复用 chat 逻辑（**不建会话、不持久化**），返回同款 SSE |
| POST | `/api/v1/chat/completions` | OpenAI 兼容；`model` 字段 = share_token（或 `Authorization: Bearer <token>`）；body `{messages:[{role,content}]}`；返回完整 JSON `{choices:[{message:{content}}]}`（非流式 MVP），`stream=true` 时返回 SSE `data:` 帧 |

实现要点：分享对话在 `chat.py` 内部抽 `_run_chat_stream(agent, body, persist: bool, conversation_id)`，公开端点 `persist=False`；并发保护 per-token 简单限流（进程内 `{token: last_ts}`，间隔 <500ms 拒绝，MVP 够用）。

**前端**：

- `Agents.tsx` 卡片加"发布"按钮 → 成功后 `Modal` 显示分享链接（`{origin}/share/{token}`）+ 复制按钮；已发布显示"撤销"。
- 新增 `pages/Share.tsx`：`/share/:token` 迷你聊天（无 Agent 选择/无会话列表/无工具日志详情，保留 token/plan/step 简化渲染），复用 `readSseStream`。

### 3.2 风险与验证

- **风险**：公开端点被滥用 → 单 token 并发计数 + 简单频率限制；README 注明 MVP 仅内网。
- **测试**：`test_api_share.py`（发布/撤销、无效 token 404、share chat 成功流、v1 chat/completions 非流式 JSON 断言）。

### 3.3 实现说明（v2.0 偏差补充）

- 新增 `POST /api/v1/chat/completions` OpenAI 兼容端点，**非流式 + 流式均实现**（流式返回 SSE `data:` 帧 + 末尾 `data: [DONE]`）；`model` 字段即 share_token，或 `Authorization: Bearer <token>`（model 优先），无效 401；
- 分享端点限流：进程内按 token 记录上次请求时间，间隔 **<500ms 拒绝（429）**；
- `unpublish` 同时清空 `share_token`；发布校验 provider 存在且启用。

---

## 4. P0-4 RRF 融合替换 min-max [已实施]

### 4.1 设计

- `retrieve_config` 增加 `fusion: "rrf" | "minmax"`（默认 `rrf`；已有库缺省时 `retriever` 内 `cfg.get("fusion", "rrf")`）。
- `retriever.py` 改造：

```python
def _rrf_scores(vector_scores, keyword_scores, k=60):
    # 对每路按分数降序取 rank，score = Σ 1/(k + rank)
    # 并集返回 {segment_id: score}
def _hybrid_scores(vector_scores, keyword_scores, method="rrf"):
    # method == "minmax" 走现有 min-max 0.5/0.5；否则走 _rrf_scores
```

- `dataset_retrieve` 的 `config_used` 增加 `fusion` 回显；`schemas.py` `RetrieveOut.config_used` 增加字段（optional，兼容前端类型 `RetrieveOut` 同步加）。
- 前端 `Datasets.tsx` 检索配置区加"融合方式"Select（rrf / minmax）。

### 4.2 测试更新（破坏性，必须改）

- `backend/tests/test_core_rag_retriever.py`：
  - `test_both_routes_fusion_0505`、`test_single_score_each_side_fusion` → 改为断言 rrf 结果（或显式传 `fusion="minmax"` 保持原断言 + 新增 rrf 断言：v={1:1.0,2:0.5}, k={2:1.0,3:0.5} → rrf 下 sid2 得分最高）。
  - `test_fusion_cross_blend`（期望 0.5/0.5）→ 改为 `fusion="minmax"` 显式配置或改断言。
- 新增：`test_rrf_scales_insensitive`（两路分数差 100 倍仍按 rank 融合）。

### 4.3 实现说明（v2.0 偏差补充）

- 实现为「**RRF 排名融合 + min-max 归一化到 [0,1]**」：RRF 原始分 ≈1/(60+rank)（最高约 0.033）远低于默认阈值 0.3，直接返回会导致静默空结果，故融合后再归一化与 `score_threshold` 语义对齐；
- `retrieve_config.fusion` 默认 `"rrf"`，retriever 内 `cfg.get("fusion", "rrf")` 对旧库缺省配置兜底；显式传 `"minmax"` 保留原 0.5/0.5 加权语义；
- `POST /api/datasets/{id}/retrieve` 的 `config_used` 回显 `fusion`。

---

## 5. P0-5 轻量文档解析（txt/md 之外） [已实施]

### 5.1 设计

- `ALLOWED_EXTS` 增加 `{".pdf", ".docx", ".pptx", ".xlsx"}`（`app/api/datasets.py`）。
- 新增 `app/core/rag/extractors.py`：

```python
def extract_text(filename: str, raw: bytes) -> str:
    # 按扩展名惰性 import（不常驻内存）：
    # .pdf   → pypdf PdfReader 逐页 get_text
    # .docx  → python-docx 段落 + 表格
    # .pptx  → python-pptx slide 文本
    # .xlsx  → openpyxl 单元格（行内 tab 拼接、行间 \n）
    # 统一返回纯文本；解析异常 raise ValueError（中文错误信息）
def has_meaningful_text(text: str, threshold: float = 0.5) -> bool:
    # 有效字符（非空白/替换符）占比过低 → 判定扫描版/乱码
```

- `upload_document`：读取 raw 后先 `extract_text` 得到 content（UTF-8 解码逻辑仅保留给 txt/md）；`has_meaningful_text` 为 False → `HTTPException(400, "疑似扫描件或无文本层，暂不支持 OCR")`。文件仍原样落盘，`size_bytes` 按原始字节。
- 前端 `Datasets.tsx`：`Upload.Dragger` 的 `accept` 与提示文案加 `pdf/docx/pptx/xlsx`；`handleUpload` 的扩展名校验同步放宽。
- 文档说明：解析产物与 txt 完全同管线（清洗→切分→索引），无新增索引逻辑。

### 5.2 风险与验证

- **风险**：pypdf 对部分 PDF 提取乱码 → `has_meaningful_text` 兜底报 400（文档级 failed 由现有错误路径接管）；docx/pptx 体积大但文本少 → 20MB 限制按原始字节，合理。
- **测试**：`test_api_datasets.py` 新增（用 `python-docx`/`pypdf` 在内存构造真实 docx/pdf 字节 → 上传 → 断言 content 包含关键文本、status=ready；空文本 PDF → 400）。

### 5.3 实现说明（v2.0 偏差补充）

- `has_meaningful_text`（非空白/替换符占比 ≥0.5）**仅对 pdf/docx/pptx/xlsx 生效**；txt/md 保持原有「utf-8→gbk 回退解码 + failed 语义」，不做扫描件判定。

---

## 6. P1-1 chunk 级管理（启停/删除） [已实施]

### 6.1 设计

- `DocumentSegment` 加列 `enabled: bool = True`（migrate_v4）。
- `schemas.py` 新增 `SegmentUpdate {enabled}`。
- API（`app/api/datasets.py`）：
  - `PATCH /api/datasets/{ds}/segments/{seg_id}`：`enabled` 启停（锁内执行）。
  - `DELETE /api/datasets/{ds}/segments/{seg_id}`：删 segment + 对应 keywordindex 行；重算 `doc.chunk_count` 与 `refresh_dataset_stats`。
- `retriever.py` 检索过滤：
  - vector 路：`select(DocumentSegment.id, DocumentSegment.embedding)` 加 `DocumentSegment.enabled.is_(True)`（join 已存在）。
  - keyword 路：`select(KeywordIndex.segment_id, ...)` join 链追加 `join(DocumentSegment, DocumentSegment.id == KeywordIndex.segment_id)` + `DocumentSegment.enabled.is_(True)`。
- 前端 `Datasets.tsx`：新增"切片"Tab（现有 `GET /segments` 分页接口已有），行内启用 Switch + 删除按钮（Popconfirm）。

### 6.2 风险与验证

- **风险**：P1-2 父子块下删除子段会使父块命中数变化 → 合并阈值按"剩余命中"统计，天然兼容。
- **测试**：`test_api_datasets.py` 新增（启停后 keyword/vector 检索均不返回禁用段；删除段后 chunk_count 与统计回落）。

### 6.3 实现说明（v2.0 偏差补充）

- `GET /api/datasets/{id}/segments` 列表**未回传 `enabled` 字段**（前端本地兜底 true），启停状态经 `PATCH /api/datasets/{id}/segments/{seg_id}` 单独维护；
- 删除段会**级联删除其子段**（父子块场景：删父块连带删全部子块及其 keywordindex），随后重算 `doc.chunk_count` 与库级统计；
- 检索侧 keyword 路经 join 段表过滤 `DocumentSegment.enabled`，vector 路直接过滤 enabled，禁用段两路均不命中。

---

## 7. P1-2 知识库父子块（检索质量质变，性价比最高） [已实施]

### 7.1 设计

**表**：`DocumentSegment` 加列 `parent_id: int | None`（自引用 FK `documentsegment.id`，ondelete CASCADE）、`level: int = 0`（0=父块，1=子块）。

**索引改造**（`indexer.py` 的 `_do_index`）：

1. 先按父级配置切父块：`chunk_size = max(1200, 2 * 子块大小)`，separators 用段落级（`\n\n`、`\n`）——仅当 `index_config.parent_chunk.enabled`（新配置键，默认开但可关）时启用；关闭时保持现状单层。
2. 每个父块内再按 `chunk_size/overlap` 切子块（复用 `split_text`，separators 用库级）。
3. 入库：父块行 `level=0`（`embedding=NULL`，**不写关键词倒排**，避免检索直接命中父块）；子块行 `level=1`、`parent_id=父块行 id`，照旧 embedding + 关键词。`position`：父块按 0..N-1，子块用全局顺序号（与现在一致）。
4. `doc.chunk_count` = 子块数；`dataset.segment_count` = 子块数（父块不计入，避免统计/检索语义混淆——文档明确）。

**检索改造**（`retriever.py`）：

```
召回（keyword/vector/hybrid，现有逻辑，仅限 level=1 且 enabled）
→ 融合 → 截断 top_n（retrieve_config.parent_backfill.top_n，默认 30）
→ [P1-3 rerank 若启用]
→ 父块回填（retrieve_config.parent_backfill.enabled 默认 False）：
    统计命中子段按 parent_id 分组，组内命中数 ≥ min_hits（默认 2）时，
    用父块 content 替换该组全部子段（chunk_index 取组内最小子段 index），
    分数取组内最高分
→ 阈值过滤 → sort desc → 截断 top_k（现有逻辑不变）
```

`retrieve_config` 新键：`parent_backfill: {"enabled": false, "min_hits": 2, "top_n": 30}`。

**前端**：`Datasets.tsx` 检索配置 Collapse 加"父块回填"开关 + min_hits；`index_config` 编辑区加 `parent_chunk.enabled` 开关。

### 7.2 风险与验证

- **风险**：父块回填使返回文本变长 → 阈值/截断需抽测；`parent_backfill` 默认关闭，逐步开。
- **风险**：`doc_hash` 幂等语义不变（按子块 content 哈希），重建安全。
- **测试**：`test_core_rag_indexer.py` 新增（两级切分断言：父块数/子块数/父子关系/parent_id 正确；父块无 embedding 无关键词）；`test_core_rag_retriever.py` 新增（构造两子段同父 → min_hits=2 时返回父块文本；min_hits=3 时不回填）。

### 7.3 实现说明（v2.0 偏差补充）

- `index_config.parent_chunk` 与 `retrieve_config.parent_backfill` **默认均关闭**（保证既有行为与测试稳定，开启需显式配置）；
- 父块**不写向量/关键词**（embedding NULL、不入倒排），检索只召回 level=1 且 enabled 的子段；
- `doc.chunk_count` **只计 level=1 子段**；`dataset.segment_count` **维持全量计数**（含父块，与设计初稿"父块不计入"不同）；
- 父块回填发生在 rerank **之前**（顺序：融合 → 父块回填 → rerank → 阈值过滤 → sort → top_k）；
- 父块回填对 **keyword / vector 单路**检索同样生效（不限 hybrid）。

---

## 8. P1-3 本地 BGE-reranker [已实施]

### 8.1 设计

**依赖**：`onnxruntime` + `FlagEmbedding`（`FlagReranker`），模型文件下载到 `RAG_FILES_DIR/reranker/` 或环境变量 `RERANKER_MODEL_DIR`（默认 `data/reranker`）。模型默认 `bge-reranker-v2-m3`（多语言），可选 `bge-reranker-base`（中英更小）。

**配置**：`retrieve_config.rerank` 占位字段重新定义（原 provider_id/model_name 弃用）：

```jsonc
"rerank": { "enabled": false, "model": "bge-reranker-v2-m3", "top_n": 30 }
```

**实现**（新增 `app/core/rag/reranker.py`）：

```python
@lru_cache  # 按模型名进程内单例，复用 embeddings.py 的缓存模式
def get_reranker(model: str) -> FlagReranker:
    # 首次加载 ~1-2s（CPU），懒加载；加载失败抛 ValueError（中文报错）

def rerank(query: str, items: list[dict], top_n: int, keep: int) -> list[dict]:
    # 对前 top_n 条 (query, content) 打分（sigmoid 后 [0,1]）
    # 按 rerank 分降序取 keep 条，score 字段替换为 rerank 分数
    # 每项 source 追加 "+rerank"
```

**接入**（`retriever.py`）：融合截断后、父块回填前执行；启用条件 `cfg.rerank.enabled` 且库 `indexing_technique == "high_quality"`（economy 库也允许——rerank 不依赖向量，但 MVP 仅对 hybrid/vector 语义生效，文档说明 keyword 路亦可）。模型加载失败 → 记 warning 并跳过 rerank（不阻塞检索）。

**前端**：`Datasets.tsx` 检索配置加 rerank 开关 + 模型 Select（两个内置选项）。

### 8.2 风险与验证

- **风险**：首次下载模型体积大（v2-m3 fp32 ~2GB，量化后 ~500MB）→ 文档给出 `huggingface-cli` 预下载指引；Windows+Py3.13 的 onnxruntime wheel 成熟，FlagEmbedding 的 torch 依赖需实测。
- **风险**：内存占用（单例常驻）→ 默认关闭，按需开。
- **测试**：monkeypatch `get_reranker` 为假模型（确定性打分），断言 rerank 后排序与 score 替换、enabled=False 时不触发。

### 8.3 实现说明（v2.0 偏差补充）

- 模型目录环境变量 `RERANKER_MODEL_DIR`（默认 `backend/data/reranker`），默认模型 `RERANKER_MODEL`（默认 `bge-reranker-v2-m3`），需 `huggingface-cli` 预下载到 `<RERANKER_MODEL_DIR>/<model>/`；
- 模型缺失/加载失败**降级跳过 rerank**（warning，不阻塞检索）；
- `retrieve_config.rerank` 原 `provider_id` / `model_name` 占位**废弃**，新结构 `{enabled, model, top_n}`；
- rerank 仅判断 `rerank.enabled`，对 keyword / vector / hybrid 单路均生效（不校验索引技术与检索方式）。

---

## 9. P1-4 任务队列 / 异步执行 [已实施]

### 9.1 设计

**表**：

```python
class Task(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    type: str                    # index_doc | index_dataset | eval_run
    status: str = "pending"      # pending | running | succeeded | failed
    payload_json: str = "{}"     # 如 {"dataset_id": 1, "doc_id": 2}
    result_json: str = ""        # 完成结果摘要
    error: str = ""
    created_at: datetime = Field(default_factory=now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
```

**实现**（新增 `app/core/tasks.py`）：

- 进程内 `asyncio.Queue[Task]` + 启动时 `asyncio.create_task(worker())`（在 `main.py` lifespan 内启动/取消）。
- `enqueue(task)`：先写 DB（pending）再入队；worker 取出后置 running → 按 type 分发（复用 `_run_index` / `_run_index_docs` / eval）→ succeeded/failed 落库。
- 重启恢复：lifespan 启动时把遗留 `pending/running` 置 `failed`（error="服务重启中断"）。
- 防重入：队列内同 dataset 的任务由现有 `_dataset_locks` 兜底串行化。

**API**（`app/api/datasets.py` / `app/api/tasks.py`）：

- 上传/文本创建/reindex 增加 `?async=true` 分支：返回 `{task_id}`（同步模式保持现状，兼容现有测试与前端）。
- `GET /api/tasks/{task_id}`：状态查询；`GET /api/tasks?status=` 列表。

**前端**：`Datasets.tsx` 上传/重建改异步（默认 `async=true`），按钮 loading 改为轮询任务状态 + 完成后刷新文档列表。

### 9.2 风险与验证

- **风险**：进程内队列重启丢失 → DB 状态兜底（重启置 failed）；内存增长（任务量大时）→ MVP 限制队列长度 1000。
- **测试**：`test_api_tasks.py`（enqueue→worker 完成后状态 succeeded；payload 执行索引后 chunk_count 正确；重启置 failed 逻辑单测）。

### 9.3 实现说明（v2.0 偏差补充）

- TaskWorker **懒启动**：首次 `enqueue` 自动 `ensure_started()` 挂起 worker，**无需改 main lifespan**（跨事件循环自动按新 loop 重建）；
- 启动时把遗留 `pending/running` 任务置 `failed`（error="服务重启中断"）；
- 上传 / 文本创建 / 单文档重建 / 全库重建支持 `?async=true` 返回 `{task_id}`；查询端点为 `GET /api/tasks`（?status= 过滤，默认 limit=20）与 `GET /api/tasks/{task_id}`；
- 任务类型 `index_doc` / `index_dataset` / `eval_run`，handler 经 `register_handler` 注册、动态 import 复用 datasets / eval 逻辑（避免循环依赖）。

---

## 10. P1-5 对话变量 / 表单（用户交互） [已实施]

### 10.1 设计

**模型**：`Agent` 加列 `variables_json: str = "[]"`：

```jsonc
[{"name": "customer_name", "label": "客户名", "type": "text", "required": true,
  "options": []}]
// type: text | textarea | number | select（select 时 options 必填）
```

**后端**：

- `AgentOut` / `AgentCreate` / `AgentUpdate` 加 `variables: list[dict] = []`（JSON 序列化落 `variables_json`）。
- `chat.py` 流程：`ChatRequest` 加 `variables: dict = {}`；会话持久化后（P0-1 的 `Conversation.variables_json`）合并变量；构建 system_prompt 时：
  - 若 prompt 含 `{变量名}` 占位符 → `str.format` 替换（缺值且 required → 422 中文报错）；
  - 否则追加段落 `\n\n当前用户变量：\n- 变量名: 值`。
- 分享端点（P0-3）同样接收 variables。

**前端**：

- `Agents.tsx` 编辑弹窗加"对话变量"动态编辑器（行：name/label/type/required/options，antd Form.List）。
- `TestChat.tsx`：当前会话无 variables 记录时，发送前弹出变量表单 Modal（按 `GET /api/agents/{id}` 的 variables 渲染 Input/Select/TextArea）；提交后存入会话并随请求携带。
- `Share.tsx` 同步支持。

### 10.2 风险与验证

- **风险**：占位符替换用 `str.format` 需转义 prompt 中既有 `{}` → 仅当变量非空时才执行替换，并捕获 ValueError 降级为追加段落。
- **测试**：`test_api_agents.py` / `test_api_share.py` 新增（变量注入 prompt 断言、缺 required 422、select 校验）。

### 10.3 实现说明（v2.0 偏差补充）

- 变量优先级：`body.variables` 为基础 → 会话 `variables_json` 非空则**覆盖**（`chat.py._merge_variables`）；
- 占位符替换失败（prompt 自带未配对花括号等）**降级为追加「当前用户变量」段落**，不报错；
- `agents.py` 的 create / update 已补 variables 持久化（写入 `Agent.variables_json`）；会话级变量在首轮携带时写回 `Conversation.variables_json`；
- 必填缺失返回 422 中文（`缺少必填变量: ...`）。

---

## 11. P1-6 Agent / Workflow 导入导出 [已实施]

### 11.1 设计

**导出格式**（`GET /api/agents/{id}/export`）：

```jsonc
{
  "schema_version": 1,
  "type": "agent",
  "name": "...", "description": "...", "system_prompt": "...",
  "reasoning_mode": "tool_calling",
  "variables": [...],
  "max_iterations": 10, "temperature": null, "reasoning_effort": null,
  "provider": {"name": "...", "base_url": "...", "model_name": "...", "provider_type": "..."},
  "tools": [{"name": "...", "tool_type": "builtin", "config_json": {...}}, ...]
}
```

- Workflow 导出同构：`type: "workflow"` + `orchestrator: <agent 导出>`（仅元信息）+ `children: [<agent 导出>]`。
- 决策：**工具定义随包导出**（builtin 代码、mcp url、openapi spec）；dataset 工具导出 `dataset_id` 引用，导入时校验目标库存在。

**导入**（`POST /api/agents/import`、`POST /api/workflows/import`）：

1. 校验 `schema_version`；2. Provider 按 `(base_url, model_name, provider_type)` 匹配，无则 409 提示"请先配置对应模型"；3. 工具按 `(name, tool_type)` 去重导入（已有则复用）；4. dataset 工具校验 dataset 存在；5. 创建 Agent/Workflow。整体单事务，任一步失败回滚。

**前端**：`Agents.tsx` / `Workflows.tsx` 卡片区加"导出（下载 JSON）"按钮与"导入（文件选择）"按钮。

### 11.2 风险与验证

- **风险**：API key 不随导出（只导出名称/URL/模型，导入后需在模型管理补 key——文档明确）。
- **测试**：`test_api_import_export.py`（导出→删→导入 往返断言配置一致；provider 缺失 409；工具重名复用）。

### 11.3 实现说明（v2.0 偏差补充）

- 导出**不含 api_key**（provider 仅 name/base_url/model_name/provider_type，导入后需在模型管理补 key）；
- 导入时 Provider 按 `(base_url, model_name, provider_type)` 匹配，未找到 409 中文提示；工具按 `(name, tool_type)` 去重复用（已有则不更新配置）；dataset 工具校验目标库存在（400）；
- Workflow 导入**按 Agent 名匹配现有 Agent，不重建 Agent**（未找到 409，同名多个 400）；导出仅含编排器/子 Agent 元信息 + 工具按 (name, tool_type) 去重列表；
- Agent 导入单事务：任一步失败整体回滚（含已 flush 的新建工具）。

---

## 12. P1-7 评测闭环 + prompt 版本 [部分实施]

### 12.1 设计

**表**：

```python
class PromptVersion(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    agent_id: int = Field(foreign_key="agent.id", ondelete="CASCADE")
    version: int
    content: str
    variables_json: str = "[]"
    note: str = ""
    created_at: datetime = Field(default_factory=now)

class EvalRun(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    agent_id: int = Field(foreign_key="agent.id", ondelete="CASCADE")
    judge_provider_id: int | None = None
    status: str = "pending"        # 复用 tasks.py 队列执行
    dataset_json: str = "[]"       # [{question, reference?}]
    scores_json: str = "[]"        # [{question, score, latency_ms, reply, error?}]
    created_at: datetime = Field(default_factory=datetime.now)
```

**prompt 版本**：`POST /api/agents/{id}/prompts`（保存当前 system_prompt 为快照，version 自增）；`GET /api/agents/{id}/prompts` 列表；`POST /api/agents/{id}/prompts/{v}/compare`（见下）。MVP **不做线上 A/B 路由**，只做快照 + 评测对比。

**评测**：

- `POST /api/eval-runs`：body `{agent_id, judge_provider_id?, items: [{question, reference?}]}`（≤100 条），创建 `eval_run`（pending）并入任务队列（P1-4 的 tasks）。
- worker 执行：逐条 `build_agent(...).ainvoke(agent_input(...))`（无会话）；LLM-as-judge：固定 judge provider（缺省=该 agent 的 provider），提示词给问题/参考/回答 → 输出 `{"score": 0-10, "reason": "..."}`（结构化输出，复用 `_structured_chain` 的容错解析思路）。
- `GET /api/eval-runs/{id}`：状态 + 逐题结果 + 汇总（均分/通过率）。
- `POST /api/agents/{id}/prompts/{version}/compare`：用历史 prompt 版本跑同一评测集，返回两版分数对比（同 eval-run 机制，`prompt_override` 参数传入）。
- DeepEval 为可选增强（README 注明：需要 G-Eval/RAGAS 等指标时引入，纯库零部署），MVP 自写 judge 提示词零依赖。

**前端**：`Agents.tsx` 卡片加"评测"入口 → Modal（上传 CSV `question,reference` 两列 / 手动粘贴 → 运行 → 进度轮询 → 结果表格 + 均分）；prompt 版本列表 + "用此版本对比评测"按钮。

### 12.2 风险与验证

- **风险**：评测烧 token → 单次上限 100 条、并发 1、judge 固定模型保证一致性。
- **测试**：`test_api_eval.py`（假 LLM 下 eval-run 全流程：状态流转、scores_json 生成、judge 提示词含参考内容断言）。

### 12.3 实现说明（v2.0 偏差补充）

- `EvalRun` 增加 `prompt_version` 列（migrate_v4 同步新增列），compare 通过该列标记历史版本；
- judge 为 **LLM-as-judge 自写提示词**（固定输出 `{"score": 0-10, "reason"}`，JSON 容错解析，零依赖，**未引入 DeepEval**）；
- compare 实现为「**历史版本单组评测**」：`POST /api/agents/{id}/prompts/{version}/compare` 创建一次带 `prompt_version` 的 eval-run 复用队列执行，**非并排 A/B UI**；
- 前端已提供 CSV 粘贴 + 进度轮询 + 结果表格（均分/逐题明细）；
- 单次评测 ≤100 条，队列串行执行，单题失败记 error 继续，全部完成后回写状态。

---

## 13. 实施顺序与验收

| 顺序 | 项 | 验收标准 | 状态（用例文件） |
|---|---|---|---|
| 1 | P0-4 RRF | 旧用例全部按新语义通过；hybrid 检索顺序合理 | ✅ `test_core_rag_retriever.py` |
| 2 | P0-5 文档解析 | 上传 docx/pdf/pptx/xlsx 文本正确入库可检索；扫描件 400 | ✅ `test_api_datasets.py` |
| 3 | P0-1 会话持久化 | 两轮对话续接感知上文；刷新页面恢复历史；会话可归档删除 | ✅ `test_api_conversations.py`、`test_api_regression.py` |
| 4 | P0-2 日志成本 | 每次 chat/workflow 产生 trace+llm_call_log；summary 汇总正确 | ✅ `test_api_observability.py` |
| 5 | P0-3 发布分享 | 分享链接免登录可用；v1/chat/completions 兼容 curl | ✅ `test_api_share.py` |
| 6 | P1-1 chunk 管理 | 禁用的段不出现在 keyword/vector 检索结果 | ✅ `test_api_datasets.py` |
| 7 | P1-2 父子块 | 构造用例：同父两子段命中 → 返回父块全文 | ✅ `test_core_rag_indexer.py`、`test_core_rag_retriever.py` |
| 8 | P1-3 reranker | 开关开启后排序改变且 score 为 rerank 分 | ✅ `test_core_rag_retriever.py` |
| 9 | P1-4 任务队列 | 异步上传返回 task_id，轮询到 succeeded 后文档可检索 | ✅ `test_api_tasks.py` |
| 10 | P1-5 变量表单 | 变量注入 prompt；required 缺失 422 | ✅ `test_api_agent_variables.py`、`test_api_conversations.py` |
| 11 | P1-6 导入导出 | 导出→导入往返配置一致；缺 provider 409 | ✅ `test_api_import_export.py` |
| 12 | P1-7 评测 | 假 LLM 全流程通过；真实评测 ≤100 条不阻塞主服务 | ✅ `test_api_eval.py` |

**验收结果（2026-08-09，v2.0）**：12 项全部通过 ✅。统计：后端 `uv run --project backend pytest`（backend 目录）**318 个用例通过**；前端 `npm test`（frontend 目录，即 vitest run）**47 个用例通过**。

## 14. 数据库迁移说明

`migrate_v4.py` 幂等脚本覆盖（沿用 migrate_v2/v3 模式，可重复执行）：

- **列**：Agent 三列（`published` / `share_token` / `variables_json`）、DocumentSegment 三列（`parent_id` / `level` / `enabled`）、**EvalRun 新增 `prompt_version` 列**（P1-7 compare 用）；
- **表**：7 张新表，表名按 SQLModel 实际生成（类名小写、**无下划线**）：`conversation` / `conversationmessage` / `trace` / `llmcalllog` / `task` / `promptversion` / `evalrun`；
- **索引**（均 `CREATE INDEX IF NOT EXISTS`，`init_db()` 与脚本覆盖一致）：`idx_conversation_agent_id`、`idx_conversationmessage_conversation_id`、`idx_trace_target`（`trace(target_type, target_id)`）、`idx_trace_created_at`、`idx_task_status`、`idx_promptversion_agent_id`、`idx_evalrun_agent_id`、`idx_documentsegment_parent_id`。

新库由 `init_db()` 的 `create_all` 直接建表，脚本仅服务已有库。运行方式（项目根目录）：

    uv run --project backend python backend/scripts/migrate_v4.py
