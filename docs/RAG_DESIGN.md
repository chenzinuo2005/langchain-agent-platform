# RAG 功能设计文档（Agent 搭建平台）

> 版本：v1.0（2026-08-07）
> 基线代码：`D:\LangChain\project`（FastAPI + LangChain 1.3 + LangGraph + SQLite，前端 React 18 + antd 5）
> 参考实现：Dify（langgenius/dify main 分支 `api/core/rag/`）
> 本文档由 3 个并行子 Agent 分头设计（数据层 / 检索链路 / API 与前端），此处为综合裁决后的最终版。

---

## 0. 决策总表

| # | 决策点 | 结论 |
|---|--------|------|
| D1 | 索引技术 | `economy`（仅关键词/jieba）与 `high_quality`（向量+关键词双路）并存，**按库配置**；MVP 默认 `high_quality`，embedding 不可用时降级 `economy` |
| D2 | Embedding 来源 | **复用 `Provider` 表**（OpenAI 兼容 `/v1/embeddings`），Dataset 存 `provider_id + embedding_model` 覆盖，零新增配置体系 |
| D3 | 向量存储 | **Segment 表内 BLOB（float32 × dim）** + 纯 Python numpy 余弦全表扫描；接口层隔离（`core/rag/store.py`），未来可换 sqlite-vec/pgvector；**不引入编译扩展**（Windows 部署风险） |
| D4 | 关键词检索 | 行式倒排表 `keyword_index` + jieba 分词；命中集内算 BM25 |
| D5 | 检索方法 | MVP 实现 `keyword` / `vector` / `hybrid` 三种；默认 `hybrid`（双路召回 → 加权融合） |
| D6 | 重排 | MVP 用 **weighted 融合**（向量 0.5 + BM25 0.5，免外部模型）；rerank 模型留 `RerankRunnerFactory` 适配器接口（Jina 风格 `/v1/rerank`），OpenAI 官方无 `/rerank` 端点，不依赖 |
| D7 | 切分 | 字符计数（默认 chunk 600 字符 / overlap 60），中文感知分隔符；token 计数留待接 tiktoken 后 |
| D8 | 父子块 | **MVP 不做**（表结构也不建），P1 再评估 |
| D9 | 索引执行 | **同步索引 + `asyncio.to_thread`**，进程内按 dataset_id 的 `asyncio.Lock` 串行化；不建任务队列 |
| D10 | 上传 | 文件用 multipart（≤20MB，txt/md），纯文本用 JSON（≤100KB） |
| D11 | SSE 扩展 | 新增 `kb_retrieval` 事件；检索工具名约定 `kb_search_<dataset_id>`；`tool_result` 照旧透传 |
| D12 | 级联删除 | 应用层显式级联（沿用现有风格），`PRAGMA foreign_keys=ON` 双保险 |

---

## 1. 表结构设计（新增 5 张表，写入 `models.py` 末尾）

> 约定：沿用现有风格——自增 `id`、`datetime.now(timezone.utc)`（复用 `models.py` 的 `now()`）、JSON 一律 TEXT 列 + `json.dumps/loads`。

### 1.1 `Dataset` 知识库

| 列 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `id` | INTEGER PK | 自增 | |
| `name` | TEXT NOT NULL | | 展示名（同步生成工具描述用） |
| `description` | TEXT NOT NULL | `""` | |
| `indexing_technique` | TEXT NOT NULL | `"high_quality"` | `economy`(仅关键词) \| `high_quality`(向量+关键词) |
| `provider_id` | INTEGER NOT NULL | | FK→`provider.id`（embedding 服务，复用现有 Provider 表） |
| `embedding_model` | TEXT NOT NULL | | 如 `text-embedding-v3` / `bge-m3`；可覆盖 provider.model_name |
| `embedding_dim` | INTEGER NOT NULL | `0` | 首次索引后回填，检索时校验维度一致性 |
| `index_config` | TEXT NOT NULL | `"{\"chunk_size\":600,\"chunk_overlap\":60,\"separators\":[\"\\n\\n\",\"\\n\",\"。\",\"！\",\"？\",\"；\",\"，\",\"、\",\" \",\"\"]}"` | 切分配置 JSON |
| `retrieve_config` | TEXT NOT NULL | `"{\"search_method\":\"hybrid\",\"top_k\":5,\"score_threshold\":0.3,\"rerank\":{\"enabled\":false,\"provider_id\":null,\"model_name\":null}}"` | 检索默认配置 JSON |
| `status` | TEXT NOT NULL | `"none"` | `none` \| `indexing` \| `ready` \| `failed`（文档状态聚合） |
| `doc_count` | INTEGER NOT NULL | `0` | |
| `segment_count` | INTEGER NOT NULL | `0` | |
| `created_at` | DATETIME | `now()` | |

### 1.2 `Document` 文档（表名用 `DatasetDocument` 避免与 langchain Document 混淆）

| 列 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `id` | INTEGER PK | 自增 | |
| `dataset_id` | INTEGER NOT NULL | | FK→`dataset.id`，建索引 |
| `name` | TEXT NOT NULL | | 文件名/标题 |
| `source_type` | TEXT NOT NULL | `"upload"` | `upload` \| `text` |
| `content` | TEXT NOT NULL | `""` | 解析后的纯文本（MVP 直接存正文，简化重建与预览） |
| `status` | TEXT NOT NULL | `"pending"` | `pending` \| `indexing` \| `ready` \| `failed` |
| `error` | TEXT NOT NULL | `""` | 失败原因 |
| `enabled` | BOOLEAN NOT NULL | `True` | 文档级启停（D6：不做 chunk 级） |
| `chunk_count` | INTEGER NOT NULL | `0` | |
| `size_bytes` | INTEGER NOT NULL | `0` | |
| `created_at` | DATETIME | `now()` | |

### 1.3 `DocumentSegment` 切片

| 列 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `id` | INTEGER PK | 自增 | |
| `dataset_id` | INTEGER NOT NULL | | 检索过滤键，建索引 |
| `document_id` | INTEGER NOT NULL | | FK→`datasetdocument.id` |
| `index_node_id` | TEXT NOT NULL | | uuid4（对齐 Dify 命名，向量/关键词表的外键键） |
| `doc_hash` | TEXT NOT NULL | | sha256(content)，幂等与增量对比 |
| `content` | TEXT NOT NULL | | 切片正文 |
| `position` | INTEGER NOT NULL | `0` | 文档内顺序号 |
| `token_count` | INTEGER NOT NULL | `0` | 估算（MVP 字符数÷1.3 近似，接 tiktoken 后精确） |
| `embedding` | BLOB NULL | `None` | float32 数组 `struct.pack`；economy 库恒 NULL |
| `hit_count` | INTEGER NOT NULL | `0` | 检索命中累计（预留） |
| `created_at` | DATETIME | `now()` | |

### 1.4 `KeywordIndex` 关键词倒排表

| 列 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `id` | INTEGER PK | 自增 | |
| `dataset_id` | INTEGER NOT NULL | | |
| `document_id` | INTEGER NOT NULL | | 文档级删除免 JOIN |
| `segment_id` | INTEGER NOT NULL | | |
| `keyword` | TEXT NOT NULL | | jieba 提取，**入库 `.lower()` 归一化** |
| `tf` | INTEGER NOT NULL | `1` | 段内词频 |
| | | | UNIQUE(dataset_id, segment_id, keyword) |

### 1.5 `RerankProvider` —— **MVP 不建表**，rerank 配置仅 `retrieve_config.rerank` 占位

---

## 2. 索引管道（`core/rag/` 新目录）

```
core/rag/
├── splitter.py       # 中文感知切分器（RecursiveCharacterTextSplitter 等价实现）
├── embeddings.py     # build_embeddings + CacheEmbedding（复用 llm_factory）
├── keyword.py        # jieba 提取 + 倒排写入 + BM25 打分
├── store.py          # 向量存取唯一接口（BLOB/numpy，隔离未来换 sqlite-vec）
├── indexer.py        # 文档 → 切分 → embedding/关键词 → 入库（同步，to_thread 调用）
├── retriever.py      # 召回 + 融合 + 后处理（RetrievalService 等价）
└── dataset_tool.py   # StructuredTool 包装，接入 load_tools_context
```

### 2.1 数据处理流

```
POST /api/datasets/{id}/documents/upload|text
  ├─ 落库 DatasetDocument(status=pending)          [事务 A，快速返回]
  └─ asyncio.to_thread(index_document)             [内部自开独立 Session]
       ├─ 1. 提取：txt/md 直读；text 模式用 content
       ├─ 2. 清洗：去首尾符号/空白
       ├─ 3. 切分：按 index_config（separators / chunk_size / overlap）
       ├─ 4. 逐段：index_node_id=uuid4、doc_hash=sha256(content)、position 递增
       ├─ 5. [事务 B] 原子替换该文档全部索引：
       │      DELETE segments/keyword WHERE document_id=?   （embedding 在 segment 行内随删）
       │      INSERT 新 segments
       │      → high_quality: 调 embedding（批 32~64）→ 写 embedding BLOB
       │      → 所有库: jieba 每段 top10 词+tf → 批量写 keyword_index
       └─ 6. status=ready；更新 Dataset.doc_count/segment_count/status
```

**幂等**：以 `document_id` 为边界"先删后插"整文档替换；重复触发安全。
**并发防护**：进程内 `asyncio.Lock` 按 dataset_id 串行化重建；embedding 网络调用期间**不持写锁**（先拉完再一次性写库，写窗口毫秒级）。
**失败语义**：status=failed + error 字段；事务 B 回滚不残留半成品 chunk。

### 2.2 切分器要点

- 分隔符：`["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]`，keep_separator=True（句末标点随 chunk 保留）
- 长度：**字符计数**（中文 1 字 ≈ 1.3 token 折算进 token_count）；默认 chunk_size=600 / overlap=60（≈400 token，接近 Dify automatic 500）
- 范围校验：chunk_size 50~4000（对齐 Dify `INDEXING_MAX_SEGMENTATION_TOKENS_LENGTH` 约束）

### 2.3 Embedding 要点

- `llm_factory.py` 新增 `build_embeddings(base_url, api_key, model_name, ...)`，lru_cache 复用，`normalize_base_url` 自动补 `/v1`（`/v1/embeddings` 即 OpenAI 兼容标准路径）
- `CacheEmbedding`：进程内 LRU（key=md5(model+text)，容量 ~20k 条），批量调用前去重
- 索引时手动归一化 `vec/||vec||`，检索余弦=点积，不依赖模型是否归一化
- **全站维度一致性**：Dataset.embedding_dim 首建后回填，检索时校验，切换模型触发重建

### 2.4 关键词索引要点

- 索引期：每 chunk jieba `extract_keywords(top10)` → 逐词写 `keyword_index`（tf=段内频次，lower 归一化）
- 内置中文停用词表（可移植 Dify `stopwords.py`）
- 检索期：jieba 提取 query 词（top20）→ SQL 倒排命中段集合 → **命中集内** BM25 打分

---

## 3. 检索链路（`core/rag/retriever.py`）

```
retrieve(dataset, query, overrides...)
  ├─ keyword 路: jieba → 倒排 → BM25            ┐
  ├─ vector 路: embed_query → numpy 余弦全表扫描  ┘ 双路并行（线程池）
  ├─ 融合: HybridMerger
  │     去重: 按 doc_id(segment) 保留最高分
  │     final = w_v × norm(cosine) + w_k × norm(bm25)   # 默认 w_v=0.5, w_k=0.5
  ├─ DataPostProcessor: score_threshold 过滤 → sort desc → top_n
  └─ format: [{doc_id, content, score, document_name, chunk_index, source}]
```

- **召回放大**：双路各取 `top_k×2` 再融合截断
- **threshold 语义**：融合后分数的绝对下界；MVP 默认 0.3，`None` 表示不过滤
- **性能上限**：numpy 全表扫描限 5 万 chunk（1024 维 float32 ≈ 200MB，~0.6s）；超出告警引导换 sqlite-vec/外部向量库。**反序列化必须 `numpy.frombuffer` 零拷贝，禁止 JSON 存向量**
- 检索纯内存 + 只读 DB 一次，不产生写竞争

### 3.1 检索结果（返回给 LLM 的 context 文本）

```
[1] score=0.87  来源: 产品手册.md#12  (知识库: 内部资料)
    文本内容……
[2] score=0.71  来源: FAQ.docx#5  (知识库: 内部资料)
    ……
```

---

## 4. 后端 API 设计（`app/api/datasets.py`，前缀 `/api/datasets`）

### 4.1 端点总览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/datasets` | 列表（含聚合计数 + 被 Tool 引用信息，仿 tools.list_tools） |
| POST | `/api/datasets` | 创建 |
| GET | `/api/datasets/{id}` | 详情 |
| PATCH | `/api/datasets/{id}` | 改名/改配置（改 index_config 提示需重建） |
| DELETE | `/api/datasets/{id}` | 删除（校验被 Tool 引用，仿 tools.py:84；级联删 segments/keywords/文档） |
| POST | `/api/datasets/{id}/reindex` | 全库重建 |
| GET | `/api/datasets/{id}/documents` | 文档列表 |
| POST | `/api/datasets/{id}/documents/upload` | multipart 上传 + 索引（≤20MB，413 超限） |
| POST | `/api/datasets/{id}/documents/text` | JSON 文本创建 + 索引（≤100KB） |
| GET | `/api/datasets/{id}/documents/{doc_id}` | 文档详情 |
| PATCH | `/api/datasets/{id}/documents/{doc_id}` | 启停 enabled / 改名 |
| DELETE | `/api/datasets/{id}/documents/{doc_id}` | 删除文档 + 其索引 |
| POST | `/api/datasets/{id}/documents/{doc_id}/reindex` | 单文档重建 |
| POST | `/api/datasets/{id}/documents/{doc_id}/preview` | **切分预览（不落库）**，复用 tools.py preview 模式 |
| GET | `/api/datasets/{id}/segments` | 已入库 chunk 列表（分页，按 document_id 过滤） |
| POST | `/api/datasets/{id}/retrieve` | 检索测试（调试用，同步返回 hits + config_used） |

### 4.2 Schema 草案

```python
class DatasetCreate(BaseModel):
    name: str
    description: str = ""
    indexing_technique: Literal["economy", "high_quality"] = "high_quality"
    provider_id: int                     # embedding 服务（复用 Provider）
    embedding_model: str = ""            # 空=跟随 Provider
    index_config: dict = {}              # 缺省 {chunk_size:600, chunk_overlap:60}
    retrieve_config: dict = {}           # 缺省 {search_method:"hybrid", top_k:5, score_threshold:0.3}

class DatasetUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    index_config: dict | None = None
    retrieve_config: dict | None = None

class DocumentUploadOut / DocumentOut / SegmentOut / RetrieveRequest / SegmentHit / RetrieveOut
# RetrieveOut = {query, config_used: dict, total: int, hits: [{segment_id, document_name,
#               chunk_index, content, score}]}
```

---

## 5. 与现有系统集成

### 5.1 Tool 体系：`tool_type="dataset"`

- `ToolType = Literal["builtin", "mcp", "openapi", "dataset"]`
- `loader.py` 增加分支：`cfg = {dataset_id, top_k?, score_threshold?}`（工具级配置覆盖库配置），构造 `kb_search_<dataset_id>` 工具
- 工具定义：`StructuredTool(name="kb_search_<id>", description="从知识库「X」中检索与问题相关的资料片段", args={query: str})`
- **不缓存**（与 MCP 同类，数据需实时）；每会话经 `build_dataset_tool` 实时构造
- Agent 绑定知识库 = `Agent.tool_ids` 加该工具，零协议改动
- 删除 Dataset 时校验被 Tool 引用；该 Tool 的 preview/test 在库删除后报 400

### 5.2 SSE 协议：新增 `kb_retrieval` 事件

```jsonc
// event: kb_retrieval
{ "dataset_id": 3, "dataset_name": "产品手册", "query": "...",
  "hits": 4, "total_score": 2.73,
  "top_hits": [{ "document_name": "setup.md", "chunk_index": 12, "score": 0.82, "snippet": "…" }] }
```

- `chat.py:123` 与 `workflows.py:186` 的 tool_result 分支检测 `msg.name.startswith("kb_search_")` → 解析 content → 额外发 `kb_retrieval`；解析失败降级为普通 tool_result
- 已知边界：workflow 子 Agent 内部 kb 检索被 `_ns` 过滤（workflows.py:137），只有编排器直接调用可见——文档注明，不改造

### 5.3 三种推理模式协同

- tool_calling / react：工具自然参与循环，LLM 自主决定何时检索
- plan_execute：规划器把"查资料"列为计划步，执行器调工具，现有流程零改动
- **不做自动强制检索**；在 system_prompt 模板追加引导语："遇到不确定的事实或需要引用内部资料时，调用 kb_search 工具"

---

## 6. 前端设计

### 6.1 路由与导航

- `App.tsx`：NAV_ITEMS 在"工具管理"后插入 `{ path: "/datasets", label: "知识库" }`；懒加载 `Datasets` 页面；`/datasets`（列表）、`/datasets/:id`（详情）

### 6.2 `/datasets` 列表页

- 复用 Tools.tsx 骨架（page-card-grid + GlowCard）
- 卡片：名称/描述、Tag（high_quality/economy）、文档数/chunk 数、状态徽标、被引用 Tool 数；操作：文档管理 / 检索调试 / 重建索引(Popconfirm) / 编辑 / 删除
- 新建/编辑 Modal：名称/描述；Provider 下拉（标注"提供 embedding 的服务"）+ embedding_model；索引技术 Radio；切分配置（chunk_size/overlap）；检索配置（search_method/top_k/score_threshold）

### 6.3 文档管理视图（详情页 Tab）

- `Upload.Dragger`（accept txt/md，20MB 校验；api.ts 新增 `apiUpload` helper——不带 Content-Type JSON header）
- 文本创建 Modal（≤100KB）
- 切分预览弹窗（不落库，可调 chunk_size 预演）
- chunk 分页表格（只读，MVP 不做单 chunk 启停）
- 文档行：启用 Switch / 单文档重建 / 删除；重建期间按钮 loading（同步执行无需轮询）

### 6.4 检索调试视图（详情页 Tab）

- query + top_k/threshold/search_method 覆盖控件 → `POST /retrieve` → 命中列表（score 徽标/文档名/chunk_index/snippet）+ `config_used` 回显

### 6.5 TestChat / Workflows kb 卡片

- `ChatMsg.logs` type 增加 `"kb_retrieval"`；SseHandlers 增加对应 handler；独立样式（紫色高亮：库名 + 命中数 + 总分 + top3 折叠）
- 现有 tool_result 逻辑不变，但对 kb 工具结果截断 80 字防双份大文本

### 6.6 types.ts 扩展

```ts
DatasetItem / DocumentItem / SegmentItem（字段对齐 §1 表结构）
ToolItem.tool_type 联合类型加 "dataset"；Tools.tsx TYPE_META 加 dataset: {color:"gold", label:"知识库"}
```

---

## 7. 部署与运维

- **SQLite 并发**：WAL 已开 + busy_timeout 30s；单 uvicorn worker 部署为准；跨进程需文件锁（MVP 不做）
- **长事务规避**：索引 Session 独立于请求会话；`session.add_all` + 单 commit
- **备份**：WAL 模式下 `./data/*` 需连 `-wal/-shm` 一起备份
- **文件存储**：`<data_dir>/files/{dataset_id}/{doc_id}_{name}`，DB 存相对路径；删除时同步清理
- **上传限制**：应用层 20MB；前置 nginx 需 `client_max_body_size 25m`

---

## 8. 里程碑与验收标准

| 里程碑 | 范围 | 验收标准 |
|---|---|---|
| **M1 库+文档管理** | 5 张表 + init_db 索引；Dataset/Document CRUD（不含索引流水线）；upload/text 落盘；前端列表/新建/文档管理 | curl 建库→上传 txt→文档落库落盘；删除被引用库返回 400；>20MB 返回 413 |
| **M2 索引+检索** | core/rag 全模块；索引流水线；preview/reindex/segments/retrieve 端点；前端检索调试 Tab + 切分预览 | chunk_count 与手算一致；/retrieve 按 score 降序、阈值生效、config_used 回显；embedding 不可用→failed 可见 |
| **M3 Agent 工具集成** | tool_type="dataset"（schemas/loader/dataset_tool.py）；kb_retrieval 事件；Tools.tsx 知识库表单；双向删除校验 | 工具页可建 kb 工具并 preview 出 `kb_search_*`；TestChat 提问返回 kb_retrieval 且回答引用文档；引用未解绑双向删除均拦截 |
| **M4 前端完善** | kb 卡片样式、chunk 分页、失败详情、重建 UX、pdf/docx 可选解析 | 视觉回归；文档级启停即时生效于检索 |

---

## 9. 明确不做（MVP 可砍）

- 父子块（ChildChunk）、切片级增量更新、hit_count 展示、chunk 级启停
- rerank 模型真实调用（仅占位字段）、RRF 融合、多库路由（SINGLE 模式）
- 多格式解析（仅 txt/md）、批量上传、多租户/权限、任务队列
- 语义缓存（P2 进程内 LRU 即可）

## 10. 关键风险

1. **embedding 维度漂移**：换模型后 `embedding_dim` 校验失败 → 提示重建
2. **全表扫描上限**：>5 万 chunk 需换 sqlite-vec/pgvector（`store.py` 已隔离）
3. **工具描述质量**：kb 工具 description 决定 LLM 调用意愿，需带库名/主题/用法示例
4. **Workflows 子 Agent kb 事件不可见**：既定行为，README 注明
