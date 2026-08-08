from datetime import datetime, timezone
from sqlmodel import Field, SQLModel, UniqueConstraint


def now() -> datetime:
    return datetime.now(timezone.utc)


class Provider(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    provider_type: str = "custom"      # openai | deepseek | qwen | custom
    base_url: str
    api_key: str                       # MVP 明文存储（已确认）
    model_name: str
    temperature_default: float = 0.7
    reasoning_effort: str | None = None   # none|minimal|low|medium|high|xhigh，None=模型默认
    extra_llm_kwargs: str = "{}"          # JSON：透传供应商特定参数（如 thinking.budget_tokens）
    enabled: bool = True
    created_at: datetime = Field(default_factory=now)


class Tool(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    description: str = ""
    tool_type: str                     # builtin | mcp | openapi
    config_json: str = "{}"
    enabled: bool = True
    created_at: datetime = Field(default_factory=now)


class Agent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    description: str = ""
    system_prompt: str = ""
    reasoning_mode: str = "tool_calling"   # tool_calling | react | plan_execute
    provider_id: int
    tool_ids: str = "[]"               # JSON 数组字符串
    max_iterations: int = 10
    temperature: float | None = None
    reasoning_effort: str | None = None   # 覆盖 Provider 档位；None=跟随 Provider
    created_at: datetime = Field(default_factory=now)


class Workflow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    description: str = ""
    orchestrator_agent_id: int          # 编排者（决定派遣哪个子 Agent / 何时收尾）
    child_agent_ids: str = "[]"        # JSON 数组字符串：被调度的专家助手
    max_iterations: int = 15
    max_sub_agent_calls: int = 20      # 单次运行内子 Agent 派遣总预算，防失控调度
    created_at: datetime = Field(default_factory=now)


class Dataset(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    description: str = ""
    indexing_technique: str = "high_quality"   # economy(仅关键词) | high_quality(向量+关键词)
    provider_id: int                           # FK→provider.id（embedding 服务）
    embedding_model: str = ""                  # 空=跟随 Provider.model_name
    embedding_dim: int = 0                     # 首次索引后回填，检索时校验维度
    index_config: str = "{}"                   # JSON：切分配置（chunk_size/chunk_overlap/separators）
    retrieve_config: str = "{}"                # JSON：检索配置（search_method/top_k/score_threshold/rerank）
    status: str = "none"                       # none | indexing | ready | failed
    doc_count: int = 0
    segment_count: int = 0
    created_at: datetime = Field(default_factory=now)


class DatasetDocument(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id", ondelete="CASCADE")   # FK→dataset.id
    name: str                                  # 文件名/标题
    source_type: str = "upload"                # upload | text
    content: str = ""                          # 解析后的纯文本
    status: str = "pending"                    # pending | indexing | ready | failed
    error: str = ""                            # 失败原因
    enabled: bool = True                       # 文档级启停
    chunk_count: int = 0
    size_bytes: int = 0
    created_at: datetime = Field(default_factory=now)


class DocumentSegment(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id", ondelete="CASCADE")   # 检索过滤键
    document_id: int = Field(
        foreign_key="datasetdocument.id", ondelete="CASCADE"
    )   # FK→datasetdocument.id
    index_node_id: str                         # uuid4（对齐 Dify 命名）
    doc_hash: str = ""                         # sha256(content)，幂等与增量对比
    content: str = ""
    position: int = 0                          # 文档内顺序号
    token_count: int = 0                       # 估算
    embedding: bytes | None = None             # float32 数组 struct.pack；economy 库恒 NULL
    hit_count: int = 0                         # 检索命中累计（预留）
    created_at: datetime = Field(default_factory=now)


class KeywordIndex(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id", ondelete="CASCADE")
    document_id: int = Field(
        foreign_key="datasetdocument.id", ondelete="CASCADE"
    )   # 文档级删除免 JOIN
    segment_id: int = Field(foreign_key="documentsegment.id", ondelete="CASCADE")
    keyword: str                               # jieba 提取，入库 .lower() 归一化
    tf: int = 1                                # 段内词频
    __table_args__ = (
        UniqueConstraint("dataset_id", "segment_id", "keyword"),
    )