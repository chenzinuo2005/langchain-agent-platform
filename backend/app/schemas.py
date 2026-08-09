from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ReasoningMode = Literal["tool_calling", "react", "plan_execute"]
ProviderType = Literal["custom", "openai", "deepseek", "qwen"]
ToolType = Literal["builtin", "mcp", "openapi", "dataset"]


class ProviderCreate(BaseModel):
    name: str
    provider_type: ProviderType = "custom"
    base_url: str
    api_key: str
    model_name: str
    temperature_default: float = 0.7
    reasoning_effort: str | None = None
    extra_llm_kwargs: dict = {}


class ProviderUpdate(BaseModel):
    name: str | None = None
    provider_type: ProviderType | None = None
    base_url: str | None = None
    api_key: str | None = None
    model_name: str | None = None
    temperature_default: float | None = None
    reasoning_effort: str | None = None
    extra_llm_kwargs: dict | None = None
    enabled: bool | None = None


class ProviderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    provider_type: str
    base_url: str
    model_name: str
    temperature_default: float
    reasoning_effort: str | None = None
    extra_llm_kwargs: dict = {}
    enabled: bool
    api_key: str = ""     # 列表接口统一脱敏

class ToolCreate(BaseModel):
    name: str
    description: str = ""
    tool_type: ToolType          # builtin | mcp | openapi
    config_json: dict = {}


class ToolUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    config_json: dict | None = None
    enabled: bool | None = None


class ToolOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    tool_type: str
    config_json: dict
    enabled: bool
    agents: list[dict] = []   # 关联的 Agent：[{"id": 1, "name": "..."}]


class ToolTestRequest(BaseModel):
    args: dict = {}           # 测试调用的参数（JSON Schema 对应的值）


class AgentCreate(BaseModel):
    name: str
    description: str = ""
    system_prompt: str = ""
    reasoning_mode: ReasoningMode = "tool_calling"
    provider_id: int
    tool_ids: list[int] = []
    max_iterations: int = 10
    temperature: float | None = None
    reasoning_effort: str | None = None
    variables: list[dict] = []   # P1-5 对话变量定义（落库序列化到 variables_json）


class AgentUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    system_prompt: str | None = None
    reasoning_mode: ReasoningMode | None = None
    provider_id: int | None = None
    tool_ids: list[int] | None = None
    max_iterations: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    variables: list[dict] | None = None   # P1-5 对话变量定义


class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    system_prompt: str
    reasoning_mode: str
    provider_id: int
    tool_ids: list[int]
    max_iterations: int
    temperature: float | None
    reasoning_effort: str | None = None
    variables: list[dict] = []   # P1-5 对话变量定义
    published: bool = False      # P0-3 发布状态（前端渲染「已发布」标签）
    share_token: str | None = None   # P0-3 分享 token（前端拼接分享链接）


class ChatMessage(BaseModel):
    role: str          # user | assistant
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=20000)   # 防超长输入爆 token
    history: list[ChatMessage] = []   # 多轮对话历史（前端携带）
    conversation_id: int | None = None   # P0-1 会话续接；缺省自动创建会话
    variables: dict = {}   # P1-5 用户填写的变量值


class WorkflowCreate(BaseModel):
    name: str
    description: str = ""
    orchestrator_agent_id: int
    child_agent_ids: list[int] = []
    max_iterations: int = 15
    max_sub_agent_calls: int = 20


class WorkflowUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    orchestrator_agent_id: int | None = None
    child_agent_ids: list[int] | None = None
    max_iterations: int | None = None
    max_sub_agent_calls: int | None = None


class WorkflowOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    orchestrator_agent_id: int
    child_agent_ids: list[int]
    max_iterations: int
    max_sub_agent_calls: int = 20


class DatasetCreate(BaseModel):
    name: str
    description: str = ""
    indexing_technique: Literal["economy", "high_quality"] = "high_quality"
    provider_id: int                     # embedding 服务（复用 Provider 表）
    embedding_model: str = ""            # 空=跟随 Provider.model_name
    index_config: dict = {}              # 缺省 {chunk_size:600, chunk_overlap:60}
    retrieve_config: dict = {}           # 缺省 {search_method:"hybrid", top_k:5, score_threshold:0.3}


class DatasetUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    indexing_technique: Literal["economy", "high_quality"] | None = None
    provider_id: int | None = None
    embedding_model: str | None = None
    index_config: dict | None = None
    retrieve_config: dict | None = None


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    indexing_technique: str
    provider_id: int
    embedding_model: str
    embedding_dim: int
    index_config: dict = {}
    retrieve_config: dict = {}
    status: str
    doc_count: int
    segment_count: int
    created_at: datetime
    tools: list[dict] = []   # 被引用的 Tool：[{"id": 1, "name": "..."}]


class DatasetDocumentCreate(BaseModel):
    name: str
    source_type: Literal["upload", "text"] = "upload"
    content: str = ""
    size_bytes: int = 0


class DatasetDocumentUpdate(BaseModel):
    name: str | None = None
    enabled: bool | None = None


class DatasetDocumentTextCreate(BaseModel):
    content: str              # ≤100KB，超限返回 400
    name: str | None = None   # 缺省自动生成（text_<hex>.txt）


class DatasetDocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    name: str
    source_type: str
    status: str
    error: str = ""
    enabled: bool
    chunk_count: int
    size_bytes: int
    created_at: datetime
    # 不含 content 全文（预览/详情单独取）


class DocumentSegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    document_id: int
    index_node_id: str
    doc_hash: str
    content: str
    position: int
    token_count: int
    hit_count: int
    created_at: datetime
    # 不含 embedding BLOB（检索测试回显 segment_id + content）


class PreviewRequest(BaseModel):
    content: str | None = Field(default=None, max_length=100000)   # 对齐 MAX_TEXT_BYTES（100KB）
    index_config: dict | None = None  # 缺省用库级 index_config


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    score_threshold: float | None = None
    search_method: str | None = None   # keyword | vector | hybrid（校验在 retriever，统一 400 中文报错）


class RetrieveConfigUsed(BaseModel):
    search_method: str = "hybrid"
    top_k: int = 5
    score_threshold: float | None = None
    fusion: str | None = None   # P0-4 融合方式：rrf | minmax


class SegmentHit(BaseModel):
    segment_id: int
    document_id: int
    document_name: str
    chunk_index: int
    content: str
    score: float
    source: str = ""


class RetrieveOut(BaseModel):
    query: str
    config_used: RetrieveConfigUsed
    total: int
    hits: list[SegmentHit]

    def model_dump(self, *args, **kwargs):
        # 兼容旧响应：None 字段（如 fusion/score_threshold 未配置时）不输出，保持旧前端类型不变
        kwargs.setdefault("exclude_none", True)
        return super().model_dump(*args, **kwargs)


class SegmentUpdate(BaseModel):
    enabled: bool | None = None   # P1-1 切片启停


class SegmentListItem(BaseModel):
    id: int
    dataset_id: int
    document_id: int
    document_name: str
    chunk_index: int
    content: str
    tokens: int
    enabled: bool = True   # P1-6 切片启停状态（前端渲染禁用标记）