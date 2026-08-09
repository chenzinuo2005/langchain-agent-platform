export interface Provider {
  id: number;
  name: string;
  provider_type: string;
  base_url: string;
  model_name: string;
  temperature_default: number;
  reasoning_effort: string | null;
  extra_llm_kwargs: Record<string, unknown>;
  enabled: boolean;
  api_key: string;
}

export interface ToolItem {
  id: number;
  name: string;
  description: string;
  tool_type: "builtin" | "mcp" | "openapi" | "dataset";
  config_json: Record<string, unknown>;
  enabled: boolean;
  agents: { id: number; name: string }[];
}

export interface KbRetrievalTopHit {
  document_name: string | null;
  chunk_index: number;
  score: number | null;
  snippet: string | null;
}

export interface KbRetrievalEvent {
  dataset_id: number;
  dataset_name: string;
  query: string;
  hits: number;
  top_hits: KbRetrievalTopHit[];
}

export interface AgentItem {
  id: number;
  name: string;
  description: string;
  system_prompt: string;
  reasoning_mode: "tool_calling" | "react" | "plan_execute";
  provider_id: number;
  tool_ids: number[];
  max_iterations: number;
  temperature: number | null;
  reasoning_effort: string | null;
  variables?: AgentVariables[];
  published?: boolean;
  share_token?: string;
}

export interface ConversationItem {
  id: number;
  agent_id: number;
  title: string;
  active: boolean;
  created_at: string;
  updated_at: string;
  message_count?: number;
}

export interface ConversationMessage {
  id: number;
  conversation_id: number;
  role: string;
  content: string;
  created_at: string;
}

export interface ShareMeta {
  name: string;
  description: string;
}

export interface AgentVariableOption {
  label: string;
  value: string | number;
}

export interface AgentVariables {
  name: string;
  label: string;
  type: "text" | "textarea" | "number" | "select";
  required: boolean;
  options?: (AgentVariableOption | string)[];
}

export interface WorkflowItem {
  id: number;
  name: string;
  description: string;
  orchestrator_agent_id: number;
  child_agent_ids: number[];
  max_iterations: number;
  max_sub_agent_calls: number;
}

export type DatasetStatus = "none" | "indexing" | "ready" | "failed";

export interface DatasetItem {
  id: number;
  name: string;
  description: string;
  indexing_technique: "economy" | "high_quality";
  provider_id: number;
  embedding_model: string;
  embedding_dim: number;
  index_config: Record<string, unknown>;
  retrieve_config: Record<string, unknown>;
  status: DatasetStatus;
  doc_count: number;
  segment_count: number;
  created_at: string;
  tools: { id: number; name: string }[];
}

export interface DatasetDocumentItem {
  id: number;
  dataset_id: number;
  name: string;
  source_type: "upload" | "text";
  status: "pending" | "indexing" | "ready" | "failed";
  error: string;
  enabled: boolean;
  chunk_count: number;
  size_bytes: number;
  created_at: string;
}

export interface DatasetSegmentItem {
  id: number;
  dataset_id: number;
  document_id: number;
  document_name: string;
  chunk_index: number;
  content: string;
  tokens: number;
  enabled: boolean;
}

export interface SegmentListOut {
  total: number;
  items: DatasetSegmentItem[];
}

export interface RetrieveRequest {
  query: string;
  top_k?: number;
  score_threshold?: number;
  search_method?: "keyword" | "vector" | "hybrid";
}

export interface RetrieveHit {
  segment_id: number;
  document_id: number;
  document_name: string;
  chunk_index: number;
  content: string;
  score: number;
}

export interface RetrieveOut {
  query: string;
  config_used: {
    search_method: string;
    top_k: number;
    score_threshold: number | null;
    fusion?: string | null;
  };
  total: number;
  hits: RetrieveHit[];
}

export interface TaskItem {
  id: number;
  type: string;
  status: string;
  error: string;
  result_json: string;
  created_at: string;
}

export interface PreviewChunk {
  index: number;
  content: string;
  tokens: number;
}

export interface PreviewOut {
  chunks: PreviewChunk[];
  total: number;
}

export interface TraceItem {
  id: number;
  request_id: string;
  target_type: string;
  target_id: number;
  mode: string;
  status: string;
  error: string;
  total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost: number;
  created_at: string;
}

export interface TraceListOut {
  total: number;
  items: TraceItem[];
}

export interface LLMCallLogItem {
  id: number;
  trace_id: number;
  agent_id: number | null;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
  error: string;
  created_at: string;
}

export interface TraceDetail extends TraceItem {
  llm_call_logs: LLMCallLogItem[];
}

export interface ObservabilitySummaryItem {
  agent_id: number | null;
  runs: number;
  success: number;
  failed: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost: number;
}

export interface ObservabilitySummaryOut {
  days: number;
  items: ObservabilitySummaryItem[];
  totals: ObservabilitySummaryItem;
}

export interface EvalSummary {
  avg_score: number;
  total: number;
  finished: number;
}

export interface EvalItemResult {
  question: string;
  reply: string;
  score: number;
  reason: string;
  latency_ms: number;
  error: string;
}

export interface EvalRunItem {
  id: number;
  agent_id: number;
  judge_provider_id: number | null;
  prompt_version: number | null;
  status: string;
  error: string;
  summary?: EvalSummary;
  items?: EvalItemResult[];
  created_at: string;
}

export interface EvalCreateBody {
  agent_id: number;
  judge_provider_id?: number | null;
  items: { question: string; reference?: string }[];
}

export interface PromptVersionItem {
  id: number;
  agent_id: number;
  version: number;
  content: string;
  variables: AgentVariables[];
  note: string;
  created_at: string;
}
