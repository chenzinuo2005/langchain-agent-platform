import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  Alert,
  Button,
  Collapse,
  Empty,
  Flex,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Radio,
  Select,
  Spin,
  Switch,
  Table,
  Tabs,
  Tag,
  Tooltip,
  Upload,
} from "antd";
import type { TableColumnsType } from "antd";
import { ArrowLeftOutlined, InboxOutlined, PlusOutlined, SearchOutlined } from "@ant-design/icons";
import { api, apiUpload } from "../api";
import type {
  DatasetDocumentItem,
  DatasetItem,
  DatasetSegmentItem,
  PreviewChunk,
  PreviewOut,
  Provider,
  RetrieveOut,
  RetrieveRequest,
  SegmentListOut,
  TaskItem,
} from "../types";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GlowCard from "../components/GlowCard";
import StatCard from "../components/StatCard";

const TECH_META: Record<string, { color: string; label: string }> = {
  high_quality: { color: "purple", label: "高质量" },
  economy: { color: "green", label: "经济" },
};

const SOURCE_META: Record<string, { color: string; label: string }> = {
  upload: { color: "blue", label: "上传" },
  text: { color: "gold", label: "文本" },
};

const MAX_FILE_SIZE = 20 * 1024 * 1024;
const MAX_TEXT_SIZE = 100 * 1024;

const ALLOWED_UPLOAD_EXTS = ["txt", "md", "pdf", "docx", "pptx", "xlsx"];

const DEFAULT_INDEX_CONFIG = { chunk_size: 600, chunk_overlap: 60, separators: ["\n\n", "\n", "。"] };
const DEFAULT_RETRIEVE_CONFIG = { search_method: "hybrid", top_k: 5, score_threshold: 0.3 };
const DEFAULT_PARENT_CHUNK = { enabled: false, chunk_size: 1200, separators: ["\n\n", "\n"] };

interface DatasetFormValues {
  name: string;
  description?: string;
  provider_id: number;
  embedding_model?: string;
  indexing_technique: "economy" | "high_quality";
  chunk_size: number;
  chunk_overlap: number;
  separators: string[];
  search_method: string;
  top_k: number;
  score_threshold: number;
  fusion?: string;
  parent_chunk?: { enabled?: boolean; chunk_size?: number; separators?: string[] };
  parent_backfill?: { enabled?: boolean; min_hits?: number };
  rerank?: { enabled?: boolean; model?: string; top_n?: number };
}

function formatBytes(n: number): string {
  if (!n) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const i = Math.min(Math.floor(Math.log(n) / Math.log(1024)), units.length - 1);
  return `${(n / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function formatTime(iso: string): string {
  return iso ? iso.slice(0, 19).replace("T", " ") : "-";
}

function scoreColor(score: number): string {
  if (score > 0.7) return "green";
  if (score >= 0.4) return "orange";
  return "red";
}

function StatusBadge({ status, error }: { status: string; error?: string }) {
  let el: ReactNode;
  if (status === "indexing") {
    el = (
      <Tag color="processing" icon={<Spin size="small" />}>
        索引中
      </Tag>
    );
  } else if (status === "ready") {
    el = <Tag color="green">就绪</Tag>;
  } else if (status === "failed") {
    el = <Tag color="red">失败</Tag>;
  } else {
    el = <Tag>{status === "none" ? "未索引" : status === "pending" ? "待处理" : status}</Tag>;
  }
  if (status === "failed" && error) {
    return (
      <Tooltip title={error} placement="topLeft">
        {el}
      </Tooltip>
    );
  }
  return el;
}

export default function Datasets() {
  const { id: idParam } = useParams();
  const navigate = useNavigate();
  const datasetId = idParam ? Number(idParam) : null;
  const isDetail = datasetId !== null;

  const [items, setItems] = useState<DatasetItem[]>([]);
  const [providers, setProviders] = useState<Provider[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<DatasetItem | null>(null);
  const [form] = Form.useForm();
  const chunkSize = Form.useWatch("chunk_size", form);
  const chunkOverlapMax = Math.max(0, (chunkSize ?? DEFAULT_INDEX_CONFIG.chunk_size) - 1);

  const [docs, setDocs] = useState<DatasetDocumentItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [textOpen, setTextOpen] = useState(false);
  const [textLoading, setTextLoading] = useState(false);
  const [textForm] = Form.useForm();

  const [previewDoc, setPreviewDoc] = useState<DatasetDocumentItem | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewChunks, setPreviewChunks] = useState<PreviewChunk[]>([]);
  const [previewForm] = Form.useForm();
  const previewChunkSize = Form.useWatch("chunk_size", previewForm);
  const previewOverlapMax = Math.max(0, (previewChunkSize ?? DEFAULT_INDEX_CONFIG.chunk_size) - 1);

  const [query, setQuery] = useState("");
  const [method, setMethod] = useState<string | undefined>(undefined);
  const [topK, setTopK] = useState<number | null>(null);
  const [threshold, setThreshold] = useState<number | null>(null);
  const [retrieving, setRetrieving] = useState(false);
  const [retrieveResult, setRetrieveResult] = useState<RetrieveOut | null>(null);

  const [activeTab, setActiveTab] = useState("documents");
  const [segments, setSegments] = useState<DatasetSegmentItem[]>([]);
  const [segTotal, setSegTotal] = useState(0);
  const [segPage, setSegPage] = useState(1);
  const [segPageSize, setSegPageSize] = useState(10);
  const [segLoading, setSegLoading] = useState(false);
  const parentChunkSeparatorsRef = useRef<string[]>(DEFAULT_PARENT_CHUNK.separators);
  const pollRef = useRef(0);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [ds, ps] = await Promise.all([
        api<DatasetItem[]>("/api/datasets"),
        api<Provider[]>("/api/providers"),
      ]);
      setItems(ds);
      setProviders(ps);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const loadDocs = useCallback(async () => {
    if (datasetId === null) return;
    setDocsLoading(true);
    try {
      setDocs(await api<DatasetDocumentItem[]>(`/api/datasets/${datasetId}/documents`));
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setDocsLoading(false);
    }
  }, [datasetId]);

  useEffect(() => {
    if (isDetail) loadDocs();
  }, [isDetail, loadDocs]);

  useEffect(() => {
    return () => {
      pollRef.current++;
    };
  }, [datasetId]);

  const pollTask = useCallback(async (taskId: number): Promise<TaskItem | null> => {
    const token = pollRef.current;
    for (let i = 0; i < 60; i++) {
      await new Promise((resolve) => setTimeout(resolve, 2000));
      if (token !== pollRef.current) return null;
      try {
        const t = await api<TaskItem>(`/api/tasks/${taskId}`);
        if (t.status === "succeeded" || t.status === "failed") return t;
      } catch {
        // 单次查询失败继续轮询
      }
    }
    return null;
  }, []);

  const loadSegments = useCallback(async () => {
    if (datasetId === null) return;
    setSegLoading(true);
    try {
      const res = await api<SegmentListOut>(
        `/api/datasets/${datasetId}/segments?page=${segPage}&page_size=${segPageSize}`
      );
      setSegments(res.items);
      setSegTotal(res.total);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setSegLoading(false);
    }
  }, [datasetId, segPage, segPageSize]);

  useEffect(() => {
    if (isDetail && activeTab === "segments") loadSegments();
  }, [isDetail, activeTab, loadSegments]);

  const dataset = items.find((d) => d.id === datasetId) ?? null;

  const openCreate = () => {
    setEditing(null);
    parentChunkSeparatorsRef.current = DEFAULT_PARENT_CHUNK.separators;
    form.resetFields();
    form.setFieldsValue({
      ...DEFAULT_INDEX_CONFIG,
      ...DEFAULT_RETRIEVE_CONFIG,
      fusion: "rrf",
      parent_chunk: { ...DEFAULT_PARENT_CHUNK, separators: parentChunkSeparatorsRef.current },
      parent_backfill: { enabled: false },
      rerank: { enabled: false },
    });
    setOpen(true);
  };

  const openEdit = (row: DatasetItem) => {
    setEditing(row);
    const ic = (row.index_config ?? {}) as {
      chunk_size?: number;
      chunk_overlap?: number;
      separators?: string[];
      parent_chunk?: { enabled?: boolean; chunk_size?: number; separators?: string[] };
    };
    const rc = (row.retrieve_config ?? {}) as {
      search_method?: string;
      top_k?: number;
      score_threshold?: number;
      fusion?: string;
      parent_backfill?: { enabled?: boolean; min_hits?: number; top_n?: number };
      rerank?: { enabled?: boolean; model?: string; top_n?: number };
    };
    form.setFieldsValue({
      name: row.name,
      description: row.description,
      provider_id: row.provider_id,
      embedding_model: row.embedding_model,
      indexing_technique: row.indexing_technique,
      chunk_size: ic.chunk_size,
      chunk_overlap: ic.chunk_overlap,
      separators: ic.separators,
      search_method: rc.search_method,
      top_k: rc.top_k,
      score_threshold: rc.score_threshold,
    });
    if (ic.parent_chunk) {
      parentChunkSeparatorsRef.current = ic.parent_chunk.separators ?? DEFAULT_PARENT_CHUNK.separators;
      form.setFieldsValue({
        parent_chunk: {
          enabled: ic.parent_chunk.enabled ?? DEFAULT_PARENT_CHUNK.enabled,
          chunk_size: ic.parent_chunk.chunk_size ?? DEFAULT_PARENT_CHUNK.chunk_size,
          separators: parentChunkSeparatorsRef.current,
        },
      });
    }
    if (rc.fusion) form.setFieldsValue({ fusion: rc.fusion });
    if (rc.parent_backfill) {
      form.setFieldsValue({
        parent_backfill: { enabled: rc.parent_backfill.enabled ?? false, min_hits: rc.parent_backfill.min_hits },
      });
    }
    if (rc.rerank) {
      form.setFieldsValue({
        rerank: { enabled: rc.rerank.enabled ?? false, model: rc.rerank.model, top_n: rc.rerank.top_n },
      });
    }
    setOpen(true);
  };

  const submit = async () => {
    let values: DatasetFormValues;
    try {
      values = (await form.validateFields()) as DatasetFormValues;
    } catch {
      return;
    }
    const body = {
      name: values.name,
      description: values.description ?? "",
      index_config: {
        chunk_size: values.chunk_size,
        chunk_overlap: values.chunk_overlap,
        separators: values.separators,
        ...(values.parent_chunk && (values.parent_chunk.enabled !== undefined || values.parent_chunk.chunk_size !== undefined)
          ? {
              parent_chunk: {
                enabled: values.parent_chunk.enabled ?? DEFAULT_PARENT_CHUNK.enabled,
                chunk_size: values.parent_chunk.chunk_size ?? DEFAULT_PARENT_CHUNK.chunk_size,
                separators: parentChunkSeparatorsRef.current,
              },
            }
          : {}),
      },
      retrieve_config: {
        search_method: values.search_method,
        top_k: values.top_k,
        score_threshold: values.score_threshold,
        ...(values.fusion ? { fusion: values.fusion } : {}),
        ...(values.parent_backfill &&
        (values.parent_backfill.enabled !== undefined || values.parent_backfill.min_hits != null)
          ? {
              parent_backfill: {
                enabled: values.parent_backfill.enabled ?? false,
                ...(values.parent_backfill.min_hits != null ? { min_hits: values.parent_backfill.min_hits } : {}),
              },
            }
          : {}),
        ...(values.rerank && (values.rerank.enabled !== undefined || values.rerank.model || values.rerank.top_n != null)
          ? {
              rerank: {
                enabled: values.rerank.enabled ?? false,
                model: values.rerank.model ?? "",
                top_n: values.rerank.top_n ?? 5,
              },
            }
          : {}),
      },
    };
    try {
      if (editing) {
        await api(`/api/datasets/${editing.id}`, { method: "PATCH", body: JSON.stringify(body) });
      } else {
        await api("/api/datasets", {
          method: "POST",
          body: JSON.stringify({
            ...body,
            indexing_technique: values.indexing_technique,
            provider_id: values.provider_id,
            embedding_model: values.embedding_model ?? "",
          }),
        });
      }
      message.success("保存成功");
      setOpen(false);
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const remove = async (id: number) => {
    try {
      await api(`/api/datasets/${id}`, { method: "DELETE" });
      message.success("已删除");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const handleUpload = async (file: File) => {
    if (datasetId === null) return;
    if (file.size > MAX_FILE_SIZE) {
      message.error("文件不能超过 20MB");
      return;
    }
    const ext = (file.name.split(".").pop() ?? "").toLowerCase();
    if (!ALLOWED_UPLOAD_EXTS.includes(ext)) {
      message.error("仅支持 txt / md / pdf / docx / pptx / xlsx 文件");
      return;
    }
    setUploading(true);
    try {
      const res = await apiUpload<{ task_id: number }>(
        `/api/datasets/${datasetId}/documents/upload?async=true`,
        file,
        file.name
      );
      const pollToken = pollRef.current;
      const t = await pollTask(res.task_id);
      if (pollToken !== pollRef.current) return;
      if (t === null) {
        message.warning("任务超时，文档仍在后台处理，可稍后刷新查看");
      } else if (t.status === "succeeded") {
        message.success("上传成功，索引完成");
      } else {
        message.error(`索引失败：${t.error || "未知错误"}`);
      }
      loadDocs();
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setUploading(false);
    }
  };

  const submitText = async () => {
    if (datasetId === null) return;
    let values: { content: string; name?: string };
    try {
      values = (await textForm.validateFields()) as { content: string; name?: string };
    } catch {
      return;
    }
    if (new TextEncoder().encode(values.content).length > MAX_TEXT_SIZE) {
      message.error(`文本内容超过 ${MAX_TEXT_SIZE / 1024}KB 限制（按 UTF-8 字节计算）`);
      return;
    }
    setTextLoading(true);
    try {
      const res = await api<{ task_id: number }>(`/api/datasets/${datasetId}/documents/text?async=true`, {
        method: "POST",
        body: JSON.stringify({
          content: values.content,
          name: values.name || undefined,
        }),
      });
      const pollToken = pollRef.current;
      const t = await pollTask(res.task_id);
      if (pollToken !== pollRef.current) return;
      if (t === null) {
        message.warning("任务超时，文档仍在后台处理，可稍后刷新查看");
      } else if (t.status === "succeeded") {
        message.success("已创建，索引完成");
        setTextOpen(false);
        textForm.resetFields();
      } else {
        message.error(`索引失败：${t.error || "未知错误"}`);
      }
      loadDocs();
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setTextLoading(false);
    }
  };

  const toggleDoc = async (doc: DatasetDocumentItem, enabled: boolean) => {
    if (datasetId === null) return;
    try {
      await api(`/api/datasets/${datasetId}/documents/${doc.id}`, {
        method: "PATCH",
        body: JSON.stringify({ enabled }),
      });
      loadDocs();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const removeDoc = async (docId: number) => {
    if (datasetId === null) return;
    try {
      await api(`/api/datasets/${datasetId}/documents/${docId}`, { method: "DELETE" });
      message.success("已删除");
      loadDocs();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const toggleSegment = async (seg: DatasetSegmentItem, enabled: boolean) => {
    if (datasetId === null) return;
    setSegments((prev) => prev.map((s) => (s.id === seg.id ? { ...s, enabled } : s)));
    try {
      await api(`/api/datasets/${datasetId}/segments/${seg.id}`, {
        method: "PATCH",
        body: JSON.stringify({ enabled }),
      });
    } catch (e) {
      setSegments((prev) => prev.map((s) => (s.id === seg.id ? { ...s, enabled: !enabled } : s)));
      message.error((e as Error).message);
    }
  };

  const removeSegment = async (segId: number) => {
    if (datasetId === null) return;
    try {
      await api(`/api/datasets/${datasetId}/segments/${segId}`, { method: "DELETE" });
      message.success("已删除");
      loadSegments();
      loadDocs();
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const openPreview = (row: DatasetDocumentItem) => {
    setPreviewDoc(row);
    setPreviewChunks([]);
    const ic = (dataset?.index_config ?? {}) as { chunk_size?: number; chunk_overlap?: number };
    previewForm.setFieldsValue({
      chunk_size: ic.chunk_size ?? DEFAULT_INDEX_CONFIG.chunk_size,
      chunk_overlap: ic.chunk_overlap ?? DEFAULT_INDEX_CONFIG.chunk_overlap,
    });
    setPreviewOpen(true);
    void loadPreview(row);
  };

  const loadPreview = async (doc: DatasetDocumentItem) => {
    if (datasetId === null) return;
    let values: { chunk_size: number; chunk_overlap: number };
    try {
      values = (await previewForm.validateFields()) as { chunk_size: number; chunk_overlap: number };
    } catch {
      return;
    }
    const ic = (dataset?.index_config ?? {}) as { separators?: string[] };
    setPreviewLoading(true);
    try {
      const res = await api<PreviewOut>(`/api/datasets/${datasetId}/documents/${doc.id}/preview`, {
        method: "POST",
        body: JSON.stringify({
          index_config: {
            chunk_size: values.chunk_size,
            chunk_overlap: values.chunk_overlap,
            ...(ic.separators ? { separators: ic.separators } : {}),
          },
        }),
      });
      setPreviewChunks(res.chunks);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setPreviewLoading(false);
    }
  };

  const doRetrieve = async () => {
    if (datasetId === null) return;
    if (!query.trim()) {
      message.warning("请输入检索问题");
      return;
    }
    const body: RetrieveRequest = { query: query.trim() };
    if (method) body.search_method = method as RetrieveRequest["search_method"];
    if (topK !== null && topK !== undefined) body.top_k = topK;
    if (threshold !== null && threshold !== undefined) body.score_threshold = threshold;
    setRetrieving(true);
    try {
      setRetrieveResult(
        await api<RetrieveOut>(`/api/datasets/${datasetId}/retrieve`, {
          method: "POST",
          body: JSON.stringify(body),
        })
      );
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setRetrieving(false);
    }
  };

  const docColumns: TableColumnsType<DatasetDocumentItem> = [
    {
      title: "文档名",
      dataIndex: "name",
      render: (_, row) => {
        const src = SOURCE_META[row.source_type] ?? { color: "default", label: row.source_type };
        return (
          <div>
            <span style={{ color: "#fff" }}>{row.name}</span>
            <Tag color={src.color} style={{ marginLeft: 8 }}>
              {src.label}
            </Tag>
          </div>
        );
      },
    },
    {
      title: "状态",
      dataIndex: "status",
      width: 120,
      render: (_, row) => <StatusBadge status={row.status} error={row.error} />,
    },
    {
      title: "启用",
      dataIndex: "enabled",
      width: 80,
      render: (_, row) => (
        <Switch size="small" checked={row.enabled} onChange={(checked) => toggleDoc(row, checked)} />
      ),
    },
    {
      title: "大小",
      dataIndex: "size_bytes",
      width: 100,
      render: (v: number) => formatBytes(v),
    },
    {
      title: "切片数",
      dataIndex: "chunk_count",
      width: 90,
    },
    {
      title: "创建时间",
      dataIndex: "created_at",
      width: 170,
      render: (v: string) => formatTime(v),
    },
    {
      title: "操作",
      key: "actions",
      width: 170,
      render: (_, row) => (
        <Flex gap={8} wrap>
          <Button size="small" onClick={() => openPreview(row)}>
            切分预览
          </Button>
          <Popconfirm title="确认删除该文档？" onConfirm={() => removeDoc(row.id)}>
            <Button size="small" danger>
              删除
            </Button>
          </Popconfirm>
        </Flex>
      ),
    },
  ];

  const segmentColumns: TableColumnsType<DatasetSegmentItem> = [
    {
      title: "文档名",
      dataIndex: "document_name",
      width: 200,
      ellipsis: true,
    },
    {
      title: "段号",
      dataIndex: "chunk_index",
      width: 90,
      render: (v: number) => `第 ${v} 段`,
    },
    {
      title: "内容",
      dataIndex: "content",
      render: (v: string) => (
        <pre
          style={{
            margin: 0,
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            fontFamily: "inherit",
            fontSize: 13,
            display: "-webkit-box",
            WebkitLineClamp: 2,
            WebkitBoxOrient: "vertical",
            overflow: "hidden",
          }}
        >
          {v}
        </pre>
      ),
    },
    {
      title: "Tokens",
      dataIndex: "tokens",
      width: 90,
    },
    {
      title: "启用",
      dataIndex: "enabled",
      width: 80,
      render: (_, row) => (
        <Switch
          size="small"
          checked={row.enabled ?? true}
          onChange={(checked) => toggleSegment(row, checked)}
        />
      ),
    },
    {
      title: "操作",
      key: "actions",
      width: 90,
      render: (_, row) => (
        <Popconfirm title="确认删除该切片？" description="将从检索索引中移除" onConfirm={() => removeSegment(row.id)}>
          <Button size="small" danger>
            删除
          </Button>
        </Popconfirm>
      ),
    },
  ];

  if (isDetail) {
    if (loading && !dataset) {
      return (
        <div style={{ display: "flex", justifyContent: "center", padding: "96px 0" }}>
          <Spin size="large" />
        </div>
      );
    }
    if (!dataset) {
      return (
        <FadeContent blur duration={700}>
          <div className="page-header">
            <Button icon={<ArrowLeftOutlined />} onClick={() => navigate("/datasets")} style={{ marginBottom: 16 }}>
              返回
            </Button>
          </div>
          <div className="page-empty">知识库不存在或已被删除</div>
        </FadeContent>
      );
    }
    const tech = TECH_META[dataset.indexing_technique] ?? { color: "default", label: dataset.indexing_technique };
    return (
      <FadeContent blur duration={700} threshold={0.05}>
        <div className="page-header">
          <Button icon={<ArrowLeftOutlined />} onClick={() => navigate("/datasets")} style={{ marginBottom: 16 }}>
            返回
          </Button>
          <GradientText
            className="page-title-gt"
            colors={["#a855f7", "#ff9ffc", "#b497cf"]}
            animationSpeed={6}
          >
            {dataset.name}
          </GradientText>
          <TextType
            className="page-subtitle"
            text={[`${dataset.description || "无描述"} · embedding: ${dataset.embedding_model || "跟随 Provider"}`]}
            typingSpeed={60}
            loop={false}
            textColors={["#a9a6bd"]}
          />
        </div>

        <div className="stat-strip">
          <StatCard label="文档数" value={dataset.doc_count} hint="已入库文档" />
          <StatCard label="切片数" value={dataset.segment_count} hint="已入库 chunk" />
          <div
            className="stat-card"
            style={{ display: "flex", flexDirection: "column", justifyContent: "center" }}
          >
            <div className="stat-card__label">库状态</div>
            <div style={{ marginTop: 8 }}>
              <StatusBadge status={dataset.status} />
              <Tag color={tech.color} style={{ marginLeft: 8 }}>
                {tech.label}
              </Tag>
            </div>
          </div>
        </div>

        <Tabs
          activeKey={activeTab}
          onChange={setActiveTab}
          items={[
            {
              key: "documents",
              label: "文档管理",
              children: (
                <div>
                  <Upload.Dragger
                    accept=".txt,.md,.pdf,.docx,.pptx,.xlsx"
                    multiple={false}
                    showUploadList={false}
                    disabled={uploading}
                    beforeUpload={(file) => {
                      void handleUpload(file);
                      return false;
                    }}
                    style={{ marginBottom: 16 }}
                  >
                    <p className="ant-upload-drag-icon">
                      <InboxOutlined />
                    </p>
                    <p className="ant-upload-text">点击或拖拽文件到此处上传</p>
                    <p className="ant-upload-hint">支持 txt/md/pdf/docx/pptx/xlsx，最大 20MB；上传后自动切分并索引</p>
                  </Upload.Dragger>

                  <div style={{ marginBottom: 16 }}>
                    <Magnet magnetStrength={5} padding={80}>
                      <Button icon={<PlusOutlined />} onClick={() => setTextOpen(true)}>
                        文本创建
                      </Button>
                    </Magnet>
                  </div>

                  <Table
                    rowKey="id"
                    size="middle"
                    dataSource={docs}
                    loading={docsLoading}
                    columns={docColumns}
                    pagination={{ pageSize: 10, showTotal: (total) => `共 ${total} 条` }}
                    locale={{ emptyText: "暂无文档，上传文件或创建文本开始" }}
                  />
                </div>
              ),
            },
            {
              key: "segments",
              label: "切片管理",
              children: (
                <div>
                  <div style={{ color: "#a9a6bd", fontSize: 12, marginBottom: 12 }}>
                    共 {segTotal} 个切片 · 禁用或删除后立即生效，检索时跳过对应切片
                  </div>
                  <Table
                    rowKey="id"
                    size="middle"
                    dataSource={segments}
                    loading={segLoading}
                    columns={segmentColumns}
                    pagination={{
                      current: segPage,
                      pageSize: segPageSize,
                      total: segTotal,
                      showTotal: (total) => `共 ${total} 条`,
                      onChange: (page, pageSize) => {
                        setSegPage(page);
                        setSegPageSize(pageSize);
                      },
                    }}
                  />
                </div>
              ),
            },
            {
              key: "retrieve",
              label: "检索调试",
              children: (
                <div>
                  <Flex gap={12} wrap align="center" style={{ marginBottom: 16 }}>
                    <Input.TextArea
                      rows={1}
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      onPressEnter={(e) => {
                        if (e.nativeEvent.isComposing) return;
                        e.preventDefault();
                        void doRetrieve();
                      }}
                      placeholder="输入检索问题，回车或点击「检索」"
                      style={{ maxWidth: 420 }}
                    />
                    <Select
                      allowClear
                      placeholder="方式（库默认）"
                      style={{ width: 190 }}
                      value={method}
                      onChange={(v) => setMethod(v ?? undefined)}
                      options={[
                        { value: "hybrid", label: "hybrid（向量+关键词）" },
                        { value: "vector", label: "vector（仅向量）" },
                        { value: "keyword", label: "keyword（仅关键词）" },
                      ]}
                    />
                    <InputNumber
                      min={1}
                      max={20}
                      placeholder="Top K（库默认）"
                      style={{ width: 150 }}
                      value={topK}
                      onChange={(v) => setTopK(v ?? null)}
                    />
                    <InputNumber
                      min={0}
                      max={1}
                      step={0.05}
                      placeholder="分数阈值（库默认）"
                      style={{ width: 170 }}
                      value={threshold}
                      onChange={(v) => setThreshold(v ?? null)}
                    />
                    <Button
                      type="primary"
                      icon={<SearchOutlined />}
                      loading={retrieving}
                      onClick={() => void doRetrieve()}
                    >
                      检索
                    </Button>
                  </Flex>

                  {retrieveResult === null ? (
                    <div className="page-empty">输入问题并点击「检索」，测试该知识库的实际召回效果</div>
                  ) : (
                    <>
                      <Alert
                        type="info"
                        showIcon
                        style={{ marginBottom: 16 }}
                        message="实际生效配置"
                        description={
                          <div style={{ fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace" }}>
                            方法 {retrieveResult.config_used.search_method} · Top K{" "}
                            {retrieveResult.config_used.top_k} · 分数阈值{" "}
                            {retrieveResult.config_used.score_threshold ?? "默认"} · 融合{" "}
                            {retrieveResult.config_used.fusion ?? "rrf"} · 命中{" "}
                            {retrieveResult.total} 条
                          </div>
                        }
                      />
                      {retrieveResult.hits.length === 0 ? (
                        <Empty description="未命中任何切片，可降低分数阈值或调整检索方式后重试" />
                      ) : (
                        <Flex vertical gap={12}>
                          {retrieveResult.hits.map((h) => (
                            <GlowCard key={h.segment_id} tilt={false}>
                              <Flex justify="space-between" align="center" wrap style={{ marginBottom: 8 }}>
                                <span style={{ color: "#fff", fontWeight: 600 }}>
                                  {h.document_name} · 第 {h.chunk_index} 段
                                </span>
                                <Tag color={scoreColor(h.score)}>score {h.score.toFixed(3)}</Tag>
                              </Flex>
                              <pre
                                style={{
                                  margin: 0,
                                  whiteSpace: "pre-wrap",
                                  wordBreak: "break-word",
                                  color: "#a9a6bd",
                                  fontSize: 13,
                                  fontFamily: "inherit",
                                  maxHeight: 240,
                                  overflowY: "auto",
                                }}
                              >
                                {h.content}
                              </pre>
                            </GlowCard>
                          ))}
                        </Flex>
                      )}
                    </>
                  )}
                </div>
              ),
            },
          ]}
        />

        <Modal
          title="创建文本文档"
          open={textOpen}
          onOk={submitText}
          onCancel={() => setTextOpen(false)}
          confirmLoading={textLoading}
          okText="创建"
          width={640}
          forceRender
        >
          <Form form={textForm} layout="vertical">
            <Form.Item name="name" label="文档名（可选）" extra="留空则取正文前 30 字">
              <Input placeholder="如：产品 FAQ" />
            </Form.Item>
            <Form.Item name="content" label="正文" rules={[{ required: true, message: "请输入正文内容" }]}>
              <Input.TextArea
                rows={10}
                maxLength={MAX_TEXT_SIZE}
                showCount
                placeholder={`纯文本内容，最大 ${MAX_TEXT_SIZE / 1024}KB（UTF-8 字节）`}
              />
            </Form.Item>
          </Form>
        </Modal>

        <Modal
          title={`切分预览 · ${previewDoc?.name ?? ""}`}
          open={previewOpen}
          onCancel={() => setPreviewOpen(false)}
          footer={null}
          width={760}
          forceRender
        >
          <Form form={previewForm} layout="vertical">
            <Flex gap={16} align="flex-end" wrap>
              <Form.Item
                name="chunk_size"
                label="分块大小（字符）"
                rules={[{ required: true, message: "请输入分块大小" }]}
                style={{ marginBottom: 12 }}
              >
                <InputNumber min={50} max={4000} style={{ width: 180 }} />
              </Form.Item>
              <Form.Item
                name="chunk_overlap"
                label="重叠长度（字符）"
                rules={[{ required: true, message: "请输入重叠长度" }]}
                style={{ marginBottom: 12 }}
              >
                <InputNumber min={0} max={previewOverlapMax} step={5} style={{ width: 160 }} />
              </Form.Item>
              <Form.Item style={{ marginBottom: 12 }}>
                <Button
                  type="primary"
                  loading={previewLoading}
                  onClick={() => {
                    if (previewDoc) void loadPreview(previewDoc);
                  }}
                >
                  重新预览
                </Button>
              </Form.Item>
            </Flex>
          </Form>
          <div style={{ color: "#a9a6bd", fontSize: 12, marginBottom: 8 }}>
            共 {previewChunks.length} 个切片 · 不落库，仅按当前参数预演切分效果
          </div>
          <div
            style={{
              maxHeight: 400,
              overflowY: "auto",
              border: "1px solid rgba(168, 85, 247, 0.22)",
              borderRadius: 8,
              padding: "0 8px",
            }}
          >
            {previewLoading ? (
              <div style={{ textAlign: "center", padding: "40px 0" }}>
                <Spin />
              </div>
            ) : previewChunks.length === 0 ? (
              <div style={{ padding: 24 }}>
                <Empty
                  image={Empty.PRESENTED_IMAGE_SIMPLE}
                  description="暂无切片，请调整参数后重新预览"
                />
              </div>
            ) : (
              <Collapse
                ghost
                size="small"
                items={previewChunks.map((c) => ({
                  key: c.index,
                  label: (
                    <Flex gap={8} align="flex-start" style={{ width: "100%" }}>
                      <Tag color="purple">#{c.index}</Tag>
                      <span
                        style={{ color: "#8f8ba8", fontSize: 12, whiteSpace: "nowrap", marginTop: 3 }}
                      >
                        {c.tokens} tokens
                      </span>
                      <div
                        style={{
                          flex: 1,
                          color: "#a9a6bd",
                          fontSize: 12,
                          display: "-webkit-box",
                          WebkitLineClamp: 3,
                          WebkitBoxOrient: "vertical",
                          overflow: "hidden",
                        }}
                      >
                        {c.content}
                      </div>
                    </Flex>
                  ),
                  children: (
                    <pre
                      style={{
                        margin: 0,
                        whiteSpace: "pre-wrap",
                        wordBreak: "break-word",
                        color: "#e5e5f0",
                        fontSize: 13,
                        fontFamily: "inherit",
                        maxHeight: 300,
                        overflowY: "auto",
                      }}
                    >
                      {c.content}
                    </pre>
                  ),
                }))}
              />
            )}
          </div>
        </Modal>
      </FadeContent>
    );
  }

  const readyCount = items.filter((d) => d.status === "ready").length;

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          知识库
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["文本数据的分割、向量化与检索的统一管理，可被 Agent 工具引用"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="知识库总数" value={items.length} hint="high_quality / economy" />
        <StatCard label="已就绪" value={readyCount} hint="索引完成，可被检索" />
      </div>

      <div style={{ marginBottom: 20 }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新建知识库
          </Button>
        </Magnet>
      </div>

      {items.length === 0 && !loading ? (
        <div className="page-empty">还没有知识库，点击上方「新建知识库」开始</div>
      ) : (
        <div className="page-card-grid">
          {items.map((d) => {
            const tech = TECH_META[d.indexing_technique] ?? { color: "default", label: d.indexing_technique };
            const referenced = d.tools.length > 0;
            return (
              <GlowCard key={d.id}>
                <div className="card-title-row">
                  <div className="card-title">{d.name}</div>
                  <Tag color={tech.color}>{tech.label}</Tag>
                </div>
                <div className="card-line">{d.description || "无描述"}</div>
                <div className="card-line">
                  状态：
                  <StatusBadge status={d.status} />
                  <span style={{ color: "#6b6885", fontSize: 12, marginLeft: 8 }}>
                    {d.embedding_model || "跟随 Provider"}
                  </span>
                </div>
                <div className="card-line">
                  <strong>{d.doc_count}</strong> 文档 · <strong>{d.segment_count}</strong> 切片
                </div>
                <div className="card-line">
                  被引用工具：
                  {referenced ? (
                    d.tools.map((t) => (
                      <Tag key={t.id} color="purple" style={{ marginTop: 4 }}>
                        {t.name}
                      </Tag>
                    ))
                  ) : (
                    <span style={{ color: "#6b6885" }}>未被引用</span>
                  )}
                </div>
                <div className="card-actions">
                  <Button size="small" onClick={() => navigate(`/datasets/${d.id}`)}>
                    文档管理
                  </Button>
                  <Button size="small" onClick={() => openEdit(d)}>
                    编辑
                  </Button>
                  <Tooltip title={referenced ? "已被工具引用，无法删除" : ""}>
                    <Popconfirm
                      title="确认删除？"
                      description="将级联删除全部文档与切片索引"
                      onConfirm={() => remove(d.id)}
                    >
                      <Button size="small" danger disabled={referenced}>
                        删除
                      </Button>
                    </Popconfirm>
                  </Tooltip>
                </div>
              </GlowCard>
            );
          })}
        </div>
      )}

      <Modal
        title={editing ? "编辑知识库" : "新建知识库"}
        open={open}
        onOk={submit}
        onCancel={() => setOpen(false)}
        width={680}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          initialValues={{
            indexing_technique: "high_quality",
            ...DEFAULT_INDEX_CONFIG,
            ...DEFAULT_RETRIEVE_CONFIG,
          }}
        >
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="如：产品手册" />
          </Form.Item>
          <Form.Item name="description" label="描述">
            <Input />
          </Form.Item>
          <Form.Item
            name="provider_id"
            label="Embedding Provider"
            rules={[{ required: true, message: "请选择提供 embedding 的 Provider" }]}
            extra="提供 embedding 的服务"
            tooltip="复用模型管理中的 Provider（OpenAI 兼容 /v1/embeddings）"
          >
            <Select
              disabled={!!editing}
              placeholder="选择 Provider"
              options={providers.map((p) => ({
                value: p.id,
                label: `${p.name}（${p.model_name}）`,
              }))}
            />
          </Form.Item>
          <Form.Item
            name="embedding_model"
            label="Embedding 模型"
            extra="留空则跟随 Provider 默认模型；可覆盖为 text-embedding-v3 / bge-m3 等"
          >
            <Input disabled={!!editing} placeholder="留空 = 跟随 Provider 默认模型" />
          </Form.Item>
          <Form.Item name="indexing_technique" label="索引技术">
            <Radio.Group disabled={!!editing}>
              <Radio.Button value="high_quality">高质量（向量 + 关键词）</Radio.Button>
              <Radio.Button value="economy">经济（仅关键词）</Radio.Button>
            </Radio.Group>
          </Form.Item>

          <Collapse
            ghost
            style={{ marginBottom: 8 }}
            defaultActiveKey={[]}
            items={[
              {
                key: "index",
                label: "切分配置（index_config）",
                forceRender: true,
                children: (
                  <>
                    <Form.Item name="chunk_size" label="分块大小（字符）" extra="50 - 4000，默认 600">
                      <InputNumber min={50} max={4000} style={{ width: "100%" }} />
                    </Form.Item>
                    <Form.Item
                      name="chunk_overlap"
                      label="重叠长度（字符）"
                      extra={`0 - ${chunkOverlapMax}，默认 60，步长 5`}
                      rules={[
                        {
                          validator: (_, v) =>
                            v == null || v <= chunkOverlapMax
                              ? Promise.resolve()
                              : Promise.reject(new Error("重叠长度不能超过分块大小 - 1")),
                        },
                      ]}
                    >
                      <InputNumber min={0} max={chunkOverlapMax} step={5} style={{ width: "100%" }} />
                    </Form.Item>
                    <Form.Item name="separators" label="分隔符（回车分隔多个）">
                      <Select mode="tags" tokenSeparators={[",", "，"]} placeholder="输入分隔符后回车" />
                    </Form.Item>
                    <Form.Item
                      name={["parent_chunk", "enabled"]}
                      label="父块切分"
                      valuePropName="checked"
                      extra="启用后为长文档生成父块，检索命中子块时可回填父块上下文"
                    >
                      <Switch />
                    </Form.Item>
                    <Form.Item
                      name={["parent_chunk", "chunk_size"]}
                      label="父块大小（字符）"
                      extra="600 - 8000，默认 1200"
                    >
                      <InputNumber min={600} max={8000} style={{ width: "100%" }} />
                    </Form.Item>
                  </>
                ),
              },
              {
                key: "retrieve",
                label: "检索配置（retrieve_config）",
                forceRender: true,
                children: (
                  <>
                    <Form.Item name="search_method" label="检索方式">
                      <Select
                        options={[
                          { value: "hybrid", label: "hybrid（向量 + 关键词融合）" },
                          { value: "vector", label: "vector（仅向量）" },
                          { value: "keyword", label: "keyword（仅关键词）" },
                        ]}
                      />
                    </Form.Item>
                    <Form.Item name="top_k" label="Top K" extra="1 - 20，默认 5">
                      <InputNumber min={1} max={20} style={{ width: "100%" }} />
                    </Form.Item>
                    <Form.Item name="score_threshold" label="分数阈值" extra="0 - 1，默认 0.3">
                      <InputNumber min={0} max={1} step={0.05} style={{ width: "100%" }} />
                    </Form.Item>
                    <Form.Item name="fusion" label="融合方式" extra="向量与关键词打分融合算法，默认 rrf">
                      <Select
                        options={[
                          { value: "rrf", label: "rrf（倒数排名融合）" },
                          { value: "minmax", label: "minmax（归一化加权）" },
                        ]}
                      />
                    </Form.Item>
                    <Form.Item
                      name={["parent_backfill", "enabled"]}
                      label="父块回填"
                      valuePropName="checked"
                      extra="命中子块时回填父块内容一并返回"
                    >
                      <Switch />
                    </Form.Item>
                    <Form.Item
                      name={["parent_backfill", "min_hits"]}
                      label="父块回填最小命中数"
                      extra="子块命中数达到该值才回填父块，1 - 10"
                    >
                      <InputNumber min={1} max={10} style={{ width: "100%" }} />
                    </Form.Item>
                    <Form.Item
                      name={["rerank", "enabled"]}
                      label="重排（Rerank）"
                      valuePropName="checked"
                      extra="检索后用 LLM 重排模型精排结果"
                    >
                      <Switch />
                    </Form.Item>
                    <Form.Item name={["rerank", "model"]} label="重排模型">
                      <Select
                        options={[
                          { value: "bge-reranker-v2-m3", label: "bge-reranker-v2-m3" },
                          { value: "bge-reranker-base", label: "bge-reranker-base" },
                        ]}
                      />
                    </Form.Item>
                    <Form.Item name={["rerank", "top_n"]} label="重排保留条数" extra="1 - 50，默认 5">
                      <InputNumber min={1} max={50} style={{ width: "100%" }} />
                    </Form.Item>
                  </>
                ),
              },
            ]}
          />
        </Form>
      </Modal>
    </FadeContent>
  );
}
