import { useCallback, useEffect, useRef, useState } from "react";
import { message, Select, Spin, Table, Tag } from "antd";
import type { TableColumnsType } from "antd";
import { api } from "../api";
import type {
  LLMCallLogItem,
  ObservabilitySummaryOut,
  TraceDetail,
  TraceItem,
  TraceListOut,
} from "../types";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import StatCard from "../components/StatCard";

const MODE_META: Record<string, { color: string; label: string }> = {
  tool_calling: { color: "blue", label: "工具调用" },
  react: { color: "green", label: "ReAct" },
  plan_execute: { color: "orange", label: "Plan-Execute" },
};

const STATUS_META: Record<string, { color: string; label: string }> = {
  success: { color: "green", label: "成功" },
  failed: { color: "red", label: "失败" },
};

const DAYS_OPTIONS = [
  { value: 7, label: "近 7 天" },
  { value: 30, label: "近 30 天" },
  { value: 90, label: "近 90 天" },
];

const formatTime = (v: string) => {
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? v : d.toLocaleString("zh-CN", { hour12: false });
};

function LogsTable({ traceId }: { traceId: number }) {
  const [logs, setLogs] = useState<LLMCallLogItem[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLogs(null);
    setFailed(false);
    api<TraceDetail>(`/api/observability/traces/${traceId}`)
      .then((d) => {
        if (!cancelled) setLogs(d.llm_call_logs);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [traceId]);

  if (failed) {
    return <span style={{ color: "#ff7875" }}>明细加载失败</span>;
  }
  if (!logs) {
    return <Spin size="small" />;
  }
  if (logs.length === 0) {
    return <span style={{ color: "#6b6885" }}>无 LLM 调用记录</span>;
  }
  return (
    <Table
      rowKey="id"
      size="small"
      dataSource={logs}
      pagination={false}
      columns={[
        { title: "模型", dataIndex: "model" },
        {
          title: "Token（入 / 出）",
          width: 140,
          render: (_, l) => `${l.prompt_tokens} / ${l.completion_tokens}`,
        },
        { title: "耗时", dataIndex: "latency_ms", width: 100, render: (v: number) => `${v} ms` },
        {
          title: "状态",
          width: 80,
          render: (_, l) =>
            l.error ? <Tag color="red">失败</Tag> : <Tag color="green">成功</Tag>,
        },
        { title: "错误", dataIndex: "error", ellipsis: true, render: (v: string) => v || "-" },
      ]}
    />
  );
}

export default function Observability() {
  const [days, setDays] = useState(7);
  const [summary, setSummary] = useState<ObservabilitySummaryOut | null>(null);
  const [traces, setTraces] = useState<TraceItem[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [loading, setLoading] = useState(false);
  const summarySeqRef = useRef(0);
  const tracesSeqRef = useRef(0);

  const loadSummary = useCallback(async () => {
    const seq = ++summarySeqRef.current;
    try {
      const d = await api<ObservabilitySummaryOut>(`/api/observability/summary?days=${days}`);
      if (seq !== summarySeqRef.current) return;
      setSummary(d);
    } catch (e) {
      if (seq !== summarySeqRef.current) return;
      message.error((e as Error).message);
    }
  }, [days]);

  const loadTraces = useCallback(async () => {
    const seq = ++tracesSeqRef.current;
    setLoading(true);
    try {
      const d = await api<TraceListOut>(
        `/api/observability/traces?page=${page}&page_size=${pageSize}`
      );
      if (seq !== tracesSeqRef.current) return;
      setTraces(d.items);
      setTotal(d.total);
    } catch (e) {
      if (seq !== tracesSeqRef.current) return;
      message.error((e as Error).message);
    } finally {
      if (seq === tracesSeqRef.current) setLoading(false);
    }
  }, [page, pageSize]);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  useEffect(() => {
    loadTraces();
  }, [loadTraces]);

  const columns: TableColumnsType<TraceItem> = [
    { title: "时间", dataIndex: "created_at", width: 170, render: formatTime },
    {
      title: "目标",
      width: 120,
      render: (_, r) => (
        <Tag color={r.target_type === "workflow" ? "purple" : "blue"}>
          {r.target_type === "workflow" ? "Workflow" : "Agent"} #{r.target_id}
        </Tag>
      ),
    },
    {
      title: "模式",
      dataIndex: "mode",
      width: 110,
      render: (mode: string) => {
        const meta = MODE_META[mode] ?? { color: "default", label: mode };
        return <Tag color={meta.color}>{meta.label}</Tag>;
      },
    },
    {
      title: "状态",
      dataIndex: "status",
      width: 90,
      render: (status: string) => {
        const meta = STATUS_META[status] ?? { color: "default", label: status };
        return <Tag color={meta.color}>{meta.label}</Tag>;
      },
    },
    {
      title: "耗时",
      dataIndex: "total_latency_ms",
      width: 100,
      render: (v: number) => `${v} ms`,
    },
    {
      title: "Token（入 / 出）",
      width: 140,
      render: (_, r) => `${r.prompt_tokens} / ${r.completion_tokens}`,
    },
    { title: "成本", dataIndex: "cost", width: 100, render: (v: number) => `$${v.toFixed(4)}` },
    { title: "错误", dataIndex: "error", ellipsis: true, render: (v: string) => v || "-" },
  ];

  const t = summary?.totals;
  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          观测中心
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["追踪每一次运行与调用，成本与失败一目了然"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="总请求" value={t?.runs ?? 0} hint={`近 ${days} 天`} />
        <StatCard label="成功" value={t?.success ?? 0} hint="运行成功" />
        <StatCard label="失败" value={t?.failed ?? 0} hint="运行失败" />
        <StatCard
          label="Token 消耗"
          value={(t?.prompt_tokens ?? 0) + (t?.completion_tokens ?? 0)}
          hint={`${(t?.prompt_tokens ?? 0).toLocaleString()} 入 / ${(t?.completion_tokens ?? 0).toLocaleString()} 出`}
        />
        <StatCard label="成本" value={t?.cost ?? 0} hint="美元" />
      </div>

      <div
        style={{
          display: "flex",
          justifyContent: "flex-end",
          alignItems: "center",
          marginBottom: 12,
        }}
      >
        <Select value={days} onChange={setDays} options={DAYS_OPTIONS} style={{ width: 120 }} />
      </div>

      <Table
        rowKey="id"
        size="middle"
        dataSource={traces}
        loading={loading}
        columns={columns}
        expandable={{
          expandedRowRender: (record) => <LogsTable traceId={record.id} />,
          expandRowByClick: true,
        }}
        pagination={{
          current: page,
          pageSize,
          total,
          showTotal: (n) => `共 ${n} 条`,
          onChange: (p, ps) => {
            setPage(p);
            setPageSize(ps);
          },
        }}
        locale={{ emptyText: "暂无运行记录" }}
      />
    </FadeContent>
  );
}
