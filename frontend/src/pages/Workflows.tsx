import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Select,
  Space,
  Spin,
  Tag,
  Upload,
} from "antd";
import {
  DownloadOutlined,
  PlusOutlined,
  PlayCircleOutlined,
  StopOutlined,
  UploadOutlined,
} from "@ant-design/icons";
import { api } from "../api";
import { readSseStream } from "../sse";
import type { AgentItem, KbRetrievalEvent, WorkflowItem } from "../types";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import StatCard from "../components/StatCard";
import GlowCard from "../components/GlowCard";

type RunLogType = "dispatch" | "result" | "tool" | "plan" | "step" | "reasoning" | "kb_retrieval";

interface RunLog {
  type: RunLogType;
  text: string;
  agentId?: number;
  payload?: KbRetrievalEvent;
}

interface RunMsg {
  role: "user" | "assistant";
  content: string;
  logs: RunLog[];
  error?: boolean;
}

function KbRetrievalCard({ log }: { log: RunLog }) {
  const hits = log.payload?.top_hits ?? [];
  return (
    <div className="wf-kb-card">
      <div>{log.text}</div>
      {hits.length > 0 && (
        <details style={{ marginTop: 4 }}>
          <summary>命中片段（{hits.length}）</summary>
          {hits.map((h, i) => (
            <div key={i} className="wf-kb-card__hit">
              <b>{h.document_name ?? "未知来源"}</b>[{h.chunk_index}] score={h.score ?? 0} {h.snippet ?? ""}
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

/** 从子 Agent 工具名 agent_{id}_slug 中解析出 Agent id */
const agentIdFromToolName = (name: string): number | undefined => {
  const m = /^agent_(\d+)_/.exec(name);
  return m ? Number(m[1]) : undefined;
};

export default function Workflows() {
  const [items, setItems] = useState<WorkflowItem[]>([]);
  const [agents, setAgents] = useState<AgentItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<WorkflowItem | null>(null);
  const [importing, setImporting] = useState(false);
  const [form] = Form.useForm();

  const [runOpen, setRunOpen] = useState(false);
  const [runWorkflow, setRunWorkflow] = useState<WorkflowItem | null>(null);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState<RunMsg[]>([]);
  const messagesRef = useRef<RunMsg[]>([]);
  const timelineRef = useRef<HTMLDivElement>(null);
  const chatRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    timelineRef.current?.scrollTo({ top: timelineRef.current.scrollHeight, behavior: "smooth" });
    chatRef.current?.scrollTo({ top: chatRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [w, a] = await Promise.all([
        api<WorkflowItem[]>("/api/workflows"),
        api<AgentItem[]>("/api/agents"),
      ]);
      setItems(w);
      setAgents(a);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const agentName = (id: number) => agents.find((a) => a.id === id)?.name ?? `#${id}`;
  /** 工具名 → 展示名：子 Agent 显示友好名，其余原样 */
  const displayName = (toolName: string) => {
    const id = agentIdFromToolName(toolName);
    return id !== undefined ? agentName(id) : toolName;
  };

  const openCreate = () => {
    setEditing(null);
    form.resetFields();
    setOpen(true);
  };

  const openEdit = (row: WorkflowItem) => {
    setEditing(row);
    form.setFieldsValue(row);
    setOpen(true);
  };

  const submit = async () => {
    const values = await form.validateFields();
    try {
      if (editing) {
        await api(`/api/workflows/${editing.id}`, {
          method: "PATCH",
          body: JSON.stringify(values),
        });
      } else {
        await api("/api/workflows", { method: "POST", body: JSON.stringify(values) });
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
      await api(`/api/workflows/${id}`, { method: "DELETE" });
      message.success("已删除");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const exportWorkflow = async (row: WorkflowItem) => {
    try {
      const resp = await fetch(`/api/workflows/${row.id}/export`);
      if (!resp.ok) {
        let detail = resp.statusText;
        try {
          const body = await resp.json();
          detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body);
        } catch {
          /* 非 JSON 错误体，保留默认状态文本 */
        }
        throw new Error(detail);
      }
      const data = await resp.json();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${row.name}.workflow.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      message.success("已导出");
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const importWorkflow = async (file: File) => {
    try {
      setImporting(true);
      const json = JSON.parse(await file.text());
      const res = await api<{ id: number; name: string }>("/api/workflows/import", {
        method: "POST",
        body: JSON.stringify(json),
      });
      message.success(`导入成功：${res.name}`);
      load();
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setImporting(false);
    }
  };

  const openRun = (row: WorkflowItem) => {
    setRunWorkflow(row);
    setInput("");
    setMessages([]);
    setSending(false);
    setRunOpen(true);
  };

  const stopRun = () => {
    abortRef.current?.abort();
    setMessages((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      return [
        ...prev.slice(0, -1),
        {
          ...last,
          logs: [...last.logs, { type: "step", text: "已手动停止本次运行" }],
        },
      ];
    });
  };

  const send = async () => {
    const text = input.trim();
    if (!text || sending || !runWorkflow) return;
    setInput("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, logs: [] },
      { role: "assistant", content: "", logs: [], error: false },
    ]);
    setSending(true);

    const appendToLast = (mutate: (m: RunMsg) => RunMsg) =>
      setMessages((prev) => {
        if (prev.length === 0) return prev;
        const last = prev[prev.length - 1];
        return [...prev.slice(0, -1), mutate(last)];
      });

    const history = messagesRef.current
      .filter((m) => !m.error && m.content.trim())
      .slice(-20)
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      const controller = new AbortController();
      abortRef.current = controller;
      const resp = await fetch(`/api/workflows/${runWorkflow.id}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
        signal: controller.signal,
      });
      await readSseStream(
        resp,
        (event, data) => {
          if (event === "token") {
            appendToLast((m) => ({ ...m, content: m.content + (data as { content: string }).content }));
          } else if (event === "reasoning") {
            const d = data as { content: string };
            appendToLast((m) => {
              const last = m.logs[m.logs.length - 1];
              const isReasoning = last?.type === "reasoning";
              return {
                ...m,
                  logs: [
                    ...m.logs.slice(0, isReasoning ? -1 : m.logs.length),
                    {
                      type: "reasoning",
                      text: ((isReasoning ? last.text : "") + d.content).slice(-20000),
                    },
                  ],
              };
            });
          } else if (event === "tool_call") {
            const d = data as { name: string; args: { task?: string }; kind?: string };
            const isSub = d.kind === "sub_agent";
            const agentId = isSub ? agentIdFromToolName(d.name) : undefined;
            appendToLast((m) => ({
              ...m,
              logs: [
                ...m.logs,
                isSub
                  ? {
                      type: "dispatch",
                      text: d.args?.task ?? "",
                      agentId,
                    }
                  : {
                      type: "tool",
                      text: `调用工具「${displayName(d.name)}」: ${JSON.stringify(d.args ?? {})}`,
                    },
              ],
            }));
          } else if (event === "tool_result") {
            const d = data as { name: string; output: string };
            const out = typeof d.output === "string" ? d.output : JSON.stringify(d.output);
            const agentId = agentIdFromToolName(d.name);
            appendToLast((m) => ({
              ...m,
              logs: [
                ...m.logs,
                agentId !== undefined
                  ? { type: "result", text: out.slice(0, 600), agentId }
                  : { type: "tool", text: `「${displayName(d.name)}」返回: ${out.slice(0, 300)}` },
              ],
            }));
          } else if (event === "kb_retrieval") {
            const d = data as KbRetrievalEvent;
            appendToLast((m) => ({
              ...m,
              logs: [
                ...m.logs,
                {
                  type: "kb_retrieval",
                  text: `知识库「${d.dataset_name}」命中 ${d.hits} 条片段，总分 ${d.top_hits
                    .reduce((s, h) => s + (h.score ?? 0), 0)
                    .toFixed(2)}`,
                  payload: d,
                },
              ],
            }));
          } else if (event === "plan") {
            const d = data as { steps: string[] };
            appendToLast((m) => {
              const revised = m.logs.some((l) => l.type === "plan");
              return {
                ...m,
                logs: [
                  ...m.logs,
                  {
                    type: "plan",
                    text: `${revised ? "计划修订" : "制定计划"}: ${d.steps.map((s, i) => `${i + 1}. ${s}`).join("  ")}`,
                  },
                ],
              };
            });
          } else if (event === "step") {
            const d = data as { task: string; result: string };
            appendToLast((m) => ({
              ...m,
              logs: [
                ...m.logs,
                { type: "step", text: `「${d.task}」完成: ${d.result.slice(0, 300)}` },
              ],
            }));
          } else if (event === "answer") {
            const d = data as { content: string };
            appendToLast((m) => ({ ...m, content: d.content, error: false }));
          } else if (event === "done") {
            setSending(false);
          } else if (event === "error") {
            appendToLast((m) => ({ ...m, content: (data as { message: string }).message, error: true }));
          }
        },
        controller.signal
      );
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      appendToLast((m) => ({ ...m, content: (e as Error).message, error: true }));
    } finally {
      if (abortRef.current?.signal.aborted === false) abortRef.current = null;
      setSending(false);
    }
  };

  const agentOptions = agents.map((a) => ({
    value: a.id,
    label: `${a.name}（${a.reasoning_mode}）`,
  }));

  /** 执行时间线：拉平所有消息的日志，按序渲染节点 */
  const renderTimeline = () => {
    const logs: { msgIdx: number; log: RunLog }[] = [];
    messages.forEach((m, i) => {
      if (m.role === "assistant") m.logs.forEach((log) => logs.push({ msgIdx: i, log }));
    });

    const node = (log: RunLog, key: string) => {
      if (log.type === "reasoning") {
        return (
          <div key={key} className="wf-timeline__node">
            <span className="wf-timeline__dot wf-timeline__dot--reasoning" />
            <details className="wf-reasoning-details">
              <summary>推理过程（{log.text.length} 字）</summary>
              {log.text}
            </details>
          </div>
        );
      }
      if (log.type === "kb_retrieval") {
        return (
          <div key={key} className="wf-timeline__node">
            <span className="wf-timeline__dot wf-timeline__dot--kb" />
            <KbRetrievalCard log={log} />
          </div>
        );
      }
      const dotClass = {
        dispatch: "wf-timeline__dot--dispatch",
        result: "wf-timeline__dot--result",
        tool: "wf-timeline__dot--tool",
        plan: "wf-timeline__dot--plan",
        step: "wf-timeline__dot--result",
      }[log.type];
      const textClass = {
        dispatch: "wf-timeline__text--dispatch",
        result: "wf-timeline__text--result",
        tool: "wf-timeline__text--tool",
        plan: "wf-timeline__text--plan",
        step: "wf-timeline__text--result",
      }[log.type];
      return (
        <div key={key} className="wf-timeline__node">
          <span className={`wf-timeline__dot ${dotClass}`} />
          {log.agentId !== undefined && (
            <span className="wf-timeline__agent-tag">{agentName(log.agentId)}</span>
          )}
          <span className={textClass}>{log.type === "dispatch" ? `派遣执行: ${log.text}` : log.text}</span>
        </div>
      );
    };

    return (
      <div className="wf-timeline">
        {logs.map(({ msgIdx, log }, idx) => node(log, `${msgIdx}-${idx}`))}
        {sending && (
          <div className="wf-timeline__pending">
            <span className="wf-pulse" />
            {(() => {
              const last = logs[logs.length - 1]?.log;
              if (last?.type === "dispatch" && last.agentId !== undefined) {
                return `等待「${agentName(last.agentId)}」返回…`;
              }
              if (last?.type === "dispatch") return "等待子 Agent 返回…";
              return "编排器执行中…";
            })()}
          </div>
        )}
      </div>
    );
  };

  /** 对话列：仅展示用户目标与编排器最终答复 */
  const renderChat = () => {
    if (messages.length === 0) {
      return (
        <div style={{ color: "#9a97b0", textAlign: "center", marginTop: 48, padding: "0 12px" }}>
          <TextType
            text={["输入总体目标，编排器自动拆解并派遣子 Agent", "左侧时间线实时展示执行过程"]}
            typingSpeed={70}
            pauseDuration={3000}
            loop
            textColors={["#9a97b0", "#9a97b0"]}
          />
        </div>
      );
    }
    return messages.map((m, i) => (
      <div
        key={i}
        className={`chat-row ${m.role === "user" ? "chat-row--user" : "chat-row--assistant"}`}
      >
        <div
          className={`chat-bubble ${m.role === "user" ? "chat-bubble--user" : m.error ? "chat-bubble--error" : "chat-bubble--assistant"}`}
        >
          {m.content ||
            (m.role === "assistant" && sending && i === messages.length - 1 ? (
              <Spin size="small" />
            ) : null)}
        </div>
      </div>
    ));
  };

  /** 运行状态标签 */
  const runState = (() => {
    if (sending) {
      return (
        <span className="wf-run-status__state">
          <Spin size="small" />
          运行中…
        </span>
      );
    }
    const last = messages[messages.length - 1];
    if (!last) return null;
    if (last.error) {
      return (
        <span className="wf-run-status__state">
          <Tag color="red">出错</Tag>
        </span>
      );
    }
    return (
      <span className="wf-run-status__state">
        <Tag color="green">已完成</Tag>
      </span>
    );
  })();

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          多 Agent 编排
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["一个编排器统一调度多个专家助手，协作完成复杂任务"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="Workflow 总数" value={items.length} hint="编排任务流" />
        <StatCard label="可用 Agent" value={agents.length} hint="可作为编排器或子 Agent" />
      </div>

      <div style={{ marginBottom: 20, display: "flex", gap: 12, alignItems: "center" }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新建 Workflow
          </Button>
        </Magnet>
        <Upload
          accept=".json,application/json"
          showUploadList={false}
          beforeUpload={(file) => {
            void importWorkflow(file);
            return false;
          }}
        >
          <Button icon={<UploadOutlined />} loading={importing}>
            导入
          </Button>
        </Upload>
      </div>

      {items.length === 0 && !loading ? (
        <div className="page-empty">还没有 Workflow，点击上方「新建 Workflow」开始编排</div>
      ) : (
        <div className="page-card-grid">
          {items.map((w) => (
            <GlowCard key={w.id}>
              <div className="card-title-row">
                <div className="card-title">{w.name}</div>
                <Tag color="purple">编排</Tag>
              </div>
              <div className="card-line">{w.description || "无描述"}</div>
              <div className="card-line">
                编排器：<strong>{agentName(w.orchestrator_agent_id)}</strong>
              </div>
              <div className="card-line">
                子 Agent：
                {w.child_agent_ids.length ? (
                  w.child_agent_ids.map((id) => (
                    <Tag key={id} style={{ marginTop: 4 }}>{agentName(id)}</Tag>
                  ))
                ) : (
                  <span style={{ color: "#6b6885" }}>未添加</span>
                )}
              </div>
              <div className="card-line">最大迭代：{w.max_iterations}</div>
              <div className="card-line">子 Agent 预算：{w.max_sub_agent_calls}</div>
              <div className="card-actions">
                <Magnet magnetStrength={4} padding={50}>
                  <Button
                    size="small"
                    type="primary"
                    ghost
                    icon={<PlayCircleOutlined />}
                    disabled={w.child_agent_ids.length === 0}
                    onClick={() => openRun(w)}
                  >
                    运行
                  </Button>
                </Magnet>
                <Button size="small" icon={<DownloadOutlined />} onClick={() => exportWorkflow(w)}>
                  导出
                </Button>
                <Button size="small" onClick={() => openEdit(w)}>编辑</Button>
                <Popconfirm title="确认删除？" onConfirm={() => remove(w.id)}>
                  <Button size="small" danger>删除</Button>
                </Popconfirm>
              </div>
            </GlowCard>
          ))}
        </div>
      )}

      <Modal
        title={editing ? "编辑 Workflow" : "新建 Workflow"}
        open={open}
        onOk={submit}
        onCancel={() => setOpen(false)}
        width={640}
        forceRender
      >
        <Form form={form} layout="vertical" initialValues={{ max_iterations: 15, max_sub_agent_calls: 20 }}>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="如：数据查询与报告生成" />
          </Form.Item>
          <Form.Item name="description" label="描述">
            <Input />
          </Form.Item>
          <Form.Item
            name="orchestrator_agent_id"
            label="编排器（负责拆解与调度，可绑定调度专用工具）"
            rules={[{ required: true }]}
          >
            <Select placeholder="选择编排 Agent" options={agentOptions} />
          </Form.Item>
          <Form.Item
            name="child_agent_ids"
            label="子 Agent（专家助手，可多选）"
            extra="运行时每个子 Agent 会独立加载其模型与工具"
          >
            <Select mode="multiple" placeholder="选择被调度的专家助手" options={agentOptions} />
          </Form.Item>
          <Form.Item name="max_iterations" label="最大迭代轮数">
            <InputNumber min={1} max={100} />
          </Form.Item>
          <Form.Item
            name="max_sub_agent_calls"
            label="子 Agent 派遣预算"
            extra="单次运行内可调用的子 Agent 总次数上限，防止编排器失控调度"
          >
            <InputNumber min={1} max={500} />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={`运行：${runWorkflow?.name ?? ""}`}
        open={runOpen}
        onCancel={() => {
          abortRef.current?.abort();
          setRunOpen(false);
        }}
        footer={null}
        width={920}
        styles={{ body: { height: "60vh" } }}
      >
        <div className="wf-run-body">
          <div className="wf-run-status">
            <span className="wf-run-status__name">{runWorkflow?.name}</span>
            {runWorkflow && (
              <>
                <Tag color="purple">编排器 {agentName(runWorkflow.orchestrator_agent_id)}</Tag>
                {runWorkflow.child_agent_ids.map((id) => (
                  <Tag key={id}>{agentName(id)}</Tag>
                ))}
                <span className="wf-timeline__text--muted">预算 {runWorkflow.max_sub_agent_calls} 次派遣</span>
              </>
            )}
            {runState}
          </div>

          <div className="wf-run-cols">
            <div className="wf-run-col">
              <div className="wf-run-col__header">
                <span>执行时间线</span>
                {sending && <span style={{ display: "flex", alignItems: "center", gap: 6 }}><span className="wf-pulse" />实时</span>}
              </div>
              <div className="wf-run-col__scroll" ref={timelineRef}>
                {renderTimeline()}
              </div>
            </div>
            <div className="wf-run-col">
              <div className="wf-run-col__header">
                <span>对话</span>
                <span style={{ color: "#6b6885" }}>{messages.length / 2 || 0} 轮</span>
              </div>
              <div className="wf-run-col__scroll" ref={chatRef}>
                {renderChat()}
              </div>
            </div>
          </div>

          <Space.Compact className="wf-run-input" style={{ width: "100%" }}>
            <Input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onPressEnter={send}
              placeholder="输入总体目标，Enter 发送"
              maxLength={20000}
              disabled={sending || !runWorkflow}
            />
            <Button danger icon={<StopOutlined />} disabled={!sending} onClick={stopRun}>
              停止
            </Button>
            <Button type="primary" onClick={send} loading={sending} disabled={!runWorkflow}>
              发送
            </Button>
          </Space.Compact>
          {runWorkflow && runWorkflow.child_agent_ids.length === 0 && (
            <Alert style={{ marginTop: 8 }} type="warning" showIcon message="该 Workflow 未配置子 Agent" />
          )}
        </div>
      </Modal>
    </FadeContent>
  );
}
