import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import {
  Alert,
  Button,
  Input,
  Select,
  Space,
  Spin,
} from "antd";
import { SendOutlined } from "@ant-design/icons";
import { api } from "../api";
import { readSseStream } from "../sse";
import type { AgentItem, KbRetrievalEvent, ToolItem } from "../types";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import StatCard from "../components/StatCard";

interface ChatLog {
  type: "tool_call" | "tool_result" | "plan" | "step" | "reasoning" | "kb_retrieval";
  text: string;
  payload?: KbRetrievalEvent;
}

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  logs: ChatLog[];
  error?: boolean;
}

interface SseHandlers {
  token: (d: { content: string }) => void;
  reasoning: (d: { content: string }) => void;
  tool_call: (d: { name: string; args: unknown }) => void;
  tool_result: (d: { name: string; output: unknown }) => void;
  kb_retrieval: (d: KbRetrievalEvent) => void;
  plan: (d: { steps: string[] }) => void;
  step: (d: { task: string; result: string }) => void;
  answer: (d: { content: string }) => void;
  done: () => void;
  error: (d: { message: string }) => void;
}

/** 构造 kb_retrieval 日志文本：库名、命中条数与 top_hits 总分。 */
export function buildKbLogText(payload: KbRetrievalEvent): string {
  const totalScore = payload.top_hits.reduce((s, h) => s + (h.score ?? 0), 0).toFixed(2);
  return `知识库「${payload.dataset_name}」命中 ${payload.hits} 条片段，总分 ${totalScore}`;
}

async function streamChat(
  agentId: number,
  message: string,
  history: { role: string; content: string }[],
  handlers: SseHandlers,
  signal?: AbortSignal
) {
  const resp = await fetch(`/api/chat/${agentId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
    signal,
  });
  await readSseStream(resp, (event, data) => {
    handlers[event as keyof SseHandlers]?.(data as never);
  }, signal);
}

function KbRetrievalCard({ log }: { log: ChatLog }) {
  const hits = log.payload?.top_hits ?? [];
  return (
    <div
      className="chat-log chat-log--kb_retrieval"
      style={{
        border: "1px solid rgba(168, 85, 247, 0.45)",
        background: "rgba(88, 28, 135, 0.18)",
        borderRadius: 8,
        padding: "6px 10px",
        color: "#d8b4fe",
      }}
    >
      <div>{log.text}</div>
      {hits.length > 0 && (
        <details style={{ marginTop: 4 }}>
          <summary style={{ cursor: "pointer", color: "#a855f7" }}>
            命中片段（{hits.length}）
          </summary>
          {hits.map((h, i) => (
            <div key={i} style={{ marginTop: 6, color: "#c4b5fd", wordBreak: "break-word" }}>
              <b>{h.document_name ?? "未知来源"}</b>[{h.chunk_index}] score={h.score ?? 0}  {h.snippet ?? ""}
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

export default function TestChat() {
  const { agentId } = useParams();
  const [agents, setAgents] = useState<AgentItem[]>([]);
  const [tools, setTools] = useState<ToolItem[]>([]);
  const [currentId, setCurrentId] = useState<number>(agentId ? Number(agentId) : 0);
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const messagesRef = useRef<ChatMsg[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    Promise.all([
      api<AgentItem[]>("/api/agents"),
      api<ToolItem[]>("/api/tools"),
    ])
      .then(([a, t]) => {
        setAgents(a);
        setTools(t);
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (agentId) setCurrentId(Number(agentId));
  }, [agentId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = useCallback(async () => {
    const text = input.trim();
    if (!text || sending || !currentId) return;
    setInput("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, logs: [] },
      { role: "assistant", content: "", logs: [], error: false },
    ]);
    setSending(true);

    const appendToLast = (mutate: (m: ChatMsg) => ChatMsg) =>
      setMessages((prev) => {
        if (prev.length === 0) return prev;
        const last = prev[prev.length - 1];
        return [...prev.slice(0, -1), mutate(last)];
      });

    const history = messagesRef.current
      .filter((m) => !m.error && m.content.trim())
      .slice(-20)   // 只携带最近 20 轮，控制上下文长度
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      const controller = new AbortController();
      abortRef.current = controller;
      await streamChat(currentId, text, history, {
        token: (d) =>
          appendToLast((m) => ({ ...m, content: m.content + d.content, error: false })),
        reasoning: (d) =>
          appendToLast((m) => {
            const last = m.logs[m.logs.length - 1];
            const text = last?.type === "reasoning" ? last.text + d.content : d.content;
            return {
              ...m,
              logs: [
                ...m.logs.slice(0, last?.type === "reasoning" ? -1 : m.logs.length),
                { type: "reasoning", text: text.slice(-3000) },
              ],
            };
          }),
        tool_call: (d) =>
          appendToLast((m) => ({
            ...m,
            logs: [
              ...m.logs,
              { type: "tool_call", text: `调用 ${d.name}(${JSON.stringify(d.args)})` },
            ],
          })),
        tool_result: (d) =>
          appendToLast((m) => {
            const out = typeof d.output === "string" ? d.output : JSON.stringify(d.output);
            return {
              ...m,
              logs: [...m.logs, { type: "tool_result", text: `结果: ${out.slice(0, 200)}` }],
            };
          }),
        kb_retrieval: (d) =>
          appendToLast((m) => ({
            ...m,
            logs: [
              ...m.logs,
              {
                type: "kb_retrieval",
                text: buildKbLogText(d),
                payload: d,
              },
            ],
          })),
        plan: (d) =>
          appendToLast((m) => {
            const revised = m.logs.some((l) => l.type === "plan");
            return {
              ...m,
              logs: [
                ...m.logs,
                {
                  type: "plan",
                  text: `${revised ? "计划修订 → " : "计划: "}${d.steps
                    .map((s, i) => `${i + 1}. ${s}`)
                    .join("  ")}`,
                },
              ],
            };
          }),
        step: (d) =>
          appendToLast((m) => ({
            ...m,
            logs: [
              ...m.logs,
              {
                type: "step",
                text: `步骤完成「${d.task}」: ${d.result.slice(0, 200)}`,
              },
            ],
          })),
        answer: (d) => appendToLast((m) => ({ ...m, content: d.content, error: false })),
        done: () => setSending(false),
        error: (d) => appendToLast((m) => ({ ...m, content: d.message, error: true })),
      }, controller.signal);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      appendToLast((m) => ({ ...m, content: (e as Error).message, error: true }));
    } finally {
      if (abortRef.current?.signal.aborted === false) abortRef.current = null;
      setSending(false);
    }
  }, [input, sending, currentId]);

  return (
    <FadeContent blur duration={700} threshold={0.05} className="chat-page">
      <div style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 64px)" }}>
        <div className="page-header" style={{ marginBottom: 16 }}>
          <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
            测试对话
          </GradientText>
          <TextType
            className="page-subtitle"
            text={["选择 Agent 输入问题，实时观察工具调用与流式回复"]}
            typingSpeed={60}
            loop={false}
            textColors={["#a9a6bd"]}
          />
        </div>

        <div className="stat-strip" style={{ marginBottom: 16 }}>
          <StatCard label="可选 Agent" value={agents.length} hint="点击下方选择器切换" />
          <StatCard
            label="绑定工具"
            value={tools.filter((t) => t.agents.length > 0).length}
            hint="被 Agent 使用的工具数"
          />
        </div>

        <Space style={{ marginBottom: 12 }}>
          <span style={{ color: "#a9a6bd" }}>选择 Agent：</span>
          <Select
            style={{ width: 320 }}
            value={currentId || undefined}
            placeholder="请选择要调试的 Agent"
            onChange={(v) => {
              setCurrentId(v);
              setMessages([]);   // 切换 Agent 后清空旧会话，避免历史串味
              setSending(false);
            }}
            options={agents.map((a) => ({
              value: a.id,
              label: `${a.name}（${a.reasoning_mode}）`,
            }))}
          />
          <Button
            size="small"
            onClick={() => {
              setMessages([]);
              setSending(false);
            }}
          >
            重置会话
          </Button>
        </Space>

        <div className="chat-scroll">
          {messages.length === 0 && (
            <div style={{ color: "#9a97b0", textAlign: "center", marginTop: 48 }}>
              <TextType
                text={["选择上方 Agent，输入问题开始调试", "流式回复与工具调用过程将实时展示"]}
                typingSpeed={70}
                pauseDuration={3000}
                loop
                textColors={["#9a97b0", "#9a97b0"]}
              />
            </div>
          )}
          {messages.map((m, i) => (
            <div
              key={i}
              className={`chat-row ${m.role === "user" ? "chat-row--user" : "chat-row--assistant"}`}
            >
              {m.logs.map((log, j) =>
                log.type === "kb_retrieval" ? (
                  <KbRetrievalCard key={j} log={log} />
                ) : (
                  <div
                    key={j}
                    className={`chat-log chat-log--${log.type}`}
                  >
                    {log.text}
                  </div>
                )
              )}
              <div
                className={`chat-bubble ${m.role === "user" ? "chat-bubble--user" : m.error ? "chat-bubble--error" : "chat-bubble--assistant"}`}
              >
                {m.content ||
                  (m.role === "assistant" && sending && i === messages.length - 1 ? (
                    <Spin size="small" />
                  ) : null)}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <Space.Compact style={{ marginTop: 12 }}>
          <Input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPressEnter={send}
            placeholder="输入问题，Enter 发送"
            maxLength={20000}
            disabled={sending || !currentId}
          />
          <Magnet magnetStrength={4} padding={60}>
            <Button
              type="primary"
              icon={<SendOutlined />}
              onClick={send}
              loading={sending}
              disabled={!currentId}
            >
              发送
            </Button>
          </Magnet>
        </Space.Compact>
        {!currentId && (
          <Alert
            style={{ marginTop: 8 }}
            type="warning"
            showIcon
            message="请先在上方选择一个 Agent"
          />
        )}
      </div>
    </FadeContent>
  );
}
