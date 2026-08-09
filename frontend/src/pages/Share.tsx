import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { Alert, Button, Input, Space, Spin } from "antd";
import { SendOutlined } from "@ant-design/icons";
import { api } from "../api";
import { readSseStream } from "../sse";
import type { KbRetrievalEvent, ShareMeta } from "../types";
import { buildKbLogText } from "./TestChat";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";

interface ShareMsg {
  role: "user" | "assistant";
  content: string;
  logs: string[];
  error?: boolean;
}

interface ShareSseHandlers {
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

export default function Share() {
  const { token } = useParams();
  const [meta, setMeta] = useState<ShareMeta | null>(null);
  const [loadError, setLoadError] = useState("");
  const [messages, setMessages] = useState<ShareMsg[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const messagesRef = useRef<ShareMsg[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const metaLoadingRef = useRef<string | null>(null);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!token) return;
    // StrictMode 下 effect 双执行（mount→unmount→remount）会重复发请求：
    // 相同 token 且上一次请求未完成时直接跳过，完成后清除标记
    if (metaLoadingRef.current === token) return;
    metaLoadingRef.current = token;
    api<ShareMeta>(`/api/share/${token}`)
      .then(setMeta)
      .catch((e) => setLoadError((e as Error).message))
      .finally(() => {
        if (metaLoadingRef.current === token) metaLoadingRef.current = null;
      });
  }, [token]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = useCallback(async () => {
    const text = input.trim();
    if (!text || sending || !token) return;
    setInput("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, logs: [] },
      { role: "assistant", content: "", logs: [], error: false },
    ]);
    setSending(true);

    const appendToLast = (mutate: (m: ShareMsg) => ShareMsg) =>
      setMessages((prev) => {
        if (prev.length === 0) return prev;
        const last = prev[prev.length - 1];
        return [...prev.slice(0, -1), mutate(last)];
      });

    const history = messagesRef.current
      .filter((m) => !m.error && m.content.trim())
      .slice(-20)
      .map((m) => ({ role: m.role, content: m.content }));

    const handlers: ShareSseHandlers = {
      token: (d) =>
        appendToLast((m) => ({ ...m, content: m.content + d.content, error: false })),
      reasoning: (d) =>
        appendToLast((m) => ({ ...m, logs: [...m.logs, `思考：${d.content.slice(0, 500)}`] })),
      tool_call: (d) =>
        appendToLast((m) => ({
          ...m,
          logs: [...m.logs, `调用 ${d.name}(${JSON.stringify(d.args)})`],
        })),
      tool_result: (d) =>
        appendToLast((m) => {
          const out = typeof d.output === "string" ? d.output : JSON.stringify(d.output);
          return { ...m, logs: [...m.logs, `结果: ${out.slice(0, 200)}`] };
        }),
      kb_retrieval: (d) =>
        appendToLast((m) => ({ ...m, logs: [...m.logs, buildKbLogText(d)] })),
      plan: (d) =>
        appendToLast((m) => ({
          ...m,
          logs: [...m.logs, `计划: ${d.steps.map((s, i) => `${i + 1}. ${s}`).join("  ")}`],
        })),
      step: (d) =>
        appendToLast((m) => ({
          ...m,
          logs: [...m.logs, `步骤完成「${d.task}」: ${d.result.slice(0, 200)}`],
        })),
      answer: (d) => appendToLast((m) => ({ ...m, content: d.content, error: false })),
      done: () => setSending(false),
      error: (d) => appendToLast((m) => ({ ...m, content: d.message, error: true })),
    };

    try {
      const controller = new AbortController();
      abortRef.current = controller;
      const resp = await fetch(`/api/share/${token}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
        signal: controller.signal,
      });
      await readSseStream(resp, (event, data) => {
        handlers[event as keyof ShareSseHandlers]?.(data as never);
      }, controller.signal);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      appendToLast((m) => ({ ...m, content: (e as Error).message, error: true }));
    } finally {
      if (abortRef.current?.signal.aborted === false) abortRef.current = null;
      setSending(false);
    }
  }, [input, sending, token]);

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          height: "calc(100vh - 64px)",
          maxWidth: 860,
          margin: "0 auto",
        }}
      >
        <div className="page-header" style={{ marginBottom: 16 }}>
          <GradientText
            className="page-title-gt"
            colors={["#a855f7", "#ff9ffc", "#b497cf"]}
            animationSpeed={6}
          >
            {meta ? meta.name : "共享对话"}
          </GradientText>
          {meta?.description && <span className="page-subtitle">{meta.description}</span>}
        </div>

        {loadError && (
          <Alert style={{ marginBottom: 12 }} type="error" showIcon message={loadError} />
        )}

        <div className="chat-scroll" style={{ background: "rgba(20, 16, 32, 0.45)" }}>
          {messages.length === 0 && !loadError && (
            <div style={{ color: "#9a97b0", textAlign: "center", marginTop: 48 }}>
              输入问题开始体验
            </div>
          )}
          {messages.map((m, i) => (
            <div
              key={i}
              className={`chat-row ${m.role === "user" ? "chat-row--user" : "chat-row--assistant"}`}
            >
              {m.logs.length > 0 && (
                <details style={{ marginBottom: 6, fontSize: 12, color: "#9a97b0" }}>
                  <summary style={{ cursor: "pointer", color: "#a855f7" }}>
                    运行日志（{m.logs.length}）
                  </summary>
                  {m.logs.map((log, j) => (
                    <div key={j} style={{ marginTop: 4, wordBreak: "break-word" }}>
                      {log}
                    </div>
                  ))}
                </details>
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
            onPressEnter={(e) => {
              if (e.nativeEvent.isComposing) return;
              void send();
            }}
            placeholder="输入问题，Enter 发送"
            maxLength={20000}
            disabled={sending || !!loadError}
          />
          <Button
            type="primary"
            icon={<SendOutlined />}
            onClick={send}
            loading={sending}
            disabled={!!loadError}
          >
            发送
          </Button>
        </Space.Compact>
      </div>
    </FadeContent>
  );
}
