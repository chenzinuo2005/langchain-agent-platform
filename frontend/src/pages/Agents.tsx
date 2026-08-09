import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Button,
  Checkbox,
  Divider,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Radio,
  Select,
  Space,
  Spin,
  Switch,
  Table,
  Tag,
  Upload,
} from "antd";
import type { TableColumnsType } from "antd";
import {
  DownloadOutlined,
  ExperimentOutlined,
  PlusOutlined,
  SaveOutlined,
  ShareAltOutlined,
  UploadOutlined,
} from "@ant-design/icons";
import { api } from "../api";
import type {
  AgentItem,
  AgentVariables,
  EvalCreateBody,
  EvalItemResult,
  EvalRunItem,
  Provider,
  PromptVersionItem,
  ToolItem,
} from "../types";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GlowCard from "../components/GlowCard";
import StatCard from "../components/StatCard";

const MODE_META: Record<string, { color: string; label: string }> = {
  tool_calling: { color: "blue", label: "工具调用" },
  react: { color: "green", label: "ReAct" },
  plan_execute: { color: "orange", label: "Plan-Execute" },
};

const REASONING_EFFORTS = [
  { value: "", label: "跟随 Provider 默认（不传）" },
  { value: "none", label: "none" },
  { value: "minimal", label: "minimal" },
  { value: "low", label: "low" },
  { value: "medium", label: "medium" },
  { value: "high", label: "high" },
  { value: "xhigh", label: "xhigh" },
];

const VARIABLE_TYPES = [
  { value: "text", label: "单行文本" },
  { value: "textarea", label: "多行文本" },
  { value: "number", label: "数字" },
  { value: "select", label: "下拉选择" },
];

const EVAL_POLL_INTERVAL_MS = 2000;
const EVAL_POLL_MAX_TIMES = 90;

function splitCsvLine(line: string): string[] {
  const fields: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      fields.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  fields.push(cur);
  return fields;
}

export function parseEvalCsv(text: string): { question: string; reference?: string }[] {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const rows = lines.map((line) => {
    const fields = splitCsvLine(line);
    const question = fields[0].trim();
    const reference = fields.slice(1).join(",").trim();
    return reference ? { question, reference } : { question };
  });
  if (rows.length > 0 && /^(question|题目|问题)(\s|$)/i.test(rows[0].question)) {
    rows.shift();
  }
  return rows.filter((r) => r.question).slice(0, 100);
}

export function resolveShareUrl(shareUrl: string): string {
  return /^https?:\/\//.test(shareUrl)
    ? shareUrl
    : `${window.location.origin}${shareUrl.startsWith("/") ? shareUrl : `/${shareUrl}`}`;
}

async function downloadJson(path: string, filename: string): Promise<void> {
  const resp = await fetch(path);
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
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export default function Agents() {
  const [items, setItems] = useState<AgentItem[]>([]);
  const [providers, setProviders] = useState<Provider[]>([]);
  const [tools, setTools] = useState<ToolItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<AgentItem | null>(null);
  const [importing, setImporting] = useState(false);
  const [form] = Form.useForm();
  const navigate = useNavigate();

  const [shareUrl, setShareUrl] = useState<string | null>(null);

  const [evalOpen, setEvalOpen] = useState(false);
  const [evalAgent, setEvalAgent] = useState<AgentItem | null>(null);
  const [evalCsv, setEvalCsv] = useState("");
  const [evalJudge, setEvalJudge] = useState<number | undefined>(undefined);
  const [evalVersion, setEvalVersion] = useState<number | undefined>(undefined);
  const [versions, setVersions] = useState<PromptVersionItem[]>([]);
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalResult, setEvalResult] = useState<EvalRunItem | null>(null);
  const evalPollToken = useRef(0);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [a, p, t] = await Promise.all([
        api<AgentItem[]>("/api/agents"),
        api<Provider[]>("/api/providers"),
        api<ToolItem[]>("/api/tools"),
      ]);
      setItems(a);
      setProviders(p);
      setTools(t);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const openCreate = () => {
    setEditing(null);
    form.resetFields();
    setOpen(true);
  };

  const openEdit = (row: AgentItem) => {
    setEditing(row);
    form.setFieldsValue({
      ...row,
      variables: (row.variables ?? []).map((v) => ({
        name: v.name,
        label: v.label ?? "",
        type: v.type ?? "text",
        required: !!v.required,
        options: (v.options ?? []).map((o) => (typeof o === "string" ? o : String(o.value))),
      })),
    });
    setOpen(true);
  };

  const submit = async () => {
    const values = await form.validateFields();
    const variables: AgentVariables[] = ((values.variables as AgentVariables[] | undefined) ?? [])
      .filter((v) => v && typeof v.name === "string" && v.name.trim() !== "")
      .map((v) => ({
        name: v.name.trim(),
        label: v.label ?? "",
        type: v.type ?? "text",
        required: !!v.required,
        options: v.type === "select" ? (v.options ?? []) : undefined,
      }));
    const payload = { ...values, variables };
    try {
      if (editing) {
        await api(`/api/agents/${editing.id}`, {
          method: "PATCH",
          body: JSON.stringify(payload),
        });
      } else {
        await api("/api/agents", { method: "POST", body: JSON.stringify(payload) });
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
      await api(`/api/agents/${id}`, { method: "DELETE" });
      message.success("已删除");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const publish = async (row: AgentItem) => {
    try {
      const res = await api<{ published: boolean; share_url: string }>(
        `/api/agents/${row.id}/publish`,
        { method: "POST" }
      );
      setShareUrl(resolveShareUrl(res.share_url));
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const showShare = (row: AgentItem) => {
    if (!row.share_token) return;
    setShareUrl(resolveShareUrl(`/share/${row.share_token}`));
  };

  const unpublish = async (id: number) => {
    try {
      await api(`/api/agents/${id}/unpublish`, { method: "POST" });
      message.success("已撤销发布");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const copyShare = async () => {
    if (!shareUrl) return;
    try {
      await navigator.clipboard.writeText(shareUrl);
      message.success("链接已复制");
    } catch {
      message.warning("复制失败，请手动复制");
    }
  };

  const exportAgent = async (row: AgentItem) => {
    try {
      await downloadJson(`/api/agents/${row.id}/export`, `${row.name}.agent.json`);
      message.success("已导出");
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const importAgent = async (file: File) => {
    try {
      setImporting(true);
      const json = JSON.parse(await file.text());
      const res = await api<{ id: number; name: string }>("/api/agents/import", {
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

  const loadVersions = async (agentId: number) => {
    try {
      setVersions(await api<PromptVersionItem[]>(`/api/agents/${agentId}/prompts`));
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const saveSnapshot = async () => {
    if (!evalAgent) return;
    try {
      await api(`/api/agents/${evalAgent.id}/prompts`, { method: "POST", body: JSON.stringify({}) });
      message.success("已保存为版本快照");
      loadVersions(evalAgent.id);
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const openEval = (row: AgentItem) => {
    evalPollToken.current++;
    setEvalAgent(row);
    setEvalCsv("");
    setEvalJudge(undefined);
    setEvalVersion(undefined);
    setVersions([]);
    setEvalRunning(false);
    setEvalResult(null);
    setEvalOpen(true);
    void loadVersions(row.id);
  };

  const closeEval = () => {
    evalPollToken.current++;
    if (evalRunning) message.info("评测仍在后台执行，关闭窗口后任务将在后台继续完成");
    setEvalRunning(false);
    setEvalOpen(false);
  };

  const runEval = async (mode: "current" | "compare") => {
    const agent = evalAgent;
    if (!agent) return;
    const items = parseEvalCsv(evalCsv);
    if (items.length === 0) {
      message.warning("请先粘贴评测数据（每行 question,reference，首行表头自动跳过）");
      return;
    }
    if (mode === "compare" && !evalVersion) {
      message.warning("请先选择要对比的历史版本");
      return;
    }
    const token = ++evalPollToken.current;
    setEvalRunning(true);
    setEvalResult(null);
    try {
      const body: EvalCreateBody = { agent_id: agent.id, judge_provider_id: evalJudge, items };
      const path =
        mode === "compare"
          ? `/api/agents/${agent.id}/prompts/${evalVersion}/compare`
          : "/api/eval-runs";
      const created = await api<{ id: number; status: string }>(path, {
        method: "POST",
        body: JSON.stringify(body),
      });
      for (let i = 0; i < EVAL_POLL_MAX_TIMES; i++) {
        await new Promise((r) => setTimeout(r, EVAL_POLL_INTERVAL_MS));
        if (token !== evalPollToken.current) {
          setEvalRunning(false);
          return;
        }
        const run = await api<EvalRunItem>(`/api/eval-runs/${created.id}`);
        if (token !== evalPollToken.current) {
          setEvalRunning(false);
          return;
        }
        if (run.status === "succeeded" || run.status === "failed") {
          setEvalResult(run);
          setEvalRunning(false);
          return;
        }
      }
      message.warning("评测超时，任务仍在后台执行，请稍后查看");
      setEvalRunning(false);
    } catch (e) {
      message.error((e as Error).message);
      setEvalRunning(false);
    }
  };

  const providerName = (id: number) => providers.find((p) => p.id === id)?.name ?? `#${id}`;
  const toolNames = (ids: number[]) =>
    ids.map((id) => tools.find((t) => t.id === id)?.name ?? `#${id}`);

  const toolBoundCount = items.reduce((acc, a) => acc + a.tool_ids.length, 0);

  const evalColumns: TableColumnsType<EvalItemResult> = [
    {
      title: "版本",
      width: 80,
      render: () =>
        evalResult?.prompt_version ? (
          <Tag color="purple">v{evalResult.prompt_version}</Tag>
        ) : (
          <Tag color="blue">当前</Tag>
        ),
    },
    { title: "问题", dataIndex: "question", ellipsis: true },
    { title: "回复", dataIndex: "reply", ellipsis: true },
    {
      title: "分数",
      dataIndex: "score",
      width: 90,
      render: (score: number) => (
        <Tag color={score >= 8 ? "green" : score >= 6 ? "blue" : "orange"}>{score}/10</Tag>
      ),
    },
    { title: "理由", dataIndex: "reason", ellipsis: true },
    {
      title: "耗时",
      dataIndex: "latency_ms",
      width: 90,
      render: (v: number) => `${v} ms`,
    },
    {
      title: "状态",
      width: 80,
      render: (_, r) => (r.error ? <Tag color="red">失败</Tag> : <Tag color="green">通过</Tag>),
    },
  ];

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          Agent 构建
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["组合模型与工具，选择推理模式，一键构建可调试的 Agent"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="Agent 总数" value={items.length} hint="已构建的实例" />
        <StatCard label="工具绑定" value={toolBoundCount} hint="累计绑定工具次数" />
        <StatCard label="已发布" value={items.filter((a) => a.published).length} hint="对外可分享" />
      </div>

      <div style={{ marginBottom: 20, display: "flex", gap: 12, alignItems: "center" }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新建 Agent
          </Button>
        </Magnet>
        <Upload
          accept=".json,application/json"
          showUploadList={false}
          beforeUpload={(file) => {
            void importAgent(file);
            return false;
          }}
        >
          <Button icon={<UploadOutlined />} loading={importing}>
            导入
          </Button>
        </Upload>
      </div>

      {items.length === 0 && !loading ? (
        <div className="page-empty">还没有 Agent，点击上方「新建 Agent」开始构建</div>
      ) : (
        <div className="page-card-grid">
          {items.map((row) => {
            const modeMeta = MODE_META[row.reasoning_mode] ?? { color: "default", label: row.reasoning_mode };
            return (
              <GlowCard key={row.id}>
                <div className="card-title-row">
                  <div className="card-title">{row.name}</div>
                  <Space size={4}>
                    {row.published && <Tag color="green">已发布</Tag>}
                    <Tag color={modeMeta.color}>{modeMeta.label}</Tag>
                  </Space>
                </div>
                <div className="card-line">{row.description || "无描述"}</div>
                <div className="card-line">
                  模型：<strong>{providerName(row.provider_id)}</strong>
                </div>
                <div className="card-line">
                  工具：
                  {row.tool_ids.length ? (
                    toolNames(row.tool_ids).map((n) => <Tag key={n} style={{ marginTop: 4 }}>{n}</Tag>)
                  ) : (
                    <span style={{ color: "#6b6885" }}>未绑定</span>
                  )}
                </div>
                {row.variables && row.variables.length > 0 && (
                  <div className="card-line">
                    变量：{row.variables.map((v) => v.name).join("、")}
                  </div>
                )}
                <div className="card-actions">
                  <Magnet magnetStrength={4} padding={50}>
                    <Button
                      size="small"
                      type="primary"
                      ghost
                      onClick={() => navigate(`/chat/${row.id}`)}
                    >
                      调试对话
                    </Button>
                  </Magnet>
                  <Button size="small" icon={<ExperimentOutlined />} onClick={() => openEval(row)}>
                    评测
                  </Button>
                  {row.published ? (
                    <>
                      <Button size="small" icon={<ShareAltOutlined />} onClick={() => showShare(row)}>
                        分享
                      </Button>
                      <Popconfirm title="确认撤销发布？分享链接将立即失效" onConfirm={() => unpublish(row.id)}>
                        <Button size="small" danger>
                          撤销
                        </Button>
                      </Popconfirm>
                    </>
                  ) : (
                    <Button
                      size="small"
                      type="primary"
                      ghost
                      icon={<ShareAltOutlined />}
                      onClick={() => publish(row)}
                    >
                      发布
                    </Button>
                  )}
                  <Button size="small" icon={<DownloadOutlined />} onClick={() => exportAgent(row)}>
                    导出
                  </Button>
                  <Button size="small" onClick={() => openEdit(row)}>
                    编辑
                  </Button>
                  <Popconfirm title="确认删除？" onConfirm={() => remove(row.id)}>
                    <Button size="small" danger>
                      删除
                    </Button>
                  </Popconfirm>
                </div>
              </GlowCard>
            );
          })}
        </div>
      )}

      <Modal
        title={editing ? "编辑 Agent" : "新建 Agent"}
        open={open}
        onOk={submit}
        onCancel={() => setOpen(false)}
        width={760}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          initialValues={{ reasoning_mode: "tool_calling", max_iterations: 10 }}
        >
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="如：订单查询助手" />
          </Form.Item>
          <Form.Item name="description" label="描述">
            <Input />
          </Form.Item>
          <Form.Item name="system_prompt" label="系统提示词">
            <Input.TextArea
              rows={6}
              placeholder="告诉 Agent 它是谁、负责什么、回答风格、边界等"
            />
          </Form.Item>
          <Form.Item name="reasoning_mode" label="推理模式">
            <Radio.Group>
              <Radio.Button value="tool_calling">工具调用（推荐）</Radio.Button>
              <Radio.Button value="react">ReAct</Radio.Button>
              <Radio.Button value="plan_execute">Plan-Execute</Radio.Button>
            </Radio.Group>
          </Form.Item>
          <Form.Item
            name="provider_id"
            label="绑定模型"
            rules={[{ required: true }]}
          >
            <Select
              placeholder="选择已配置的模型"
              options={providers.map((p) => ({
                value: p.id,
                label: `${p.name}（${p.model_name}）`,
              }))}
            />
          </Form.Item>
          <Form.Item name="tool_ids" label="绑定工具">
            <Checkbox.Group
              options={tools.map((t) => ({ value: t.id, label: t.name }))}
            />
          </Form.Item>
          <Space size="large">
            <Form.Item name="max_iterations" label="最大迭代轮数">
              <InputNumber min={1} max={50} />
            </Form.Item>
            <Form.Item name="temperature" label="温度（留空用模型默认）">
              <InputNumber min={0} max={2} step={0.1} />
            </Form.Item>
          </Space>
          <Form.Item name="reasoning_effort" label="推理档位">
            <Select
              options={REASONING_EFFORTS}
              placeholder="覆盖 Provider 的推理档位"
            />
          </Form.Item>
          <Divider plain style={{ marginTop: 8 }}>对话变量</Divider>
          <Form.List name="variables">
            {(fields, { add, remove }) => (
              <>
                {fields.map((field) => (
                  <div
                    key={field.key}
                    style={{
                      border: "1px solid rgba(168, 85, 247, 0.2)",
                      borderRadius: 8,
                      padding: 12,
                      marginBottom: 12,
                    }}
                  >
                    <Space size="small" wrap align="start">
                      <Form.Item
                        name={[field.name, "name"]}
                        rules={[{ required: true, message: "变量名必填" }]}
                        style={{ marginBottom: 8 }}
                      >
                        <Input placeholder="变量名（英文/下划线）" style={{ width: 170 }} />
                      </Form.Item>
                      <Form.Item name={[field.name, "label"]} style={{ marginBottom: 8 }}>
                        <Input placeholder="展示标签" style={{ width: 140 }} />
                      </Form.Item>
                      <Form.Item name={[field.name, "type"]} style={{ marginBottom: 8 }}>
                        <Select style={{ width: 130 }} options={VARIABLE_TYPES} />
                      </Form.Item>
                      <Form.Item
                        name={[field.name, "required"]}
                        valuePropName="checked"
                        label="必填"
                        style={{ marginBottom: 8 }}
                      >
                        <Switch size="small" />
                      </Form.Item>
                      <Button size="small" type="text" danger onClick={() => remove(field.name)}>
                        删除
                      </Button>
                    </Space>
                    <Form.Item
                      noStyle
                      shouldUpdate={(prev, cur) =>
                        prev.variables?.[field.name]?.type !== cur.variables?.[field.name]?.type
                      }
                    >
                      {({ getFieldValue }) =>
                        getFieldValue(["variables", field.name, "type"]) === "select" ? (
                          <Form.Item name={[field.name, "options"]} label="选项（回车添加）" style={{ marginBottom: 0 }}>
                            <Select mode="tags" open={false} placeholder="输入选项后回车" tokenSeparators={[","]} />
                          </Form.Item>
                        ) : null
                      }
                    </Form.Item>
                  </div>
                ))}
                <Button
                  size="small"
                  type="dashed"
                  icon={<PlusOutlined />}
                  onClick={() => add({ type: "text", required: false })}
                >
                  添加变量
                </Button>
              </>
            )}
          </Form.List>
        </Form>
      </Modal>

      <Modal title="分享链接" open={!!shareUrl} onOk={copyShare} okText="复制链接" onCancel={() => setShareUrl(null)}>
        <div
          style={{
            display: "flex",
            gap: 8,
            padding: 12,
            borderRadius: 8,
            border: "1px solid rgba(168, 85, 247, 0.25)",
            background: "rgba(168, 85, 247, 0.06)",
            wordBreak: "break-all",
            fontFamily: "ui-monospace, monospace",
            fontSize: 13,
            color: "#c4b5fd",
          }}
        >
          {shareUrl}
        </div>
        <div style={{ marginTop: 8, color: "#6b6885", fontSize: 12 }}>
          任何人打开此链接即可与该 Agent 对话，不消耗你的 Token
        </div>
      </Modal>

      <Modal
        title={`评测：${evalAgent?.name ?? ""}`}
        open={evalOpen}
        onCancel={closeEval}
        footer={null}
        width={860}
      >
        <Input.TextArea
          rows={8}
          value={evalCsv}
          onChange={(e) => setEvalCsv(e.target.value)}
          placeholder={"每行一条评测数据：question,reference\n首行若为表头（question/reference）会自动跳过\n最多 100 行，reference 可留空"}
        />
        <div style={{ marginTop: 8, color: "#6b6885", fontSize: 12 }}>
          已解析 {parseEvalCsv(evalCsv).length} 条（≤100）
        </div>
        <Space wrap style={{ marginTop: 12, width: "100%" }}>
          <Select
            style={{ minWidth: 240 }}
            placeholder="Judge 模型（留空=跟随 Agent 的 Provider）"
            allowClear
            value={evalJudge}
            onChange={setEvalJudge}
            options={providers.map((p) => ({
              value: p.id,
              label: `${p.name}（${p.model_name}）`,
            }))}
          />
          <Select
            style={{ minWidth: 220 }}
            placeholder="对比历史版本（可选）"
            allowClear
            value={evalVersion}
            onChange={setEvalVersion}
            options={versions.map((v) => ({
              value: v.version,
              label: `v${v.version}${v.note ? ` · ${v.note}` : ""} · ${v.created_at.slice(0, 16).replace("T", " ")}`,
            }))}
          />
          <Button size="small" icon={<SaveOutlined />} onClick={saveSnapshot} disabled={!evalAgent}>
            保存当前为快照
          </Button>
        </Space>
        <div style={{ marginTop: 12 }}>
          <Space wrap>
            <Button
              type="primary"
              icon={<ExperimentOutlined />}
              loading={evalRunning}
              disabled={!evalAgent}
              onClick={() => runEval("current")}
            >
              运行评测（当前版本）
            </Button>
            <Button
              loading={evalRunning}
              disabled={!evalAgent || !evalVersion}
              onClick={() => runEval("compare")}
            >
              用所选版本对比评测
            </Button>
          </Space>
        </div>

        {evalRunning && (
          <div className="obs-eval-running" style={{ textAlign: "center", padding: 32 }}>
            <Spin size="large" />
            <div style={{ marginTop: 12, color: "#a9a6bd" }}>评测执行中，逐题打分可能需要几分钟…</div>
          </div>
        )}

        {evalResult && (
          <div style={{ marginTop: 16 }}>
            <Space wrap style={{ marginBottom: 12 }}>
              <Tag color={evalResult.status === "succeeded" ? "green" : "red"}>
                {evalResult.status === "succeeded" ? "评测完成" : "评测失败"}
              </Tag>
              {evalResult.prompt_version != null && <Tag color="purple">v{evalResult.prompt_version}</Tag>}
              {evalResult.summary && (
                <>
                  <span style={{ color: "#a9a6bd" }}>
                    均分 <strong>{evalResult.summary.avg_score.toFixed(2)}</strong> / 10
                  </span>
                  <span style={{ color: "#a9a6bd" }}>
                    完成 <strong>{evalResult.summary.finished}</strong> / {evalResult.summary.total}
                  </span>
                </>
              )}
              {evalResult.error && (
                <span style={{ color: "#ff7875", fontSize: 12 }}>{evalResult.error}</span>
              )}
            </Space>
            <Table
              rowKey={(r, idx) => `${r.question}-${idx}`}
              size="small"
              dataSource={evalResult.items ?? []}
              columns={evalColumns}
              pagination={{ pageSize: 10, showTotal: (t) => `共 ${t} 条` }}
              locale={{ emptyText: "暂无结果" }}
            />
          </div>
        )}
      </Modal>
    </FadeContent>
  );
}
