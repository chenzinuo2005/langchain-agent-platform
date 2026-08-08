import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Radio,
  Select,
  Switch,
  Tag,
} from "antd";
import { PlusOutlined } from "@ant-design/icons";
import { api } from "../api";
import type { DatasetItem, ToolItem } from "../types";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GlowCard from "../components/GlowCard";
import StatCard from "../components/StatCard";

const TYPE_META: Record<string, { color: string; label: string }> = {
  builtin: { color: "green", label: "自建" },
  mcp: { color: "blue", label: "MCP" },
  openapi: { color: "purple", label: "OpenAPI" },
  dataset: { color: "gold", label: "知识库" },
};

export default function Tools() {
  const [items, setItems] = useState<ToolItem[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<ToolItem | null>(null);
  const [toolType, setToolType] = useState<string>("builtin");
  const [form] = Form.useForm();
  const [testOpen, setTestOpen] = useState(false);
  const [testTool, setTestTool] = useState<ToolItem | null>(null);
  const [testArgs, setTestArgs] = useState<string>("{}");
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<string>("");

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setItems(await api<ToolItem[]>("/api/tools"));
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    api<DatasetItem[]>("/api/datasets")
      .then(setDatasets)
      .catch(() => undefined);
  }, []);

  const openCreate = () => {
    setEditing(null);
    setToolType("builtin");
    form.resetFields();
    setOpen(true);
  };

  const openEdit = (row: ToolItem) => {
    setEditing(row);
    setToolType(row.tool_type);
    const cfg = row.config_json as Record<string, unknown>;
    form.setFieldsValue({
      name: row.name,
      description: row.description,
      tool_type: row.tool_type,
      code: cfg.code as string,
      transport: (cfg.transport as string) || "http",
      url: cfg.url as string,
      spec_source: cfg.spec_source as string,
      selected_tools: (cfg.selected_tools as string[]) || [],
      dataset_id: cfg.dataset_id as number,
      top_k: cfg.top_k as number,
      score_threshold: cfg.score_threshold as number,
    });
    setOpen(true);
  };

  const submit = async () => {
    const values = await form.validateFields();
    const cfg: Record<string, unknown> = {};
    if (values.tool_type === "builtin") cfg.code = values.code;
    else if (values.tool_type === "mcp") {
      cfg.transport = values.transport;
      cfg.url = values.url;
    } else if (values.tool_type === "dataset") {
      cfg.dataset_id = values.dataset_id;
      if (values.top_k !== undefined && values.top_k !== null) cfg.top_k = values.top_k;
      if (values.score_threshold !== undefined && values.score_threshold !== null) {
        cfg.score_threshold = values.score_threshold;
      }
    } else {
      cfg.spec_source = values.spec_source;
      if (values.selected_tools?.length) cfg.selected_tools = values.selected_tools;
    }
    const body = {
      name: values.name,
      description: values.description,
      tool_type: values.tool_type,
      config_json: cfg,
    };
    try {
      if (editing) {
        await api(`/api/tools/${editing.id}`, { method: "PATCH", body: JSON.stringify(body) });
      } else {
        await api("/api/tools", { method: "POST", body: JSON.stringify(body) });
      }
      message.success("保存成功");
      setOpen(false);
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const preview = async (row: ToolItem) => {
    try {
      const r = await api<{ name: string; description: string }[]>(
        `/api/tools/${row.id}/preview`,
        { method: "POST" }
      );
      Modal.info({
        title: `工具列表（${r.length} 个）`,
        width: 560,
        content: (
          <div>
            {r.map((t) => (
              <div key={t.name} style={{ marginBottom: 6 }}>
                <b>{t.name}</b>
                <span style={{ color: "#888", marginLeft: 8 }}>{t.description}</span>
              </div>
            ))}
          </div>
        ),
      });
    } catch (e) {
      message.error(`加载失败: ${(e as Error).message}`);
    }
  };

  const openTest = (row: ToolItem) => {
    setTestTool(row);
    setTestArgs("{}");
    setTestResult("");
    setTestOpen(true);
  };

  const runTest = async () => {
    if (!testTool) return;
    setTesting(true);
    setTestResult("");
    try {
      const args = JSON.parse(testArgs);
      const r = await api<{ name: string; result: unknown }>(`/api/tools/${testTool.id}/test`, {
        method: "POST",
        body: JSON.stringify({ args }),
      });
      setTestResult(JSON.stringify(r.result, null, 2));
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setTesting(false);
    }
  };

  const remove = async (id: number) => {
    try {
      await api(`/api/tools/${id}`, { method: "DELETE" });
      message.success("已删除");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const usedCount = items.filter((t) => t.agents.length > 0).length;

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          工具管理
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["自建 Python 工具、MCP 服务与 OpenAPI 规范的统一注册中心"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="工具总数" value={items.length} hint="builtin / mcp / openapi" />
        <StatCard label="被引用" value={usedCount} hint="已被 Agent 绑定的工具" />
      </div>

      <div style={{ marginBottom: 20 }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新增工具
          </Button>
        </Magnet>
      </div>

      {items.length === 0 && !loading ? (
        <div className="page-empty">还没有注册工具，点击上方「新增工具」开始</div>
      ) : (
        <div className="page-card-grid">
          {items.map((t) => {
            const meta = TYPE_META[t.tool_type] ?? { color: "default", label: t.tool_type };
            return (
              <GlowCard key={t.id}>
                <div className="card-title-row">
                  <div className="card-title">{t.name}</div>
                  <Tag color={meta.color}>{meta.label}</Tag>
                </div>
                <div className="card-line">{t.description || "无描述"}</div>
                <div className="card-line">
                  关联 Agent：
                  {t.agents.length ? (
                    t.agents.map((a) => <Tag key={a.id} style={{ marginTop: 4 }}>{a.name}</Tag>)
                  ) : (
                    <span style={{ color: "#6b6885" }}>未绑定</span>
                  )}
                </div>
                <div className="card-line" style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  启用：
                <Switch
                  size="small"
                  checked={t.enabled}
                  onChange={async (checked) => {
                    try {
                      await api(`/api/tools/${t.id}`, {
                        method: "PATCH",
                        body: JSON.stringify({ enabled: checked }),
                      });
                      load();
                    } catch (e) {
                      message.error((e as Error).message);
                    }
                  }}
                />
                </div>
                <div className="card-actions">
                  <Button size="small" onClick={() => preview(t)}>
                    工具列表
                  </Button>
                  <Button size="small" onClick={() => openTest(t)}>
                    测试调用
                  </Button>
                  <Button size="small" onClick={() => openEdit(t)}>
                    编辑
                  </Button>
                  <Popconfirm title="确认删除？" onConfirm={() => remove(t.id)}>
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
        title={editing ? "编辑工具" : "新增工具"}
        open={open}
        onOk={submit}
        onCancel={() => setOpen(false)}
        width={720}
        forceRender
      >
        <Form form={form} layout="vertical" initialValues={{ tool_type: "builtin", transport: "http" }}>
          <Form.Item name="tool_type" label="工具类型">
            <Radio.Group
              onChange={(e) => setToolType(e.target.value)}
              disabled={!!editing}
            >
              <Radio.Button value="builtin">自建工具</Radio.Button>
              <Radio.Button value="mcp">MCP 导入</Radio.Button>
              <Radio.Button value="openapi">OpenAPI 导入</Radio.Button>
              <Radio.Button value="dataset">知识库检索</Radio.Button>
            </Radio.Group>
          </Form.Item>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input />
          </Form.Item>
          <Form.Item name="description" label="描述">
            <Input />
          </Form.Item>

          {toolType === "builtin" && (
            <Form.Item
              name="code"
              label="Python 函数代码"
              rules={[{ required: true }]}
              extra="定义带类型注解的函数，取最后定义的一个。例：def add(a: int, b: int) -> int: return a + b"
            >
              <Input.TextArea rows={8} style={{ fontFamily: "monospace" }} />
            </Form.Item>
          )}

          {toolType === "mcp" && (
            <>
              <Form.Item name="transport" label="传输方式">
                <Radio.Group>
                  <Radio.Button value="sse">SSE</Radio.Button>
                  <Radio.Button value="http">Streamable HTTP</Radio.Button>
                </Radio.Group>
              </Form.Item>
              <Form.Item name="url" label="Server 地址" rules={[{ required: true }]}>
                <Input placeholder="如：http://127.0.0.1:9000/mcp/" />
              </Form.Item>
            </>
          )}

          {toolType === "openapi" && (
            <>
              <Form.Item
                name="spec_source"
                label="OpenAPI 规范（URL 或 JSON/YAML 内容）"
                rules={[{ required: true }]}
              >
                <Input.TextArea rows={5} style={{ fontFamily: "monospace" }} />
              </Form.Item>
              <Form.Item name="selected_tools" label="勾选启用（留空=全部）" extra="保存后点表格中的「工具列表」查看可用工具名，再回来填写">
                <Select mode="tags" tokenSeparators={[",", "，"]} placeholder="输入工具名后回车" />
              </Form.Item>
            </>
          )}

          {toolType === "dataset" && (
            <>
              <Form.Item
                name="dataset_id"
                label="知识库"
                rules={[{ required: true, message: "请选择要检索的知识库" }]}
                extra="仅已就绪（ready）的知识库可选"
              >
                <Select
                  placeholder="选择知识库"
                  showSearch
                  optionFilterProp="label"
                  options={datasets.map((d) => ({
                    value: d.id,
                    label: `${d.name}（${d.status}）`,
                    disabled: d.status !== "ready",
                  }))}
                />
              </Form.Item>
              <Form.Item name="top_k" label="Top K" extra="1 - 20，留空=用知识库默认配置">
                <InputNumber min={1} max={20} style={{ width: "100%" }} />
              </Form.Item>
              <Form.Item name="score_threshold" label="分数阈值" extra="留空=用知识库默认配置">
                <InputNumber min={0} max={1} step={0.05} style={{ width: "100%" }} />
              </Form.Item>
            </>
          )}
        </Form>
      </Modal>

      <Modal
        title={`测试调用：${testTool?.name ?? ""}`}
        open={testOpen}
        onOk={runTest}
        onCancel={() => setTestOpen(false)}
        okText="调用"
        confirmLoading={testing}
      >
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 12 }}
          message="参数需符合工具的参数定义（JSON 格式）"
        />
        <Input.TextArea
          value={testArgs}
          onChange={(e) => setTestArgs(e.target.value)}
          rows={5}
          style={{ fontFamily: "monospace" }}
        />
        {testResult && (
          <pre
            style={{
              marginTop: 12,
              background: "#1b1630",
              padding: 12,
              borderRadius: 6,
              maxHeight: 240,
              overflow: "auto",
            }}
          >
            {testResult}
          </pre>
        )}
      </Modal>
    </FadeContent>
  );
}
