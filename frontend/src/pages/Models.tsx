import { useCallback, useEffect, useState } from "react";
import {
  Button,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Select,
  Switch,
  Tag,
} from "antd";
import { PlusOutlined } from "@ant-design/icons";
import { api } from "../api";
import type { Provider } from "../types";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import Magnet from "../reactbits/Animations/Magnet/Magnet";
import GlowCard from "../components/GlowCard";
import StatCard from "../components/StatCard";

const PROVIDER_TYPES = [
  { value: "custom", label: "自定义" },
  { value: "openai", label: "OpenAI" },
  { value: "deepseek", label: "DeepSeek" },
  { value: "qwen", label: "通义千问" },
];

const REASONING_EFFORTS = [
  { value: "", label: "模型默认（不传）" },
  { value: "none", label: "none" },
  { value: "minimal", label: "minimal" },
  { value: "low", label: "low" },
  { value: "medium", label: "medium" },
  { value: "high", label: "high" },
  { value: "xhigh", label: "xhigh" },
];

export default function Models() {
  const [items, setItems] = useState<Provider[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<Provider | null>(null);
  const [testing, setTesting] = useState<number | null>(null);
  const [form] = Form.useForm();

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setItems(await api<Provider[]>("/api/providers"));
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

  const openEdit = (row: Provider) => {
    setEditing(row);
    form.setFieldsValue({
      ...row,
      api_key: row.api_key || undefined,
      reasoning_effort: row.reasoning_effort || "",
      extra_llm_kwargs: JSON.stringify(row.extra_llm_kwargs ?? {}, null, 2),
    });
    setOpen(true);
  };

  const submit = async () => {
    const values = await form.validateFields();
    // 列表接口的 api_key 已脱敏；未修改（仍等于脱敏值）或留空 = 不修改 key，
    // 否则会把真实 key 覆盖成脱敏串
    if (editing && (!values.api_key || values.api_key === editing.api_key)) {
      delete values.api_key;
    }
    if (!values.reasoning_effort) values.reasoning_effort = null;
    if (values.extra_llm_kwargs !== undefined && values.extra_llm_kwargs !== null) {
      const raw = String(values.extra_llm_kwargs).trim();
      if (raw) {
        try {
          values.extra_llm_kwargs = JSON.parse(raw);
        } catch {
          message.error("透传参数不是合法 JSON");
          return;
        }
      } else {
        values.extra_llm_kwargs = {};
      }
    }
    try {
      if (editing) {
        await api(`/api/providers/${editing.id}`, {
          method: "PATCH",
          body: JSON.stringify(values),
        });
      } else {
        await api("/api/providers", {
          method: "POST",
          body: JSON.stringify(values),
        });
      }
      message.success("保存成功");
      setOpen(false);
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const test = async (row: Provider) => {
    setTesting(row.id);
    try {
      const r = await api<{ reply: string }>(`/api/providers/${row.id}/test`, {
        method: "POST",
      });
      message.success(`连接成功: ${r.reply}`);
    } catch (e) {
      message.error(`连接失败: ${(e as Error).message}`);
    } finally {
      setTesting(null);
    }
  };

  const remove = async (id: number) => {
    try {
      await api(`/api/providers/${id}`, { method: "DELETE" });
      message.success("已删除");
      load();
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const enabledCount = items.filter((p) => p.enabled).length;

  return (
    <FadeContent blur duration={700} threshold={0.05}>
      <div className="page-header">
        <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
          模型管理
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["管理 LLM Provider 连接配置", "支持 OpenAI / DeepSeek / 通义千问 / 自定义"]}
          typingSpeed={60}
          loop={false}
          textColors={["#a9a6bd", "#a9a6bd"]}
        />
      </div>

      <div className="stat-strip">
        <StatCard label="模型总数" value={items.length} hint="已配置的 Provider" />
        <StatCard label="已启用" value={enabledCount} hint="可被 Agent 使用" />
      </div>

      <div style={{ marginBottom: 20 }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新增模型
          </Button>
        </Magnet>
      </div>

      {items.length === 0 && !loading ? (
        <div className="page-empty">还没有配置模型，点击上方「新增模型」开始</div>
      ) : (
        <div className="page-card-grid">
          {items.map((p) => (
            <GlowCard key={p.id}>
              <div className="card-title-row">
                <div className="card-title">{p.name}</div>
                <Tag>{p.provider_type}</Tag>
              </div>
              <div className="card-line">
                模型：<strong>{p.model_name}</strong>
              </div>
              <div className="card-line">
                Base URL：<code>{p.base_url}</code>
              </div>
              <div className="card-line">
                API Key：<code>{p.api_key}</code>
              </div>
              <div className="card-line">
                默认温度：<strong>{p.temperature_default}</strong>
              </div>
              <div className="card-line" style={{ display: "flex", alignItems: "center", gap: 8 }}>
                启用：
                <Switch
                  size="small"
                  checked={p.enabled}
                  onChange={async (checked) => {
                    try {
                      await api(`/api/providers/${p.id}`, {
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
                <Magnet magnetStrength={4} padding={50}>
                  <Button
                    size="small"
                    loading={testing === p.id}
                    onClick={() => test(p)}
                  >
                    测试连接
                  </Button>
                </Magnet>
                <Button size="small" onClick={() => openEdit(p)}>
                  编辑
                </Button>
                <Popconfirm title="确认删除？" onConfirm={() => remove(p.id)}>
                  <Button size="small" danger>
                    删除
                  </Button>
                </Popconfirm>
              </div>
            </GlowCard>
          ))}
        </div>
      )}

      <Modal
        title={editing ? "编辑模型" : "新增模型"}
        open={open}
        onOk={submit}
        onCancel={() => setOpen(false)}
        forceRender
      >
        <Form form={form} layout="vertical" initialValues={{ provider_type: "custom", temperature_default: 0.7 }}>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="如：DeepSeek 主模型" />
          </Form.Item>
          <Form.Item name="provider_type" label="类型">
            <Select options={PROVIDER_TYPES} />
          </Form.Item>
          <Form.Item name="base_url" label="Base URL" rules={[{ required: true }]}>
            <Input placeholder="如：https://api.deepseek.com" />
          </Form.Item>
          <Form.Item
            name="api_key"
            label="API Key"
            rules={editing ? [] : [{ required: true }]}
            extra={editing ? "留空则不修改" : "平台内明文存储，请勿对外传播"}
          >
            <Input.Password placeholder="sk-..." />
          </Form.Item>
          <Form.Item name="model_name" label="模型 ID" rules={[{ required: true }]}>
            <Input placeholder="如：deepseek-chat" />
          </Form.Item>
          <Form.Item name="temperature_default" label="默认温度">
            <InputNumber min={0} max={2} step={0.1} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item name="reasoning_effort" label="推理档位">
            <Select
              options={REASONING_EFFORTS}
              placeholder="仅对支持 reasoning_effort 的模型生效"
            />
          </Form.Item>
          <Form.Item
            name="extra_llm_kwargs"
            label="透传参数（JSON）"
            extra='合并进请求体，如 {"thinking": {"type": "enabled", "budget_tokens": 16000}}；留空=不传'
          >
            <Input.TextArea
              rows={3}
              style={{ fontFamily: "monospace" }}
              placeholder='{"thinking": {"type": "enabled", "budget_tokens": 16000}}'
            />
          </Form.Item>
        </Form>
      </Modal>
    </FadeContent>
  );
}
