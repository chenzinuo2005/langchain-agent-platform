import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Button,
  Checkbox,
  Form,
  Input,
  InputNumber,
  message,
  Modal,
  Popconfirm,
  Radio,
  Select,
  Space,
  Tag,
} from "antd";
import { PlusOutlined } from "@ant-design/icons";
import { api } from "../api";
import type { AgentItem, Provider, ToolItem } from "../types";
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

export default function Agents() {
  const [items, setItems] = useState<AgentItem[]>([]);
  const [providers, setProviders] = useState<Provider[]>([]);
  const [tools, setTools] = useState<ToolItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<AgentItem | null>(null);
  const [form] = Form.useForm();
  const navigate = useNavigate();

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
    form.setFieldsValue(row);
    setOpen(true);
  };

  const submit = async () => {
    const values = await form.validateFields();
    try {
      if (editing) {
        await api(`/api/agents/${editing.id}`, {
          method: "PATCH",
          body: JSON.stringify(values),
        });
      } else {
        await api("/api/agents", { method: "POST", body: JSON.stringify(values) });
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

  const providerName = (id: number) => providers.find((p) => p.id === id)?.name ?? `#${id}`;
  const toolNames = (ids: number[]) =>
    ids.map((id) => tools.find((t) => t.id === id)?.name ?? `#${id}`);

  const toolBoundCount = items.reduce((acc, a) => acc + a.tool_ids.length, 0);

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
      </div>

      <div style={{ marginBottom: 20 }}>
        <Magnet magnetStrength={5} padding={80}>
          <Button type="primary" icon={<PlusOutlined />} onClick={openCreate} loading={loading}>
            新建 Agent
          </Button>
        </Magnet>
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
                  <Tag color={modeMeta.color}>{modeMeta.label}</Tag>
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
        width={720}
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
        </Form>
      </Modal>
    </FadeContent>
  );
}
