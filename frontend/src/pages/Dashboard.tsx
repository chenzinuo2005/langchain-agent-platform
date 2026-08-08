import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button, message } from "antd";
import { PlusOutlined, MessageOutlined } from "@ant-design/icons";
import { api } from "../api";
import type { AgentItem, Provider, ToolItem } from "../types";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import CountUp from "../reactbits/TextAnimations/CountUp/CountUp";
import TextType from "../reactbits/TextAnimations/TextType/TextType";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";
import MagicBento from "../reactbits/Components/MagicBento/MagicBento";
import Magnet from "../reactbits/Animations/Magnet/Magnet";

export default function Dashboard() {
  const [providers, setProviders] = useState<Provider[]>([]);
  const [tools, setTools] = useState<ToolItem[]>([]);
  const [agents, setAgents] = useState<AgentItem[]>([]);
  const navigate = useNavigate();

  const load = useCallback(async () => {
    const [p, t, a] = await Promise.all([
      api<Provider[]>("/api/providers"),
      api<ToolItem[]>("/api/tools"),
      api<AgentItem[]>("/api/agents"),
    ]);
    setProviders(p);
    setTools(t);
    setAgents(a);
  }, []);

  useEffect(() => {
    load().catch((e) => message.error(`仪表盘数据加载失败: ${(e as Error).message}`));
  }, [load]);

  const enabledProviders = providers.filter((p) => p.enabled).length;
  const usedToolIds = new Set<number>();
  agents.forEach((a) => a.tool_ids.forEach((id) => usedToolIds.add(id)));
  const latestAgent = agents[agents.length - 1];
  const latestAgentName = latestAgent?.name ?? "暂无";

  const cards = [
    {
      color: "#120f17",
      label: "Providers",
      title: "模型配置",
      description: `${enabledProviders} 个已启用 / 共 ${providers.length} 个`,
      content: <CountUp to={providers.length} duration={1.5} className="dash-stat" />,
    },
    {
      color: "#120f17",
      label: "Tools",
      title: "工具注册",
      description: "builtin · mcp · openapi 三类来源",
      content: <CountUp to={tools.length} duration={1.5} className="dash-stat" />,
    },
    {
      color: "#120f17",
      label: "Agents",
      title: "Agent 实例",
      description: "tool_calling / react / plan_execute",
      content: <CountUp to={agents.length} duration={1.5} className="dash-stat" />,
    },
    {
      color: "#120f17",
      label: "Usage",
      title: "工具绑定",
      description: "被 Agent 引用的不同工具数",
      content: <CountUp to={usedToolIds.size} duration={1.5} className="dash-stat" />,
    },
    {
      color: "#120f17",
      label: "Latest",
      title: "最近 Agent",
      description: latestAgent
        ? `${latestAgent.reasoning_mode} · ${latestAgent.description || "无描述"}`
        : "还没有 Agent，去构建一个吧",
      content: (
        <div>
          <div className="dash-stat-label">名称</div>
          <div style={{ fontSize: 20, fontWeight: 600, color: "#fff", marginBottom: 8 }}>
            {latestAgentName}
          </div>
        </div>
      ),
    },
    {
      color: "#120f17",
      label: "Quick Start",
      title: "快速开始",
      description: "配置模型后即可构建 Agent 并调试",
      content: (
        <div className="dash-actions">
          <Magnet magnetStrength={4} padding={60}>
            <Button type="primary" icon={<PlusOutlined />} onClick={() => navigate("/models")}>
              配置模型
            </Button>
          </Magnet>
          <Magnet magnetStrength={4} padding={60}>
            <Button icon={<MessageOutlined />} onClick={() => navigate("/chat")}>
              去对话
            </Button>
          </Magnet>
        </div>
      ),
    },
  ];

  return (
    <FadeContent blur duration={800} threshold={0.05} className="dashboard-grid">
      <div className="page-header">
        <GradientText
          className="page-title-gt"
          colors={["#a855f7", "#ff9ffc", "#b497cf"]}
          animationSpeed={6}
        >
          Agent 平台总览
        </GradientText>
        <TextType
          className="page-subtitle"
          text={["配置模型 → 导入工具 → 构建 Agent", "鼠标滑过卡片，感受 Magic Bento 的魔力"]}
          typingSpeed={70}
          pauseDuration={2600}
          loop
          textColors={["#a9a6bd", "#a9a6bd"]}
        />
      </div>
      <MagicBento
        cards={cards}
        glowColor="168, 85, 247"
        spotlightRadius={320}
        particleCount={14}
        enableTilt
        enableMagnetism
        clickEffect
      />
    </FadeContent>
  );
}
