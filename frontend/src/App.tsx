import { Suspense, lazy, useMemo } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { Layout, Spin } from "antd";
import Aurora from "./reactbits/Backgrounds/Aurora/Aurora";
import ClickSpark from "./reactbits/Animations/ClickSpark/ClickSpark";
import LineSidebar from "./reactbits/Components/LineSidebar/LineSidebar";

const Dashboard = lazy(() => import("./pages/Dashboard"));
const Models = lazy(() => import("./pages/Models"));
const Tools = lazy(() => import("./pages/Tools"));
const Datasets = lazy(() => import("./pages/Datasets"));
const Agents = lazy(() => import("./pages/Agents"));
const TestChat = lazy(() => import("./pages/TestChat"));
const Workflows = lazy(() => import("./pages/Workflows"));
const Share = lazy(() => import("./pages/Share"));
const NotFound = lazy(() => import("./pages/NotFound"));
// TODO(下一轮): 创建 pages/Observability.tsx 后取消以下注释
// const Observability = lazy(() => import("./pages/Observability"));

const NAV_ITEMS = [
  { path: "/dashboard", label: "仪表盘" },
  { path: "/models", label: "模型管理" },
  { path: "/tools", label: "工具管理" },
  { path: "/datasets", label: "知识库" },
  { path: "/agents", label: "Agent 构建" },
  { path: "/workflows", label: "多 Agent 编排" },
  { path: "/chat", label: "测试对话" },
  // TODO(下一轮): Observability 页面就绪后取消注释
  // { path: "/observability", label: "观测" },
];

export default function App() {
  const navigate = useNavigate();
  const location = useLocation();
  const activeIndex = useMemo(() => {
    const i = NAV_ITEMS.findIndex((n) => location.pathname.startsWith(n.path));
    return i >= 0 ? i : 0;
  }, [location.pathname]);

  return (
    <ClickSpark sparkColor="#a855f7" sparkSize={8} sparkRadius={18} sparkCount={6}>
      <div style={{ position: "fixed", inset: 0, zIndex: 0 }}>
        <Aurora colorStops={["#4c1d95", "#a855f7", "#2e1065"]} amplitude={0.8} blend={0.65} />
      </div>
      <div style={{ position: "relative", zIndex: 1, minHeight: "100vh" }}>
        <Layout style={{ minHeight: "100vh", background: "transparent" }}>
          <Layout.Sider
            width={260}
            style={{
              position: "sticky",
              top: 0,
              height: "100vh",
              borderRight: "1px solid rgba(168, 85, 247, 0.15)",
            }}
          >
            <div
              style={{
                color: "#fff",
                fontSize: 18,
                fontWeight: 700,
                textAlign: "center",
                padding: "28px 0 8px",
                letterSpacing: 2,
              }}
            >
              Agent 搭建平台
            </div>
            <div style={{ padding: "20px 0 0 40px" }}>
              <LineSidebar
                key={location.pathname}
                items={NAV_ITEMS.map((n) => n.label)}
                defaultActive={activeIndex}
                onItemClick={(i) => navigate(NAV_ITEMS[i].path)}
                accentColor="#a855f7"
                textColor="#a9a6bd"
                markerColor="#4b4a63"
                showIndex
                showMarker
                itemGap={18}
                fontSize={1.05}
              />
            </div>
          </Layout.Sider>
          <Layout style={{ background: "transparent" }}>
            <Layout.Content style={{ padding: 32 }}>
              <Suspense
                fallback={
                  <div style={{ display: "flex", justifyContent: "center", padding: "96px 0" }}>
                    <Spin size="large" />
                  </div>
                }
              >
                <Routes>
                  <Route path="/" element={<Navigate to="/dashboard" replace />} />
                  <Route path="/dashboard" element={<Dashboard />} />
                  <Route path="/models" element={<Models />} />
                  <Route path="/tools" element={<Tools />} />
                  <Route path="/datasets" element={<Datasets />} />
                  <Route path="/datasets/:id" element={<Datasets />} />
                  <Route path="/agents" element={<Agents />} />
                  <Route path="/workflows" element={<Workflows />} />
                  <Route path="/chat" element={<TestChat />} />
                  <Route path="/chat/:agentId" element={<TestChat />} />
                  <Route path="/share/:token" element={<Share />} />
                  {/* TODO(下一轮): 创建 pages/Observability.tsx 后取消以下注释 */}
                  {/* <Route path="/observability" element={<Observability />} /> */}
                  <Route path="*" element={<NotFound />} />
                </Routes>
              </Suspense>
            </Layout.Content>
          </Layout>
        </Layout>
      </div>
    </ClickSpark>
  );
}
