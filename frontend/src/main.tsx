import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { ConfigProvider, theme } from "antd";
import zhCN from "antd/locale/zh_CN";
import App from "./App";
import "./styles/global.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ConfigProvider
      locale={zhCN}
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorPrimary: "#a855f7",
          colorBgLayout: "transparent",
          colorBgContainer: "rgba(24, 20, 37, 0.72)",
          colorBgElevated: "#1b1630",
          colorBorder: "rgba(168, 85, 247, 0.28)",
          colorBorderSecondary: "rgba(168, 85, 247, 0.16)",
          borderRadius: 10,
          colorText: "#e5e5f0",
          colorTextSecondary: "#a9a6bd",
          fontFamily:
            '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif',
        },
        components: {
          Layout: {
            siderBg: "rgba(15, 12, 24, 0.88)",
            bodyBg: "transparent",
          },
          Table: {
            headerBg: "rgba(30, 25, 48, 0.9)",
            rowHoverBg: "rgba(168, 85, 247, 0.08)",
          },
          Modal: {
            contentBg: "#1b1630",
            headerBg: "#1b1630",
          },
        },
      }}
    >
      <BrowserRouter
        future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
      >
        <App />
      </BrowserRouter>
    </ConfigProvider>
  </React.StrictMode>
);
