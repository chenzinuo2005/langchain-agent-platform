import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import type { TestUserConfig } from "vitest/config";

declare module "vite" {
  interface UserConfig {
    test?: TestUserConfig;
  }
}

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    chunkSizeWarningLimit: 800,
    rollupOptions: {
      output: {
        manualChunks: {
          antd: ["antd"],
          icons: ["@ant-design/icons"],
          motion: ["gsap", "motion", "ogl"],
        },
      },
    },
  },
});
