import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { message } from "antd";
import { api } from "../api";
import Datasets from "../pages/Datasets";
import type { DatasetItem } from "../types";

const { mockNavigate, mockParams } = vi.hoisted(() => ({
  mockNavigate: vi.fn(),
  mockParams: {} as Record<string, string>,
}));

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate,
  useParams: () => mockParams,
}));

vi.mock("../api", () => ({
  api: vi.fn(),
  apiUpload: vi.fn(),
}));

vi.mock("antd", async (importOriginal) => {
  const actual = await importOriginal<typeof import("antd")>();
  return {
    ...actual,
    message: {
      error: vi.fn(),
      success: vi.fn(),
      warning: vi.fn(),
    },
  };
});

function makeDataset(over: Partial<DatasetItem> = {}): DatasetItem {
  return {
    id: 1,
    name: "产品手册",
    description: "产品说明文档",
    indexing_technique: "high_quality",
    provider_id: 1,
    embedding_model: "bge-m3",
    embedding_dim: 768,
    index_config: {},
    retrieve_config: {},
    status: "ready",
    doc_count: 3,
    segment_count: 42,
    created_at: "2026-01-01T00:00:00",
    tools: [],
    ...over,
  };
}

function mockDatasetsApi(items: DatasetItem[]) {
  vi.mocked(api).mockImplementation(async (path: string) => {
    if (path === "/api/datasets") return items;
    return [];
  });
}

describe("Datasets 列表页", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    for (const k of Object.keys(mockParams)) delete mockParams[k];
    mockDatasetsApi([]);
  });

  it("渲染知识库卡片：名称、描述、状态徽标", async () => {
    mockDatasetsApi([
      makeDataset({ id: 1, name: "产品手册", description: "产品说明文档", status: "ready" }),
      makeDataset({ id: 2, name: "运营知识库", description: "运营分析数据", status: "indexing" }),
      makeDataset({ id: 3, name: "废弃库", description: "已停用", status: "failed" }),
    ]);
    render(<Datasets />);
    expect(await screen.findByText("产品手册")).toBeInTheDocument();
    expect(screen.getByText("运营知识库")).toBeInTheDocument();
    expect(screen.getByText("废弃库")).toBeInTheDocument();
    expect(screen.getByText("产品说明文档")).toBeInTheDocument();
    expect(screen.getByText("就绪")).toBeInTheDocument();
    expect(screen.getByText("索引中")).toBeInTheDocument();
    expect(screen.getByText("失败")).toBeInTheDocument();
  });

  it("存在新建知识库按钮", async () => {
    mockDatasetsApi([makeDataset()]);
    render(<Datasets />);
    expect(await screen.findByRole("button", { name: /新建知识库/ })).toBeInTheDocument();
  });

  it("空列表显示空态提示", async () => {
    render(<Datasets />);
    expect(
      await screen.findByText("还没有知识库，点击上方「新建知识库」开始")
    ).toBeInTheDocument();
  });

  it("加载失败时调用 message.error", async () => {
    vi.mocked(api).mockRejectedValue(new Error("接口挂了"));
    render(<Datasets />);
    await waitFor(() => {
      expect(vi.mocked(message.error)).toHaveBeenCalledWith("接口挂了");
    });
  });
});

describe("Datasets 详情页", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockParams.id = "1";
  });

  it("切片管理 tab 展示分页切片列表", async () => {
    vi.mocked(api).mockImplementation(async (path: string) => {
      if (path === "/api/datasets") return [makeDataset()];
      if (path === "/api/datasets/1/documents") return [];
      if (path.startsWith("/api/datasets/1/segments")) {
        return {
          total: 2,
          items: [
            { id: 11, dataset_id: 1, document_id: 2, document_name: "a.txt", chunk_index: 0, content: "第一个切片内容", tokens: 12, enabled: true },
            { id: 12, dataset_id: 1, document_id: 2, document_name: "a.txt", chunk_index: 1, content: "第二个切片内容", tokens: 8, enabled: false },
          ],
        };
      }
      return [];
    });
    render(<Datasets />);
    await userEvent.click(await screen.findByRole("tab", { name: "切片管理" }));
    expect(await screen.findByText("第一个切片内容")).toBeInTheDocument();
    expect(screen.getByText("第二个切片内容")).toBeInTheDocument();
    expect(screen.getAllByText("a.txt").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("共 2 条")).toBeInTheDocument();
  });

  it("打开切分预览请求正确的 document_id，不残留上一个文档", async () => {
    const docs = [
      { id: 21, dataset_id: 1, name: "a.txt", source_type: "upload", status: "ready", error: "", enabled: true, chunk_count: 1, size_bytes: 100, created_at: "2026-01-01T00:00:00" },
      { id: 22, dataset_id: 1, name: "b.txt", source_type: "upload", status: "ready", error: "", enabled: true, chunk_count: 1, size_bytes: 100, created_at: "2026-01-01T00:00:00" },
    ];
    vi.mocked(api).mockImplementation(async (path: string) => {
      if (path === "/api/datasets") return [makeDataset()];
      if (path === "/api/datasets/1/documents") return docs;
      if (path.startsWith("/api/datasets/1/documents/") && path.endsWith("/preview")) {
        return { chunks: [{ index: 0, content: "预览切片内容", tokens: 10 }], total: 1 };
      }
      return [];
    });
    render(<Datasets />);
    const buttons = await screen.findAllByRole("button", { name: "切分预览" });
    await userEvent.click(buttons[0]);
    await userEvent.click(buttons[1]);
    await waitFor(() => {
      expect(vi.mocked(api)).toHaveBeenCalledWith(
        "/api/datasets/1/documents/21/preview",
        expect.objectContaining({ method: "POST" })
      );
    });
    await waitFor(() => {
      expect(vi.mocked(api)).toHaveBeenCalledWith(
        "/api/datasets/1/documents/22/preview",
        expect.objectContaining({ method: "POST" })
      );
    });
    expect(await screen.findByText("预览切片内容")).toBeInTheDocument();
  });
});
