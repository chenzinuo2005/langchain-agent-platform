import { afterEach, describe, expect, it, vi } from "vitest";
import { api, apiUpload } from "../api";

function jsonResp(body: unknown, ok = true, statusText = "OK") {
  return {
    ok,
    statusText,
    json: async () => body,
  };
}

describe("api", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("2xx 时返回解析后的 JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResp({ data: 1 }));
    vi.stubGlobal("fetch", fetchMock);
    const res = await api<{ data: number }>("/api/x");
    expect(res).toEqual({ data: 1 });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/x",
      expect.objectContaining({ headers: { "Content-Type": "application/json" } })
    );
  });

  it("非 2xx 且 detail 为字符串时抛 Error(detail)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResp({ detail: "数据库连接失败" }, false, "Internal Server Error"))
    );
    await expect(api("/api/x")).rejects.toThrow("数据库连接失败");
  });

  it("非 2xx 且错误体非 JSON 时用 statusText 兜底", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        statusText: "Bad Gateway",
        json: () => Promise.reject(new SyntaxError("invalid json")),
      })
    );
    await expect(api("/api/x")).rejects.toThrow("Bad Gateway");
  });

  it("apiUpload 使用 FormData 且不带 Content-Type header", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResp({ id: 1 }));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["hello"], "a.txt", { type: "text/plain" });
    const res = await apiUpload<{ id: number }>("/api/upload", file, file.name);
    expect(res).toEqual({ id: 1 });
    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(path).toBe("/api/upload");
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.headers).toBeUndefined();
  });
});
