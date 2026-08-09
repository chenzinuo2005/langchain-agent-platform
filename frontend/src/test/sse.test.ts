import { describe, expect, it, vi } from "vitest";
import { parseSseFrames, readSseStream } from "../sse";

describe("parseSseFrames", () => {
  it("以 \\n\\n 分隔解析单帧", () => {
    const { frames, rest } = parseSseFrames('event: token\ndata: {"a":1}\n\n');
    expect(frames).toEqual([{ event: "token", data: '{"a":1}' }]);
    expect(rest).toBe("");
  });

  it("兼容 \\r\\n\\r\\n 分隔与 \\r\\n 行尾", () => {
    const { frames, rest } = parseSseFrames("event: token\r\ndata: {\"b\":2}\r\n\r\n");
    expect(frames).toEqual([{ event: "token", data: '{"b":2}' }]);
    expect(rest).toBe("");
  });

  it("多行 data 以 \\n 拼接", () => {
    const { frames } = parseSseFrames("event: token\ndata: line1\ndata: line2\n\n");
    expect(frames).toEqual([{ event: "token", data: "line1\nline2" }]);
  });

  it("data 值首部单个空白字符被去除", () => {
    const { frames } = parseSseFrames('event: token\ndata: {"a":1}\n\n');
    expect(frames[0].data).toBe('{"a":1}');
  });

  it("data 值首部多个空白时仅去除一个字符", () => {
    const { frames } = parseSseFrames('event: token\ndata:  {"a":1}\n\n');
    expect(frames[0].data).toBe(' {"a":1}');
  });

  it("不完整帧保留在 rest 中，不产出帧", () => {
    const input = 'event: token\ndata: {"a":1}';
    const { frames, rest } = parseSseFrames(input);
    expect(frames).toEqual([]);
    expect(rest).toBe(input);
  });

  it("无 event 块产出 event='' 帧", () => {
    const { frames } = parseSseFrames('data: {"a":1}\n\n');
    expect(frames).toEqual([{ event: "", data: '{"a":1}' }]);
  });

  it("无 data 的块被跳过", () => {
    const { frames } = parseSseFrames("event: ping\n\n");
    expect(frames).toEqual([]);
  });

  it("空白块被跳过", () => {
    const { frames } = parseSseFrames("   \n\n");
    expect(frames).toEqual([]);
  });

  it("连续多帧全部解析", () => {
    const input = 'event: token\ndata: {"a":1}\n\nevent: done\ndata: {}\n\n';
    const { frames, rest } = parseSseFrames(input);
    expect(frames).toEqual([
      { event: "token", data: '{"a":1}' },
      { event: "done", data: "{}" },
    ]);
    expect(rest).toBe("");
  });

  it("完整帧解析，残缺帧留 rest", () => {
    const input = 'event: token\ndata: {"a":1}\n\nevent: token\ndata: {"b"';
    const { frames, rest } = parseSseFrames(input);
    expect(frames).toEqual([{ event: "token", data: '{"a":1}' }]);
    expect(rest).toBe('event: token\ndata: {"b"');
  });
});

describe("readSseStream", () => {
  const enc = new TextEncoder();

  function streamResponse(chunks: string[], ok = true): Response {
    let i = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (i < chunks.length) controller.enqueue(enc.encode(chunks[i++]));
        else controller.close();
      },
    });
    return new Response(stream, {
      status: ok ? 200 : 500,
      statusText: ok ? "OK" : "Internal Server Error",
    });
  }

  it("逐帧回调且 data 已 JSON.parse，跨 chunk 残帧正确拼接", async () => {
    const onFrame = vi.fn();
    await readSseStream(
      streamResponse(['event: token\ndata: {"a"', ': 1}\n\nevent: token\ndata: {"b":2}\n\n']),
      onFrame
    );
    expect(onFrame).toHaveBeenCalledTimes(2);
    expect(onFrame.mock.calls[0]).toEqual(["token", { a: 1 }]);
    expect(onFrame.mock.calls[1]).toEqual(["token", { b: 2 }]);
  });

  it("HTTP 错误时抛出带 detail 的 Error", async () => {
    const resp = new Response(JSON.stringify({ detail: "索引服务不可用" }), {
      status: 500,
      statusText: "Internal Server Error",
    });
    await expect(readSseStream(resp, vi.fn())).rejects.toThrow("索引服务不可用");
  });

  it("HTTP 错误且错误体非 JSON 时用 statusText 兜底", async () => {
    const resp = new Response("oops", { status: 500, statusText: "Bad Gateway" });
    await expect(readSseStream(resp, vi.fn())).rejects.toThrow("Bad Gateway");
  });

  it("body 为空时抛错", async () => {
    const resp = new Response(null, { status: 200 });
    await expect(readSseStream(resp, vi.fn())).rejects.toThrow("响应无内容");
  });

  it("data 非法 JSON 时跳过该帧并继续流", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      const onFrame = vi.fn();
      await readSseStream(
        streamResponse(['event: token\ndata: not-json\n\nevent: token\ndata: {"b":2}\n\n']),
        onFrame
      );
      expect(onFrame).toHaveBeenCalledTimes(1);
      expect(onFrame.mock.calls[0]).toEqual(["token", { b: 2 }]);
      expect(warnSpy).toHaveBeenCalledTimes(1);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("abort signal 取消底层读取并结束", async () => {
    let cancelled = false;
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(enc.encode("event: token\ndata: "));
      },
      cancel() {
        cancelled = true;
      },
    });
    const controller = new AbortController();
    const onFrame = vi.fn();
    const promise = readSseStream(new Response(stream, { status: 200 }), onFrame, controller.signal);
    await new Promise((r) => setTimeout(r, 10));
    controller.abort();
    const settled = await Promise.race([
      promise.then(() => true, () => true),
      new Promise<boolean>((r) => setTimeout(() => r(false), 1000)),
    ]);
    expect(settled).toBe(true);
    expect(cancelled).toBe(true);
    expect(onFrame).not.toHaveBeenCalled();
  });
});
