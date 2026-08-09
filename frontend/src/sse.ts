export interface SseFrame {
  event: string;
  data: string;
}

/** 解析 SSE 帧：兼容 \n\n 与 \r\n\r\n 分隔、\r\n 行尾。返回 [帧列表, 剩余未完成缓冲]。 */
export function parseSseFrames(buffer: string): { frames: SseFrame[]; rest: string } {
  const frames: SseFrame[] = [];
  let rest = buffer;
  const sepRe = /\r?\n\r?\n/;
  while (true) {
    const m = rest.match(sepRe);
    if (!m) break;
    const sepIndex = m.index ?? 0;
    const block = rest.slice(0, sepIndex);
    rest = rest.slice(sepIndex + m[0].length);
    if (block.trim()) {
      let event = "";
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          event = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).replace(/^\s/, ""));
        }
      }
      if (dataLines.length) frames.push({ event, data: dataLines.join("\n") });
    }
  }
  return { frames, rest };
}

/** 读取流式响应，逐帧回调（data 已解析为 JSON）。signal 中止时取消底层读取。 */
export async function readSseStream(
  resp: Response,
  onFrame: (event: string, data: unknown) => void,
  signal?: AbortSignal
): Promise<void> {
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  if (!resp.body) throw new Error("响应无内容");

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  if (signal) {
    signal.addEventListener(
      "abort",
      () => {
        reader.cancel().catch(() => undefined);
      },
      { once: true }
    );
  }
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const { frames, rest } = parseSseFrames(buffer);
    buffer = rest;
    for (const { event, data } of frames) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(data);
      } catch (e) {
        console.warn("SSE 帧 JSON 解析失败，已跳过", data, e);
        continue;
      }
      onFrame(event, parsed);
    }
  }
}
