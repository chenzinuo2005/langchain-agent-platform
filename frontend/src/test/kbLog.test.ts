import { describe, expect, it } from "vitest";
import { buildKbLogText } from "../pages/TestChat";
import type { KbRetrievalEvent } from "../types";

function makeEvent(over: Partial<KbRetrievalEvent> = {}): KbRetrievalEvent {
  return {
    dataset_id: 1,
    dataset_name: "产品手册",
    query: "测试问题",
    hits: 2,
    top_hits: [
      { document_name: "doc.md", chunk_index: 3, score: 0.85, snippet: "..." },
      { document_name: "doc.md", chunk_index: 7, score: 0.62, snippet: "..." },
    ],
    ...over,
  };
}

describe("buildKbLogText", () => {
  it("拼接库名、命中条数与总分（保留两位小数）", () => {
    expect(buildKbLogText(makeEvent())).toBe("知识库「产品手册」命中 2 条片段，总分 1.47");
  });

  it("空 top_hits 时总分为 0.00", () => {
    expect(buildKbLogText(makeEvent({ hits: 0, top_hits: [] }))).toBe(
      "知识库「产品手册」命中 0 条片段，总分 0.00"
    );
  });

  it("单条命中时总分格式正确", () => {
    expect(
      buildKbLogText(
        makeEvent({
          hits: 1,
          top_hits: [{ document_name: "a.md", chunk_index: 0, score: 0.5, snippet: "" }],
        })
      )
    ).toBe("知识库「产品手册」命中 1 条片段，总分 0.50");
  });

  it("top_hits 字段为 null 时按 0 计分且不报错", () => {
    expect(
      buildKbLogText(
        makeEvent({
          hits: 2,
          top_hits: [
            { document_name: null, chunk_index: 0, score: null, snippet: null },
            { document_name: "b.md", chunk_index: 1, score: 0.25, snippet: null },
          ],
        })
      )
    ).toBe("知识库「产品手册」命中 2 条片段，总分 0.25");
  });
});
