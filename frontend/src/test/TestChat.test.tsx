import { describe, expect, it } from "vitest";
import type { MutableRefObject } from "react";
import {
  buildKbLogText,
  cancelStream,
  isStaleStream,
  normalizeVarOptions,
  validateVariableValues,
} from "../pages/TestChat";
import type { AgentVariables, KbRetrievalEvent } from "../types";

function makeEvent(over: Partial<KbRetrievalEvent> = {}): KbRetrievalEvent {
  return {
    dataset_id: 1,
    dataset_name: "产品手册",
    query: "测试问题",
    hits: 1,
    top_hits: [{ document_name: "a.md", chunk_index: 0, score: 0.5, snippet: "" }],
    ...over,
  };
}

function makeVar(over: Partial<AgentVariables> = {}): AgentVariables {
  return {
    name: "city",
    label: "城市",
    type: "text",
    required: true,
    ...over,
  };
}

describe("buildKbLogText", () => {
  it("拼接库名、命中条数与总分", () => {
    expect(buildKbLogText(makeEvent({ hits: 3 }))).toBe(
      "知识库「产品手册」命中 3 条片段，总分 0.50"
    );
  });
});

describe("validateVariableValues", () => {
  const vars = [
    makeVar({ name: "city", label: "城市", required: true }),
    makeVar({ name: "budget", label: "预算", type: "number", required: false }),
    makeVar({ name: "tone", label: "语气", type: "select", required: true }),
  ];

  it("必填缺失时返回对应 label", () => {
    expect(validateVariableValues(vars, { city: "北京" })).toEqual(["语气"]);
  });

  it("空字符串视为未填写", () => {
    expect(validateVariableValues(vars, { city: "", tone: "正式" })).toEqual(["城市"]);
  });

  it("数字 0 视为已填写", () => {
    expect(validateVariableValues(vars, { city: "北京", budget: 0, tone: "正式" })).toEqual([]);
  });

  it("可选字段缺失不影响校验", () => {
    expect(validateVariableValues(vars, { city: "北京", tone: "正式" })).toEqual([]);
  });

  it("全部缺失时返回全部必填 label", () => {
    expect(validateVariableValues(vars, {})).toEqual(["城市", "语气"]);
  });
});

describe("normalizeVarOptions", () => {
  it("字符串选项归一化为 {label, value}", () => {
    expect(normalizeVarOptions(makeVar({ type: "select", options: ["正式", "随意"] }))).toEqual([
      { label: "正式", value: "正式" },
      { label: "随意", value: "随意" },
    ]);
  });

  it("对象选项原样透传", () => {
    expect(
      normalizeVarOptions(makeVar({ type: "select", options: [{ label: "A", value: 1 }] }))
    ).toEqual([{ label: "A", value: 1 }]);
  });

  it("无 options 时返回空数组", () => {
    expect(normalizeVarOptions(makeVar({ type: "select" }))).toEqual([]);
  });
});

describe("isStaleStream", () => {
  it("序号一致时视为当前流", () => {
    expect(isStaleStream(3, 3)).toBe(false);
  });

  it("序号不一致时视为过期流", () => {
    expect(isStaleStream(2, 3)).toBe(true);
    expect(isStaleStream(4, 3)).toBe(true);
  });
});

describe("cancelStream", () => {
  function makeAbortRef(controller: AbortController | null): MutableRefObject<AbortController | null> {
    return { current: controller };
  }

  it("中止当前流并递增序号", () => {
    const controller = new AbortController();
    const abortRef = makeAbortRef(controller);
    const streamSeqRef: MutableRefObject<number> = { current: 1 };
    cancelStream(abortRef, streamSeqRef);
    expect(controller.signal.aborted).toBe(true);
    expect(streamSeqRef.current).toBe(2);
  });

  it("无活动流时仅递增序号使旧流失效", () => {
    const abortRef = makeAbortRef(null);
    const streamSeqRef: MutableRefObject<number> = { current: 5 };
    cancelStream(abortRef, streamSeqRef);
    expect(streamSeqRef.current).toBe(6);
  });
});
