import { describe, expect, it } from "vitest";
import { parseEvalCsv } from "../pages/Agents";

describe("parseEvalCsv 引号处理", () => {
  it("引号包裹字段内的逗号不参与切分", () => {
    expect(parseEvalCsv('"问题,含逗号",参考回答')).toEqual([
      { question: "问题,含逗号", reference: "参考回答" },
    ]);
  });

  it("question 与 reference 同时带引号", () => {
    expect(parseEvalCsv('"问题,一","参考,一"')).toEqual([
      { question: "问题,一", reference: "参考,一" },
    ]);
  });

  it("reference 含逗号时保留完整内容", () => {
    expect(parseEvalCsv("q,第一句,第二句")).toEqual([
      { question: "q", reference: "第一句,第二句" },
    ]);
  });

  it("双引号转义为字面引号", () => {
    expect(parseEvalCsv('"他说""你好""",参考')).toEqual([
      { question: '他说"你好"', reference: "参考" },
    ]);
  });

  it("引用字段为空的引号被视为空内容", () => {
    expect(parseEvalCsv('"天气如何",""')).toEqual([{ question: "天气如何" }]);
  });
});
