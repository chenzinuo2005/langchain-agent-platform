import { describe, expect, it } from "vitest";
import { parseEvalCsv, resolveShareUrl } from "../pages/Agents";

describe("parseEvalCsv", () => {
  it("解析 question,reference 两列并自动跳过首行表头", () => {
    const rows = parseEvalCsv("question,reference\n今天天气如何？,参考：晴\n2+2 等于几？,4\n");
    expect(rows).toEqual([
      { question: "今天天气如何？", reference: "参考：晴" },
      { question: "2+2 等于几？", reference: "4" },
    ]);
  });

  it("空行被忽略、reference 留空时省略该字段", () => {
    const rows = parseEvalCsv("\n一个问题\n另一个问题,参考答案\n\n");
    expect(rows).toEqual([{ question: "一个问题" }, { question: "另一个问题", reference: "参考答案" }]);
  });

  it("仅保留 question 非空的行", () => {
    expect(parseEvalCsv("问题A\n,\n问题B,参考答案")).toEqual([
      { question: "问题A" },
      { question: "问题B", reference: "参考答案" },
    ]);
  });

  it("超过 100 行截断到 100 条", () => {
    const text = Array.from({ length: 150 }, (_, i) => `问题${i}`).join("\n");
    expect(parseEvalCsv(text)).toHaveLength(100);
  });

  it("英文表头（question/reference）同样被跳过", () => {
    const rows = parseEvalCsv("question,reference\nQ1,R1\nQ2");
    expect(rows).toEqual([{ question: "Q1", reference: "R1" }, { question: "Q2" }]);
  });
});

describe("resolveShareUrl", () => {
  it("相对路径拼接 origin", () => {
    expect(resolveShareUrl("/share/abc123")).toBe("http://localhost:3000/share/abc123");
  });

  it("绝对地址原样返回", () => {
    expect(resolveShareUrl("https://example.com/share/x")).toBe("https://example.com/share/x");
  });

  it("缺少前导斜杠时补全", () => {
    expect(resolveShareUrl("share/abc123")).toBe("http://localhost:3000/share/abc123");
  });
});
