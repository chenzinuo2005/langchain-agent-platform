import asyncio
import json
import operator
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: Annotated[int, operator.add]


class PlanExecute(TypedDict):
    input: str
    plan: list["PlanStep"]
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    revisions: Annotated[int, operator.add]
    iterations: Annotated[int, operator.add]
    response: str


class PlanStep(BaseModel):
    task: str = Field(description="单个任务的具体描述，必须可独立执行")
    parallel: bool = Field(
        default=False,
        description="与上一步无依赖、可与其同时执行时设为 true；有依赖必须为 false",
    )


class Plan(BaseModel):
    steps: list[PlanStep] = Field(description="任务步骤列表，按执行顺序排列")


class Replan(BaseModel):
    action: Literal["continue", "revise", "response"]
    arg: str = Field(default="", description="action=response 时的最终答案")
    steps: list[str] = Field(default_factory=list, description="action=revise 时修订后的剩余计划，只含未完成步骤")


def plan_display(plan: list) -> list[str]:
    """把计划步骤格式化为展示文本；与前一步并行的步骤加 ∥ 前缀。"""
    out = []
    for i, s in enumerate(plan):
        mark = "∥ " if i > 0 and getattr(s, "parallel", False) else ""
        out.append(mark + s.task)
    return out


def _plan_batch(plan: list) -> list:
    """把连续标记 parallel 的步骤组成一批（∥ 表示与上一步同时执行），首步必在批内。"""
    batch = [plan[0]]
    for s in plan[1:]:
        if s.parallel:
            batch.append(s)
        else:
            break
    return batch


def _structured_chain(llm: BaseChatModel, schema: type[BaseModel], prompt: ChatPromptTemplate):
    """无 tool_choice 的结构化输出链，兼容不支持 tool_choice 的思考模式模型。

    解析顺序：工具调用参数 → 正文 JSON → 降级默认值（Plan=空计划走单轮回答，
    Replan=continue）。不强制 tool_choice，模型由提示词驱动调用工具。
    """
    bound = llm.bind_tools([schema])

    async def run(inputs: dict):
        resp = await bound.ainvoke(inputs)
        for tc in getattr(resp, "tool_calls", None) or []:
            try:
                args = tc.get("args")
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                return schema.model_validate(args)
            except Exception:
                continue
        content = getattr(resp, "content", None) or ""
        text = content if isinstance(content, str) else str(content)
        try:
            return schema.model_validate(json.loads(text))
        except Exception:
            pass
        if issubclass(schema, Plan):
            return Plan(steps=[])
        if issubclass(schema, Replan):
            return Replan(action="continue")
        raise ValueError(f"模型未返回可解析的 {schema.__name__} 结果: {text[:200]}")

    return prompt | RunnableLambda(run)


def build_agent(
    mode: str,
    llm: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    max_iterations: int = 10,
    max_steps: int = 6,
    max_revisions: int = 2,
    checkpointer=None,
):
    """checkpointer 传入时按会话持久化编译（P0-1）；不传保持原有无状态行为。"""
    if mode == "tool_calling":
        return _build_tool_calling(llm, tools, system_prompt, max_iterations, checkpointer)
    if mode == "react":
        return _build_react(llm, tools, system_prompt, checkpointer)
    if mode == "plan_execute":
        return _build_plan_execute(
            llm, tools, system_prompt, max_steps, max_revisions, max_iterations, checkpointer
        )
    raise ValueError(f"unknown reasoning mode: {mode}")


def agent_input(mode: str, question: str) -> dict:
    if mode == "plan_execute":
        return {"input": question}
    return {"messages": [("user", question)]}


def agent_answer(mode: str, result: dict) -> str:
    if mode == "plan_execute":
        return result.get("response", "")
    return result["messages"][-1].content


def agent_config(max_iterations: int) -> dict:
    return {"recursion_limit": max_iterations * 3 + 10}


def _build_tool_calling(llm, tools, system_prompt, max_iterations, checkpointer=None):
    tools_llm = llm.bind_tools(tools)

    async def agent_node(state: AgentState):
        current = tools_llm if (state.get("iterations", 0)) < max_iterations else llm
        result = await current.ainvoke([("system", system_prompt)] + list(state["messages"]))
        return {"messages": [result], "iterations": 1}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


def _build_react(llm, tools, system_prompt, checkpointer=None):
    return create_agent(llm, tools, system_prompt=system_prompt, checkpointer=checkpointer)


def _build_plan_execute(
    llm, tools, system_prompt, max_steps=6, max_revisions=2, max_iterations=10,
    checkpointer=None,
):
    executor = create_agent(llm, tools, system_prompt=system_prompt)

    planner_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是任务规划器。基于用户目标，制定一个简单的分步计划。"
                "必须调用工具返回结构化计划，不要用纯文本回答。"
                "严格要求：每一步都必须是用户目标中明确要求的任务，"
                "不要增加用户未要求的步骤，不要重复步骤，不要跳过步骤。"
                "并行规则：若某步与上一步无依赖、可同时执行，标记 parallel=true；"
                "有依赖必须标记 parallel=false，且不得为并行而打乱步骤顺序。"
                f"最多 {max_steps} 步。",
            ),
            ("user", "{input}"),
        ]
    )
    planner = _structured_chain(llm, Plan, planner_prompt)

    replanner_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是任务协调器。根据已执行步骤的结果决定下一步："
                "必须调用工具返回结构化决策，不要用纯文本回答。"
                "如果剩余计划可以继续执行，回复 action='continue'；"
                "如果剩余计划需要调整（某步失败/多余/顺序不对），回复 action='revise'，steps 给出修订后的剩余计划，只含未完成的步骤，不得包含已执行过的步骤；"
                "如果剩余计划已无需执行、可以直接回答用户，回复 action='response'，arg 为最终答案。"
                "只基于已执行步骤的结果回答，不要编造未执行的计算。",
            ),
            (
                "user",
                "目标: {input}\n"
                "剩余计划: {plan}\n"
                "已执行步骤:\n{past_steps}",
            ),
        ]
    )
    replanner = _structured_chain(llm, Replan, replanner_prompt)

    finalizer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是回答助手。基于已执行的步骤结果，回答用户的原始目标。"
                "引用实际执行结果，不要编造未执行的计算。",
            ),
            ("user", "目标: {input}\n已执行步骤:\n{past_steps}"),
        ]
    )
    finalizer = finalizer_prompt | llm

    async def plan_node(state: PlanExecute):
        plan = await planner.ainvoke({"input": state["input"]})
        return {"plan": plan.steps[:max_steps]}

    async def run_one(executor, context: str, task: str) -> str:
        result = await executor.ainvoke(
            {"messages": [("user", f"{context}\n\n请执行该步骤: {task}")]}
        )
        return result["messages"][-1].content

    async def execute_step(state: PlanExecute):
        if not state["plan"]:
            return {}
        batch = _plan_batch(state["plan"])
        remaining = state["plan"][len(batch):]
        ctx_lines = [
            f"{i + 1}. {t} → {r}" for i, (t, r) in enumerate(state["past_steps"])
        ]
        context = "目标: " + state["input"] + "\n已完成的步骤及结果:\n" + "\n".join(ctx_lines)
        if len(batch) == 1:
            results = [await run_one(executor, context, batch[0].task)]
        else:
            results = await asyncio.gather(
                *(run_one(executor, context, s.task) for s in batch)
            )
        return {
            "past_steps": list(zip([s.task for s in batch], results)),
            "plan": remaining,
            "iterations": len(batch),
        }

    async def replan_node(state: PlanExecute):
        exhausted = (
            (state.get("revisions", 0)) >= max_revisions
            or (state.get("iterations", 0)) >= max_iterations
        )
        if not state["plan"] or exhausted:
            if not state["past_steps"]:
                result = await executor.ainvoke({"messages": [("user", state["input"])]})
                return {"response": result["messages"][-1].content}
            if len(state["past_steps"]) == 1:
                return {"response": state["past_steps"][0][1]}
            answer = await finalizer.ainvoke(
                {"input": state["input"], "past_steps": state["past_steps"]}
            )
            return {"response": answer.content}
        output = await replanner.ainvoke(
            {
                "input": state["input"],
                "plan": "\n".join(plan_display(state["plan"])),
                "past_steps": state["past_steps"],
            }
        )
        if output.action == "response":
            return {"response": output.arg}
        if output.action == "revise":
            done = {t for t, _ in state["past_steps"]}
            steps = [PlanStep(task=s) for s in output.steps if s not in done]
            if not steps:
                answer = await finalizer.ainvoke(
                    {"input": state["input"], "past_steps": state["past_steps"]}
                )
                return {"response": answer.content}
            return {"plan": steps, "revisions": 1}
        return {}

    builder = StateGraph(PlanExecute)
    builder.add_node("planner", plan_node)
    builder.add_node("executor", execute_step)
    builder.add_node("replan", replan_node)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        lambda s: "replan" if not s["plan"] else "executor",
        {"executor": "executor", "replan": "replan"},
    )
    builder.add_edge("executor", "replan")
    builder.add_conditional_edges(
        "replan", lambda s: END if "response" in s else "executor"
    )
    return builder.compile(checkpointer=checkpointer)
