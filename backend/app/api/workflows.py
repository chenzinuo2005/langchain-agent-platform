import json
import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlmodel import Session, select

from ..core.workflows import load_workflow_supervisor, persist_workflow_trace
from ..core.agents.factory import plan_display
from ..core.exc import exc_message
from ..core.usage import build_usage_handler
from ..db import get_session
from ..models import Agent, Workflow
from ..schemas import ChatRequest, WorkflowCreate, WorkflowOut, WorkflowUpdate

router = APIRouter(prefix="/api/workflows", tags=["workflows"])
logger = logging.getLogger(__name__)


def _to_out(row: Workflow) -> WorkflowOut:
    return WorkflowOut(
        id=row.id,
        name=row.name,
        description=row.description,
        orchestrator_agent_id=row.orchestrator_agent_id,
        child_agent_ids=json.loads(row.child_agent_ids or "[]"),
        max_iterations=row.max_iterations,
        max_sub_agent_calls=row.max_sub_agent_calls,
    )


def _check_agents(session: Session, orchestrator_id: int, child_ids: list[int]) -> None:
    if not session.get(Agent, orchestrator_id):
        raise HTTPException(status_code=400, detail="编排 Agent 不存在")
    if orchestrator_id in child_ids:
        raise HTTPException(status_code=400, detail="编排 Agent 不能同时作为子 Agent")
    missing = [aid for aid in child_ids if not session.get(Agent, aid)]
    if missing:
        raise HTTPException(status_code=400, detail=f"子 Agent 不存在: {missing}")


@router.get("")
def list_workflows(session: Session = Depends(get_session)):
    return [_to_out(w) for w in session.exec(select(Workflow)).all()]


@router.post("")
def create_workflow(body: WorkflowCreate, session: Session = Depends(get_session)):
    _check_agents(session, body.orchestrator_agent_id, body.child_agent_ids)
    data = body.model_dump()
    data["child_agent_ids"] = json.dumps(data["child_agent_ids"])
    wf = Workflow(**data)
    session.add(wf)
    session.commit()
    session.refresh(wf)
    return _to_out(wf)


@router.get("/{workflow_id}")
def get_workflow(workflow_id: int, session: Session = Depends(get_session)):
    row = session.get(Workflow, workflow_id)
    if not row:
        raise HTTPException(status_code=404, detail="workflow not found")
    return _to_out(row)


@router.patch("/{workflow_id}")
def update_workflow(workflow_id: int, body: WorkflowUpdate, session: Session = Depends(get_session)):
    row = session.get(Workflow, workflow_id)
    if not row:
        raise HTTPException(status_code=404, detail="workflow not found")
    data = body.model_dump(exclude_unset=True)
    if "child_agent_ids" in data:
        _check_agents(
            session,
            data.get("orchestrator_agent_id", row.orchestrator_agent_id),
            data["child_agent_ids"],
        )
        data["child_agent_ids"] = json.dumps(data["child_agent_ids"])
    elif "orchestrator_agent_id" in data:
        _check_agents(
            session,
            data["orchestrator_agent_id"],
            json.loads(row.child_agent_ids or "[]"),
        )
    for field, value in data.items():
        setattr(row, field, value)
    session.add(row)
    session.commit()
    session.refresh(row)
    return _to_out(row)


@router.delete("/{workflow_id}")
def delete_workflow(workflow_id: int, session: Session = Depends(get_session)):
    row = session.get(Workflow, workflow_id)
    if not row:
        raise HTTPException(status_code=404, detail="workflow not found")
    session.delete(row)
    session.commit()
    return {"ok": True}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/{workflow_id}/run")
async def run_workflow(workflow_id: int, body: ChatRequest, session: Session = Depends(get_session)):
    wf = session.get(Workflow, workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="workflow not found")
    orch = session.get(Agent, wf.orchestrator_agent_id)
    if not orch:
        raise HTTPException(status_code=400, detail="编排 Agent 不存在或已被删除")
    is_plan_execute = orch.reasoning_mode == "plan_execute"
    msgs = [(m.role, m.content) for m in body.history if m.role in ("user", "assistant")]
    msgs.append(("user", body.message))
    if is_plan_execute:
        # plan_execute 图输入为 input 键；历史拼成上下文（与 chat 端一致）
        ctx = "\n".join(
            f"{'用户' if role == 'user' else '助手'}: {content}" for role, content in msgs[:-1]
        )
        question = f"{ctx}\n\n当前问题: {msgs[-1][1]}" if ctx else msgs[-1][1]
        graph_input: dict = {"input": question}
    else:
        graph_input = {"messages": msgs}

    async def event_generator():
        # P0-2 埋点：usage handler 随 astream config 传播，流结束（done/error）后写 Trace + LLMCallLog
        handler = build_usage_handler()
        start = time.monotonic()
        status = "failed"
        error = ""
        try:
            async with load_workflow_supervisor(wf, session) as supervisor:
                async for _ns, mode_name, value in supervisor.astream(
                    graph_input,
                    {"recursion_limit": wf.max_iterations * 3 + 10, "callbacks": [handler]},
                    stream_mode=["messages", "updates"],
                    subgraphs=True,
                ):
                    # ns 非空 = 子 Agent 内部嵌套图事件（工具内图），不转发，避免
                    # 子 Agent 内部工具调用/原始输出混入编排器的事件流
                    if _ns:
                        continue
                    if mode_name == "messages":
                        # plan_execute 编排器的思维过程由 plan/step/answer 事件汇报，
                        # 避免把执行器原始输出直接拼进回复
                        if is_plan_execute:
                            continue
                        chunk, _metadata = value
                        if getattr(chunk, "type", "") == "tool":
                            continue
                        reasoning = getattr(chunk, "reasoning_content", None) or (
                            getattr(chunk, "additional_kwargs", {}) or {}
                        ).get("reasoning_content")
                        if reasoning:
                            yield _sse("reasoning", {"content": reasoning})
                        if getattr(chunk, "content", None):
                            yield _sse("token", {"content": chunk.content})
                    elif mode_name == "updates":
                        for node, update in value.items():
                            if not update:
                                continue
                            if is_plan_execute:
                                if "plan" in update and update["plan"]:
                                    yield _sse(
                                        "plan",
                                        {"steps": plan_display(update["plan"])},
                                    )
                                if "past_steps" in update and update["past_steps"]:
                                    for task, result in update["past_steps"]:
                                        yield _sse(
                                            "step",
                                            {"task": task, "result": str(result)[:500]},
                                        )
                                if "response" in update:
                                    yield _sse("answer", {"content": str(update["response"])})
                                    continue
                            for msg in update.get("messages", []):
                                if getattr(msg, "tool_calls", None):
                                    for tc in msg.tool_calls:
                                        is_sub = str(tc["name"]).startswith("agent_")
                                        yield _sse(
                                            "tool_call",
                                            {
                                                "name": tc["name"],
                                                "args": tc.get("args", {}),
                                                "kind": "sub_agent" if is_sub else "tool",
                                            },
                                        )
                                elif getattr(msg, "type", "") == "tool":
                                    name = msg.name
                                    yield _sse(
                                        "tool_result",
                                        {"name": name, "output": msg.content},
                                    )
                                    if isinstance(name, str) and name.startswith("kb_search_"):
                                        try:
                                            payload = json.loads(msg.content)
                                            if isinstance(payload, dict) and "hits" in payload:
                                                top = [
                                                    {
                                                        "document_name": h.get("document_name"),
                                                        "chunk_index": h.get("chunk_index"),
                                                        "score": h.get("score"),
                                                        "snippet": (h.get("content") or "")[:120],
                                                    }
                                                    for h in payload["hits"][:3]
                                                ]
                                                yield _sse(
                                                    "kb_retrieval",
                                                    {
                                                        "dataset_id": payload.get("dataset_id"),
                                                        "dataset_name": payload.get("dataset_name"),
                                                        "query": payload.get("query"),
                                                        "hits": len(payload["hits"]),
                                                        "top_hits": top,
                                                    },
                                                )
                                        except Exception:
                                            pass   # 解析失败降级为普通 tool_result，不抛错
            status = "success"
            yield _sse("done", {})
        except Exception as exc:
            error = exc_message(exc)
            yield _sse("error", {"message": error})
        finally:
            # 写库失败仅 warning，绝不影响 SSE 主流程
            try:
                persist_workflow_trace(
                    session, wf, orch, handler, status, error,
                    int((time.monotonic() - start) * 1000),
                )
            except Exception:
                logger.warning("workflow 链路数据落库失败", exc_info=True)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
