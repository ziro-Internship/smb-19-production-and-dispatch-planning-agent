"""HTTP API for your agent (Day 12). Run: uvicorn app.api:app --reload"""
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.graph import build_graph, build_template_graph

load_dotenv()
app = FastAPI(title="Agent API")
# Preserve the original offline template API/tests when no model is configured;
# a configured deployment uses the Day 9 SMB-19 workflow.
graph = build_graph() if os.getenv("LLM_MODEL", "").strip() else build_template_graph()


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class ApproveIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approve: bool


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _has_pending_interrupt(active_graph, config: dict) -> bool:
    try:
        snapshot = active_graph.get_state(config)
    except Exception:
        return False
    if getattr(snapshot, "interrupts", None):
        return True
    for task in getattr(snapshot, "tasks", ()) or ():
        if getattr(task, "interrupts", None):
            return True
    return False


def _extract_reply(out: dict) -> str:
    interrupts = out.get("__interrupt__")
    if interrupts:
        value = getattr(interrupts[0], "value", None)
        if isinstance(value, dict) and isinstance(value.get("message"), str):
            return value["message"]
        return "Plant manager approval is required before proceeding."
    final = out.get("final_response")
    if isinstance(final, dict) and isinstance(final.get("message"), str):
        return final["message"]
    messages = out.get("messages") or []
    if messages:
        return str(messages[-1].content)
    return "The request could not be completed safely."


def _pending_action(out: dict) -> dict | None:
    pending = out.get("pending_action")
    if pending:
        return pending
    if out.get("__interrupt__"):
        return {
            "name": "plant_manager_approval",
            "type": "plant_manager_approval",
            "intent": out.get("intent"),
            "approval_reason": out.get("approval_reason"),
            "requires_human_approval": True,
        }
    return None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat")
def chat(body: ChatIn):
    out = graph.invoke(
        {"messages": [HumanMessage(content=body.message)]},
        _thread_config(body.thread_id),
    )
    return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}


@app.post("/approve")
def approve(body: ApproveIn):
    config = _thread_config(body.thread_id)
    if _has_pending_interrupt(graph, config):
        decision = {
            "decision": "approved" if body.approve else "rejected",
            "approver_id": "api-plant-manager",
            "approver_role": "plant_manager",
        }
        out = graph.invoke(Command(resume=decision), config)
        return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}

    if not body.approve:
        graph.update_state(config, {"pending_action": None})
        return {"reply": "Okay, I won't do that.", "pending_action": None}
    # Legacy template graph: run the waiting demo tool call, then let the agent answer.
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}
