"""HTTP API for the SMB-19 agent. Run: uvicorn app.api:app --reload

Day 12 Web Chat: GET / (and GET /chat) serves a lightweight local chat page
from app/static/ that calls the existing POST /chat and POST /approve routes.
No separate agent execution path or frontend framework is introduced.

Day 11 approval safety: thread ids are validated, pending simulated
messaging/payment operations are approved or rejected through the Day 9-11
graph interrupt/resume checkpoint, and approving a thread with no pending
approval never writes to or executes the SMB-19 workflow. The original offline
template graph behavior is preserved when no model is configured.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from app.graph import build_graph, build_template_graph
from app.memory import sanitize_session_id

load_dotenv()
STATIC_DIR = Path(__file__).resolve().parent / "static"
WEB_CHAT_INDEX = STATIC_DIR / "index.html"
app = FastAPI(title="Agent API")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# Preserve the original offline template API/tests when no model is configured;
# a configured deployment uses the Day 9 SMB-19 workflow.
graph = build_graph() if os.getenv("LLM_MODEL", "").strip() else build_template_graph()


def _validated_thread_id(value: str) -> str:
    resolved = sanitize_session_id(value)
    if resolved is None:
        raise ValueError(
            "thread_id must be a non-empty string without control characters "
            "that is not longer than the supported session id limit."
        )
    return resolved


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validated_thread_id(value)


class ApproveIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approve: bool
    operation_id: str | None = Field(default=None, max_length=100)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validated_thread_id(value)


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


def _is_smb19_graph(active_graph, config: dict) -> bool:
    """Detect the Day 9-11 SMB-19 workflow rather than the legacy template graph."""
    try:
        snapshot = active_graph.get_state(config)
    except Exception:
        snapshot = None
    values = getattr(snapshot, "values", None) if snapshot is not None else None
    if isinstance(values, dict) and (
        "final_response" in values or "approval_status" in values
    ):
        return True
    try:
        nodes = set(active_graph.get_graph().nodes.keys())
    except Exception:
        return False
    return {"input_validation", "request_processing", "human_approval"}.issubset(nodes)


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
    interrupts = out.get("__interrupt__")
    if interrupts:
        value = getattr(interrupts[0], "value", None)
        value = value if isinstance(value, dict) else {}
        action = {
            "name": "plant_manager_approval",
            "type": (
                value["type"]
                if isinstance(value.get("type"), str) and value["type"].strip()
                else "plant_manager_approval"
            ),
            "intent": value.get("intent") or out.get("intent"),
            "approval_reason": value.get("reason") or out.get("approval_reason"),
            "requires_human_approval": True,
        }
        if isinstance(value.get("operation_id"), str) and value["operation_id"]:
            action["operation_id"] = value["operation_id"]
        if isinstance(value.get("operation"), dict):
            action["operation"] = dict(value["operation"])
        if "release_tools_available" in value:
            action["release_tools_available"] = bool(
                value.get("release_tools_available")
            )
        return action
    return None


@app.get("/", include_in_schema=False)
@app.get("/chat", include_in_schema=False)
def web_chat():
    """Serve the Day 12 Web Chat page (uses the existing /chat and /approve API)."""
    return FileResponse(WEB_CHAT_INDEX, media_type="text/html")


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
        if body.operation_id is not None:
            decision["operation_id"] = body.operation_id
        out = graph.invoke(Command(resume=decision), config)
        return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}

    if _is_smb19_graph(graph, config):
        return {
            "reply": "No pending approval exists for this thread. No operation was executed.",
            "pending_action": None,
        }

    if not body.approve:
        graph.update_state(config, {"pending_action": None})
        return {"reply": "Okay, I won't do that.", "pending_action": None}
    # Legacy template graph: run the waiting demo tool call, then let the agent answer.
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}
