"""HTTP API for the SMB-19 agent. Run: uvicorn app.api:app --reload

Day 12 Web Chat: GET / (and GET /chat) serves a lightweight local chat page
from app/static/ that calls the existing POST /chat and POST /approve routes.
No separate agent execution path or frontend framework is introduced.

Day 11 approval safety: thread ids are validated, pending simulated
messaging/payment operations are approved or rejected through the Day 9-11
graph interrupt/resume checkpoint, and approving a thread with no pending
approval never writes to or executes the SMB-19 workflow. The original offline
template graph behavior is preserved when no model is configured.

Day 13 API hardening: template approvals require a real pending action,
pending approvals are never silently replaced by a new chat message, pending
operation ids must match before an interrupt is resumed, and unexpected workflow
failures return sanitized JSON errors instead of opaque 500 responses.
"""
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from app import tracing
from app.graph import WORKFLOW_NAME, build_graph, build_template_graph
from app.memory import sanitize_session_id
from app.tools import NEEDS_APPROVAL

logger = logging.getLogger(__name__)

NO_PENDING_APPROVAL_REPLY = (
    "No pending approval exists for this thread. No operation was executed."
)
PENDING_APPROVAL_CONFLICT_DETAIL = (
    "A human approval decision is pending for this thread. Approve or reject it "
    "before sending another message."
)
TEMPLATE_WORKFLOW_NAME = "smb19_template_graph"
OPERATION_ID_REQUIRED_DETAIL = (
    "A pending simulated operation requires the matching operation_id. "
    "No operation was executed; the pending approval is unchanged."
)
OPERATION_ID_MISMATCH_DETAIL = (
    "The supplied operation_id does not match the pending operation. "
    "No operation was executed; the pending approval is unchanged."
)
WORKFLOW_INSPECTION_ERROR_DETAIL = (
    "The workflow could not be inspected safely. No operation was executed."
)
REQUEST_FAILED_DETAIL = "The request could not be completed safely. Please try again."
PENDING_APPROVAL_REPLY = (
    "Approval is required before the requested action can run. "
    "Review the pending request below."
)

_SMB19_REQUIRED_NODES = frozenset(
    {
        "input_validation",
        "request_processing",
        "agent_execution",
        "tool_result_processing",
        "human_approval",
        "error_handling",
        "final_response",
    }
)
_TEMPLATE_REQUIRED_NODES = frozenset({"agent", "approval", "tools"})


class _GraphInspectionError(RuntimeError):
    """Raised when workflow type or state cannot be inspected safely."""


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
    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1, max_length=100)
    approve: StrictBool
    operation_id: str | None = Field(default=None, max_length=100)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validated_thread_id(value)

    @field_validator("operation_id")
    @classmethod
    def _validate_operation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        resolved = value.strip()
        if not resolved:
            raise ValueError("operation_id must be a non-empty string when provided.")
        return resolved


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _graph_kind(active_graph) -> str:
    """Return the explicitly recognized workflow kind, failing closed otherwise."""
    try:
        node_names = {str(name) for name in active_graph.get_graph().nodes.keys()}
    except Exception as exc:
        raise _GraphInspectionError("workflow graph unavailable") from exc
    if _SMB19_REQUIRED_NODES.issubset(node_names):
        return "smb19"
    if _TEMPLATE_REQUIRED_NODES.issubset(node_names):
        return "template"
    raise _GraphInspectionError("unrecognized workflow graph")


def _get_snapshot(active_graph, config: dict) -> Any:
    try:
        return active_graph.get_state(config)
    except Exception as exc:
        raise _GraphInspectionError("workflow state unavailable") from exc


def _snapshot_values(snapshot: Any) -> Mapping[str, Any]:
    values = getattr(snapshot, "values", None)
    return values if isinstance(values, Mapping) else {}


def _first_interrupt(snapshot: Any) -> Any | None:
    direct = getattr(snapshot, "interrupts", None) or ()
    for item in direct:
        return item
    tasks = getattr(snapshot, "tasks", None) or ()
    for task in tasks:
        pending = getattr(task, "interrupts", None) or ()
        for item in pending:
            return item
    return None


def _pending_action_from_interrupt(value: Any, fallback: Any = None) -> dict[str, Any]:
    payload = value if isinstance(value, Mapping) else {}
    fallback_values = fallback if isinstance(fallback, Mapping) else {}
    action: dict[str, Any] = {
        "name": "plant_manager_approval",
        "type": (
            payload["type"]
            if isinstance(payload.get("type"), str) and payload["type"].strip()
            else "plant_manager_approval"
        ),
        "intent": payload.get("intent") or fallback_values.get("intent"),
        "approval_reason": payload.get("reason")
        or fallback_values.get("approval_reason"),
        "requires_human_approval": True,
    }
    if isinstance(payload.get("operation_id"), str) and payload["operation_id"]:
        action["operation_id"] = payload["operation_id"]
    if isinstance(payload.get("operation"), Mapping):
        action["operation"] = dict(payload["operation"])
    if "release_tools_available" in payload:
        action["release_tools_available"] = (
            payload.get("release_tools_available") is True
        )
    return action


def _pending_action(out: Any) -> dict | None:
    if not isinstance(out, Mapping):
        return None
    pending = out.get("pending_action")
    if pending:
        return pending
    interrupts = out.get("__interrupt__")
    if interrupts:
        value = getattr(interrupts[0], "value", None)
        return _pending_action_from_interrupt(value, out)
    return None


def _template_pending_action(snapshot: Any) -> Any | None:
    values = _snapshot_values(snapshot)
    if "pending_action" not in values:
        return None
    pending = values.get("pending_action")
    if pending is None:
        return None
    if not isinstance(pending, Mapping) or pending.get("name") not in NEEDS_APPROVAL:
        raise _GraphInspectionError("malformed template pending action")
    return pending


def _smb19_pending_action(snapshot: Any) -> dict[str, Any] | None:
    interrupt = _first_interrupt(snapshot)
    if interrupt is None:
        return None
    return _pending_action_from_interrupt(
        getattr(interrupt, "value", None), _snapshot_values(snapshot)
    )


def _thread_pending_action(kind: str, snapshot: Any) -> Any | None:
    if kind == "smb19":
        return _smb19_pending_action(snapshot)
    return _template_pending_action(snapshot)


def _pending_operation_id(
    pending_action: Mapping[str, Any] | None, values: Mapping[str, Any]
) -> str | None:
    if isinstance(pending_action, Mapping):
        operation_id = pending_action.get("operation_id")
        if isinstance(operation_id, str) and operation_id.strip():
            return operation_id
    pending_operation = values.get("pending_operation")
    if isinstance(pending_operation, Mapping):
        operation_id = pending_operation.get("operation_id")
        if isinstance(operation_id, str) and operation_id.strip():
            return operation_id
    return None


def _service_unavailable(label: str, exc: Exception, detail: str) -> HTTPException:
    logger.error("%s failed safely with %s", label, type(exc).__name__)
    return HTTPException(status_code=503, detail=detail)


def _no_pending_response() -> dict[str, Any]:
    return {"reply": NO_PENDING_APPROVAL_REPLY, "pending_action": None}


def _extract_reply(out: Any) -> str:
    if not isinstance(out, Mapping):
        return "The request could not be completed safely."
    interrupts = out.get("__interrupt__")
    if interrupts:
        value = getattr(interrupts[0], "value", None)
        if isinstance(value, Mapping):
            message = value.get("message")
            if isinstance(message, str) and message.strip():
                return message
        return "Plant manager approval is required before proceeding."
    final = out.get("final_response")
    if isinstance(final, Mapping):
        message = final.get("message")
        if isinstance(message, str) and message.strip():
            return message
    messages = out.get("messages")
    if isinstance(messages, (list, tuple)) and messages:
        last = messages[-1]
        if not isinstance(last, HumanMessage):
            content = getattr(last, "content", None)
            if isinstance(content, str) and content.strip():
                return content
            if content is not None and not isinstance(content, str):
                text = str(content)
                if text.strip():
                    return text
    if _pending_action(out) is not None:
        return PENDING_APPROVAL_REPLY
    return "The request could not be completed safely."


@app.get("/", include_in_schema=False)
@app.get("/chat", include_in_schema=False)
def web_chat():
    """Serve the Day 12 Web Chat page (uses the existing /chat and /approve API)."""
    return FileResponse(WEB_CHAT_INDEX, media_type="text/html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/threads/{thread_id}/state")
def thread_state(thread_id: str):
    """Return a safe, read-only summary of a thread's last reply and pending approval."""
    try:
        resolved_thread_id = _validated_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    config = _thread_config(resolved_thread_id)
    try:
        kind = _graph_kind(graph)
        snapshot = _get_snapshot(graph, config)
        values = _snapshot_values(snapshot)
        pending = _thread_pending_action(kind, snapshot)
        interrupt = _first_interrupt(snapshot) if kind == "smb19" else None
    except Exception as exc:
        raise _service_unavailable(
            "thread state inspection", exc, WORKFLOW_INSPECTION_ERROR_DETAIL
        ) from None

    reply_source: Any = values
    if interrupt is not None:
        reply_source = dict(values)
        reply_source["__interrupt__"] = (interrupt,)
    reply = _extract_reply(reply_source) if (values or pending is not None) else ""
    if kind == "smb19":
        approval_status = values.get("approval_status")
        execution_status = values.get("execution_status")
    else:
        approval_status = "pending" if pending is not None else None
        execution_status = None
    return {
        "thread_id": resolved_thread_id,
        "reply": reply,
        "pending_action": pending,
        "approval_status": approval_status if isinstance(approval_status, str) else None,
        "execution_status": execution_status if isinstance(execution_status, str) else None,
    }


@app.post("/chat")
def chat(body: ChatIn):
    config = _thread_config(body.thread_id)
    try:
        kind = _graph_kind(graph)
        snapshot = _get_snapshot(graph, config)
        pending = _thread_pending_action(kind, snapshot)
    except Exception as exc:
        raise _service_unavailable(
            "chat inspection", exc, WORKFLOW_INSPECTION_ERROR_DETAIL
        ) from None
    if pending is not None:
        raise HTTPException(status_code=409, detail=PENDING_APPROVAL_CONFLICT_DETAIL)

    workflow_name = WORKFLOW_NAME if kind == "smb19" else TEMPLATE_WORKFLOW_NAME
    with tracing.trace_workflow(
        "chat",
        thread_id=body.thread_id,
        workflow_name=workflow_name,
        metadata={"entrypoint": "api.chat"},
    ) as trace:
        try:
            out = graph.invoke(
                {"messages": [HumanMessage(content=body.message)]},
                config,
            )
        except Exception as exc:
            trace.update(
                execution_status="error",
                error_code="workflow_invoke_failed",
            )
            raise _service_unavailable("chat", exc, REQUEST_FAILED_DETAIL) from None
        trace.update(**tracing.summarize_workflow_result(out))
    return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}


@app.post("/approve")
def approve(body: ApproveIn):
    config = _thread_config(body.thread_id)
    try:
        kind = _graph_kind(graph)
        snapshot = _get_snapshot(graph, config)
        values = _snapshot_values(snapshot)
        pending = _thread_pending_action(kind, snapshot)
        pending_operation_id = (
            _pending_operation_id(pending, values) if kind == "smb19" else None
        )
    except Exception as exc:
        raise _service_unavailable(
            "approval inspection", exc, WORKFLOW_INSPECTION_ERROR_DETAIL
        ) from None

    if kind == "template":
        if pending is None:
            return _no_pending_response()
        try:
            if not body.approve:
                graph.update_state(
                    config, {"pending_action": None, "approved": False}
                )
                return {"reply": "Okay, I won't do that.", "pending_action": None}
            # Legacy template graph: run the waiting demo tool call, then let the
            # agent answer. This path is reached only with a real pending_action.
            with tracing.trace_workflow(
                "approve",
                thread_id=body.thread_id,
                workflow_name=TEMPLATE_WORKFLOW_NAME,
                metadata={"entrypoint": "api.approve", "decision": "approved"},
            ) as trace:
                try:
                    graph.update_state(config, {"approved": True}, as_node="agent")
                    out = graph.invoke(None, config)
                except Exception:
                    trace.update(
                        execution_status="error",
                        error_code="template_approval_failed",
                    )
                    raise
                trace.update(**tracing.summarize_workflow_result(out))
        except Exception as exc:
            raise _service_unavailable(
                "template approval", exc, REQUEST_FAILED_DETAIL
            ) from None
        return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}

    if pending is None:
        return _no_pending_response()

    if pending_operation_id is not None:
        if body.operation_id is None:
            raise HTTPException(status_code=409, detail=OPERATION_ID_REQUIRED_DETAIL)
        if body.operation_id != pending_operation_id:
            raise HTTPException(status_code=409, detail=OPERATION_ID_MISMATCH_DETAIL)

    decision: dict[str, Any] = {
        "decision": "approved" if body.approve else "rejected",
        "approver_id": "api-plant-manager",
        "approver_role": "plant_manager",
    }
    if body.operation_id is not None:
        decision["operation_id"] = body.operation_id
    with tracing.trace_workflow(
        "approve",
        thread_id=body.thread_id,
        workflow_name=WORKFLOW_NAME,
        metadata={
            "entrypoint": "api.approve",
            "decision": decision["decision"],
        },
    ) as trace:
        try:
            out = graph.invoke(Command(resume=decision), config)
        except Exception as exc:
            trace.update(
                execution_status="error",
                error_code="approval_resume_failed",
            )
            raise _service_unavailable(
                "approval resume", exc, REQUEST_FAILED_DETAIL
            ) from None
        trace.update(**tracing.summarize_workflow_result(out))
    return {"reply": _extract_reply(out), "pending_action": _pending_action(out)}
