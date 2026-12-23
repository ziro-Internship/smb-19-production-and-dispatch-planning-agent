"""Shared LangGraph state for the SMB-19 workflow (Day 9).

The Day 9 state is typed around one user request inside a conversation/thread.
It stores:
- the normalized user request and session identifier;
- conversation history through the ``messages`` reducer;
- the current intent and execution lifecycle status;
- compact tool-call summaries and verified tool-result evidence;
- planning context derived during request intake;
- explicit human-approval requirement, reason, status and feedback;
- safe error information (never raw exceptions or secrets);
- the validated final structured response and execution metadata.

The legacy ``TemplateAgentState`` is kept only for the Day 5 template graph
used by the original scaffold API/tests; the Day 9 workflow does not use the
old boolean ``approved`` flag or the generic ``pending_action`` field.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.prompts.structured_output import AgentIntent

ApprovalStatus = Literal[
    "not_required",
    "pending",
    "approved",
    "rejected",
    "changes_requested",
    "invalid",
]

ExecutionStatus = Literal[
    "received",
    "validating",
    "processing_request",
    "running_agent",
    "processing_tool_results",
    "awaiting_approval",
    "completed",
    "needs_input",
    "needs_approval",
    "not_found",
    "error",
]


class AgentState(TypedDict, total=False):
    """Typed state shared by every node in the Day 9 SMB-19 graph."""

    # Request and session identity
    user_request: str
    session_id: str

    # Conversation history. add_messages appends instead of replacing.
    messages: Annotated[list[BaseMessage], add_messages]

    # Current workflow classification and lifecycle state
    intent: AgentIntent | None
    execution_status: ExecutionStatus

    # Tool evidence: compact call summaries plus verified structured results
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]

    # Request-intake context (release scope, tool requirement, supported scope)
    planning_context: dict[str, Any]

    # Human approval requirement, status and decision feedback
    requires_human_approval: bool
    approval_reason: str | None
    approval_status: ApprovalStatus
    approval_feedback: dict[str, Any] | None

    # Safe error information (code, message, stage) or None
    error: dict[str, Any] | None

    # Validated AgentResponse-compatible final structured response
    final_response: dict[str, Any] | None

    # Execution metadata (session, request count, workflow flags)
    execution_metadata: dict[str, Any]


class TemplateAgentState(TypedDict, total=False):
    """Legacy Day 5 template graph state kept for scaffold compatibility."""

    messages: Annotated[list[BaseMessage], add_messages]
    pending_action: dict[str, Any] | None
    approved: bool


__all__ = [
    "ApprovalStatus",
    "ExecutionStatus",
    "AgentState",
    "TemplateAgentState",
]
