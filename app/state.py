"""Shared LangGraph state for the SMB-19 workflow (Days 9-11).

The state is typed around one user request inside a conversation/thread.
It stores:
- the normalized user request and session identifier;
- conversation history through the ``messages`` reducer (bounded via trimming);
- memory metadata (history limit/usage) for the current request;
- the current intent and execution lifecycle status;
- compact tool-call summaries and verified tool-result evidence;
- planning context derived during request intake (including conditional
  document-retrieval decisions);
- conditional local RAG retrieval context and canonical source references;
- explicit human-approval requirement, reason, status and feedback;
- Day 11 pending simulated operation (messaging send / payment create or
  update) awaiting approval and the verified outcome of any executed operation;
- safe error information (never raw exceptions or secrets);
- the validated final structured response and execution metadata.

The legacy ``TemplateAgentState`` is kept only for the Day 5 template graph
used by the original scaffold API/tests; the Day 9/10/11 workflow does not use
the old boolean ``approved`` flag or the generic ``pending_action`` field.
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

    # Conversation history. add_messages appends instead of replacing; the
    # graph trims old messages with RemoveMessage updates to keep it bounded.
    messages: Annotated[list[BaseMessage], add_messages]

    # Day 10 memory metadata for the current request (limit/history usage)
    memory_context: dict[str, Any]

    # Current workflow classification and lifecycle state
    intent: AgentIntent | None
    execution_status: ExecutionStatus

    # Tool evidence: compact call summaries plus verified structured results
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]

    # Request-intake context (release scope, tool requirement, supported scope,
    # conditional document-retrieval decision and summary)
    planning_context: dict[str, Any]

    # Day 10 conditional local RAG retrieval details and canonical sources
    retrieval_context: dict[str, Any]
    sources: list[dict[str, Any]]

    # Human approval requirement, status and decision feedback
    requires_human_approval: bool
    approval_reason: str | None
    approval_status: ApprovalStatus
    approval_feedback: dict[str, Any] | None

    # Day 11 exact pending simulated operation awaiting explicit approval
    pending_operation: dict[str, Any] | None
    # Day 11 verified outcome of the pending operation after a human decision
    operation_execution: dict[str, Any] | None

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
