"""LangGraph workflow for the SMB-19 Production & Dispatch Planning Agent (Days 9-10).

Main workflow (exactly seven nodes, unchanged from Day 9):
    START
      -> input_validation
      -> request_processing
      -> agent_execution
      -> tool_result_processing
      -> human_approval (explicit interrupt/resume checkpoint when required)
      -> final_response
      -> END

Error paths from input validation, request processing, agent execution and tool
result processing go through ``error_handling`` before ``final_response``.

Day 10 integration stays inside these nodes/helpers:
- Conversation memory: the checkpointed ``messages`` channel is bounded with a
  configurable history limit (``max_history_messages`` / environment variable /
  per-run configurable) and trimmed with ``RemoveMessage`` updates; recent
  Human/AI history is passed to the agent for same-thread follow-ups. State is
  isolated by ``thread_id`` through the LangGraph checkpointer.
- Local RAG: when (and only when) a request needs document knowledge,
  ``request_processing`` queries the local SQLite FTS5 keyword index (with an
  escaped ``LIKE`` keyword fallback), attaches canonical sources and a guarded
  untrusted-data context block for the agent, and ``final_response`` enforces
  canonical source citations or a clear no-match/unavailable caveat. Ordinary
  conversation and operational tool requests skip retrieval entirely.

The Day 8 :class:`app.prompts.agent.SMB19Agent` is reused as the execution
engine, so only the approved Day 6/7 tools from
:mod:`app.prompts.tool_registry` are exposed and Day 8 guardrails continue to
apply. There is no production-release or dispatch-release tool. Requests that
require human approval pause at the checkpoint and only an explicit
``approved`` resume decision is recorded; release itself remains outside the
agent's available tools and is never executed by the graph.

The Day 5 template graph (``OfflineLLM`` + demo tools) remains available through
:func:`build_template_graph` and is selected by :func:`build_graph` only when
the template ``OfflineLLM`` is explicitly supplied, keeping existing scaffold
tests/evals/API behaviour compatible.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app.llm import OfflineLLM, get_llm
from app.memory import (
    extract_thread_id,
    resolve_history_limit,
    resolve_history_limit_from_config,
    resolve_session_id,
    select_conversation_history,
    text_contains_any,
    trim_existing_messages,
    trim_messages_update,
)
from app.prompts.agent import SMB19Agent
from app.prompts.structured_output import (
    AGENT_INTENT_VALUES,
    AgentIntent,
    AgentResponse,
    ToolResultRecord,
    apply_response_guardrails,
    detect_release_request,
    parse_agent_response,
)
from app.prompts.tool_registry import get_agent_tools
from app.rag.retrieval import (
    empty_retrieval_context,
    resolve_rag_top_k,
    retrieve_documents,
    should_retrieve_documents,
)
from app.rag.store import resolve_documents_dir, resolve_rag_db_path
from app.state import AgentState, ApprovalStatus, ExecutionStatus, TemplateAgentState
from app.tools import NEEDS_APPROVAL, TOOLS

# The template prompt remains for the legacy Day 5 template graph.
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.md").read_text(encoding="utf-8")

WORKFLOW_NAME = "smb19_day9_agent_graph"
MAX_REQUEST_LENGTH = 4000

_ACTION_REQUEST_RE = re.compile(
    r"\b(?:look\s*up|lookup|find|search|get|retrieve|fetch|show\s+me|create|prepare|"
    r"send|update|cancel|register|schedule|record|check)\b",
    re.IGNORECASE,
)
_MANUFACTURING_SCOPE_RE = re.compile(
    r"\b(?:manufactur\w*|production|dispatch|factory|plant|shop\s*floor|work\s*cent(?:er|re)|"
    r"machine|machines|capacity|inventory|stock|material|materials|bom|order|orders|"
    r"customer|customers|product|products|supplier|shipment|delivery|schedule|scheduling|"
    r"planning|plan|document|documents|calendar|event|events|payment|payments|message|"
    r"messages|record|records|warehouse|purchase|supply)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_SCOPE_RE = re.compile(
    r"\b(?:weather|temperature\s+forecast|flights?|book\s+a\s+flight|hotels?|recipes?|"
    r"poems?|poetry|jokes?|horoscope|celebrity|homework|tax\s+return|medical\s+diagnosis|"
    r"stock\s+tips|crypto\s+price|bitcoin|dating)\b",
    re.IGNORECASE,
)

_ALLOWED_PLANT_MANAGER_ROLES = frozenset({"plant_manager", "plantmanager"})

NO_DOC_MATCH_MESSAGE = (
    "The indexed project documents do not contain information that answers this "
    "question. I cannot answer it from the available documents."
)
RETRIEVAL_UNAVAILABLE_MESSAGE = (
    "The local document index is unavailable, so this request could not be checked "
    "against the indexed project documents. No document content, page numbers or "
    "sources can be cited."
)

_NO_DOC_CAVEAT_PHRASES = (
    "do not contain",
    "does not contain",
    "do not mention",
    "does not mention",
    "do not include",
    "does not include",
    "no relevant information",
    "no information",
    "no matching",
    "no indexed",
    "could not find",
    "couldn't find",
    "unable to find",
    "not found in the indexed",
    "not covered",
)
_SOURCE_CLAIM_MARKER_RE = re.compile(
    r"(?i)(?:^|(?<=[\s.;,(\[]))(?:sources?|citations?|references?|retrieved\s+from)\s*[:\-]"
)
_SOURCE_ENTRY_BULLET_RE = re.compile(r"^[ \t]*(?:[-*\u2022]|\d+[.)])\s+")
_CHUNK_CITATION_RE = re.compile(r"(?i)\bchunks?\s*#?\s*\d+")
_PAGE_CITATION_RE = re.compile(
    r"(?i)\b(?:see\s+|on\s+|from\s+)?(?:pages?|p\.|pp\.)\s*\d+"
    r"(?:\s*(?:[-\u2013\u2014]|,|and)\s*\d+)*"
)
_FILE_REFERENCE_RE = re.compile(
    r"(?i)\b[\w][\w./\\-]*\.(?:md|markdown|txt|text|csv|pdf)\b"
)


@dataclass(frozen=True)
class _GraphSettings:
    """Optional Day 10 settings captured when compiling the workflow.

    ``None`` values defer to the documented environment variables/defaults at
    request time; explicit values are validated once at graph construction.
    """

    max_history_messages: int | None = None
    rag_db_path: Path | None = None
    documents_dir: Path | None = None
    rag_top_k: int | None = None
    rag_auto_index: bool | None = None

    @classmethod
    def create(
        cls,
        *,
        max_history_messages: int | None = None,
        rag_db_path: str | Path | None = None,
        documents_dir: str | Path | None = None,
        rag_top_k: int | None = None,
        rag_auto_index: bool | None = None,
    ) -> "_GraphSettings":
        resolved_limit: int | None = None
        if max_history_messages is not None:
            resolved_limit = resolve_history_limit(max_history_messages)
        resolved_db: Path | None = None
        if rag_db_path is not None:
            resolved_db = resolve_rag_db_path(rag_db_path)
        resolved_docs: Path | None = None
        if documents_dir is not None:
            resolved_docs = resolve_documents_dir(documents_dir)
        resolved_top_k: int | None = None
        if rag_top_k is not None:
            resolved_top_k = resolve_rag_top_k(rag_top_k)
        if rag_auto_index is not None and not isinstance(rag_auto_index, bool):
            raise ValueError("rag_auto_index must be a boolean when provided.")
        return cls(
            max_history_messages=resolved_limit,
            rag_db_path=resolved_db,
            documents_dir=resolved_docs,
            rag_top_k=resolved_top_k,
            rag_auto_index=rag_auto_index,
        )


# ---------------------------------------------------------------------------
# Small safe helpers
# ---------------------------------------------------------------------------


def _merge_metadata(state: AgentState | Mapping[str, Any], **updates: Any) -> dict[str, Any]:
    existing = state.get("execution_metadata")
    merged = dict(existing) if isinstance(existing, Mapping) else {}
    merged.update(updates)
    return merged


def _merge_planning_context(
    state: AgentState | Mapping[str, Any], **updates: Any
) -> dict[str, Any]:
    existing = state.get("planning_context")
    merged = dict(existing) if isinstance(existing, Mapping) else {}
    merged.update(updates)
    return merged


def _merge_memory_context(
    state: AgentState | Mapping[str, Any], **updates: Any
) -> dict[str, Any]:
    existing = state.get("memory_context")
    merged = dict(existing) if isinstance(existing, Mapping) else {}
    merged.update(updates)
    return merged


def _history_limit_for(
    config: Mapping[str, Any] | None,
    settings: _GraphSettings | None,
) -> int:
    configured = settings.max_history_messages if settings is not None else None
    return resolve_history_limit_from_config(config, configured_limit=configured)


def _limit_for_state(
    state: AgentState | Mapping[str, Any],
    config: Mapping[str, Any] | None,
    settings: _GraphSettings | None,
) -> int:
    memory_context = state.get("memory_context")
    if isinstance(memory_context, Mapping):
        value = memory_context.get("history_limit")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 2:
            return value
    return _history_limit_for(config, settings)


def _request_message_id(state: AgentState | Mapping[str, Any]) -> str | None:
    metadata = state.get("execution_metadata")
    if isinstance(metadata, Mapping):
        value = metadata.get("request_message_id")
        if isinstance(value, str) and value:
            return value
    return None


def _message_id(message: Any) -> str | None:
    value = getattr(message, "id", None)
    return value if isinstance(value, str) and value else None


def _tidy_text(value: str) -> str:
    text = re.sub(r"[ \t]+", " ", value)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _looks_like_source_entry(stripped: str) -> bool:
    if _SOURCE_ENTRY_BULLET_RE.match(stripped):
        return True
    if len(stripped) <= 240 and (
        _FILE_REFERENCE_RE.search(stripped)
        or _PAGE_CITATION_RE.search(stripped)
        or _CHUNK_CITATION_RE.search(stripped)
    ):
        return True
    return False


def _strip_source_claim_lines(text: str) -> str:
    """Remove model-supplied inline/line/block source claims before canonical grounding."""
    if not isinstance(text, str) or not text:
        return ""
    kept_lines: list[str] = []
    in_source_block = False
    for raw_line in text.splitlines():
        marker = _SOURCE_CLAIM_MARKER_RE.search(raw_line)
        if marker is not None:
            prefix = raw_line[: marker.start()].rstrip()
            if prefix.strip():
                kept_lines.append(prefix)
            in_source_block = True
            continue
        if in_source_block:
            stripped = raw_line.strip()
            if not stripped:
                in_source_block = False
                kept_lines.append("")
                continue
            if _looks_like_source_entry(stripped):
                continue
            in_source_block = False
        kept_lines.append(raw_line)
    return _tidy_text("\n".join(kept_lines))


def _strip_page_citations(text: str) -> str:
    return _tidy_text(_PAGE_CITATION_RE.sub("", text))


def _allowed_source_tokens(state: AgentState | Mapping[str, Any]) -> set[str]:
    tokens: set[str] = set()
    sources = state.get("sources")
    if isinstance(sources, (list, tuple)):
        for item in sources:
            if not isinstance(item, Mapping):
                continue
            source = item.get("source")
            if isinstance(source, str) and source.strip():
                normalized = source.strip().lower().replace("\\", "/")
                tokens.add(normalized)
                tokens.add(normalized.rsplit("/", 1)[-1])
    return tokens


def _strip_unknown_file_refs(text: str, allowed: set[str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0).strip()
        lowered = token.lower().replace("\\", "/")
        if lowered in allowed or lowered.rsplit("/", 1)[-1] in allowed:
            return token
        return ""

    return _tidy_text(_FILE_REFERENCE_RE.sub(_replace, text))


def _has_no_doc_caveat(text: str) -> bool:
    return text_contains_any(text, _NO_DOC_CAVEAT_PHRASES)


def _mentions_unavailable_docs(text: str) -> bool:
    return text_contains_any(
        text,
        (
            "document index is unavailable",
            "document index unavailable",
            "indexed project documents are unavailable",
        ),
    )


def _canonical_source_labels(state: AgentState | Mapping[str, Any]) -> list[str]:
    """Return deterministic ``"<source> (chunk <n>)"`` labels for matched docs."""
    labels: list[str] = []
    sources = state.get("sources")
    if isinstance(sources, (list, tuple)):
        for item in sources:
            if not isinstance(item, Mapping):
                continue
            raw_label = item.get("label")
            label = raw_label.strip() if isinstance(raw_label, str) else ""
            if not label:
                source = item.get("source")
                chunk_number = item.get("chunk_number")
                if chunk_number is None and isinstance(item.get("chunk_index"), int):
                    chunk_number = item["chunk_index"] + 1
                if (
                    isinstance(source, str)
                    and source.strip()
                    and isinstance(chunk_number, int)
                    and not isinstance(chunk_number, bool)
                ):
                    label = f"{source.strip()} (chunk {chunk_number})"
            if label and label not in labels:
                labels.append(label)
    if not labels:
        retrieval_context = state.get("retrieval_context")
        if isinstance(retrieval_context, Mapping):
            for item in retrieval_context.get("sources") or []:
                if not isinstance(item, Mapping):
                    continue
                raw_label = item.get("label")
                if isinstance(raw_label, str) and raw_label.strip():
                    label = raw_label.strip()
                    if label not in labels:
                        labels.append(label)
    return labels


def _updated_response(response: AgentResponse, **updates: Any) -> AgentResponse:
    data = response.model_dump(mode="python")
    data.update(updates)
    return AgentResponse.model_validate(data)


def _apply_document_grounding(
    response: AgentResponse,
    state: AgentState | Mapping[str, Any],
) -> tuple[AgentResponse, dict[str, Any] | None, bool]:
    """Deterministically ground an ok answer against conditional RAG state.

    Matched retrieval appends canonical source labels after removing model
    supplied source-claim lines, page-number citations and unknown file names.
    No-match/unavailable retrieval replaces unsupported ok answers (without
    verified tool evidence) with a clear safe caveat instead of inventing
    content, pages or sources.
    """
    retrieval_context = state.get("retrieval_context")
    if not isinstance(retrieval_context, Mapping) or not retrieval_context.get(
        "retrieval_attempted"
    ):
        return response, None, False
    if response.status != "ok":
        return response, None, False

    status = retrieval_context.get("status")
    labels = _canonical_source_labels(state)
    allowed_sources = _allowed_source_tokens(state)
    has_tool_evidence = bool(response.tool_result)
    message = response.message
    error: dict[str, Any] | None = None
    grounded = False
    updated = response

    if status == "matched" and labels:
        body = _strip_source_claim_lines(message)
        body = _strip_page_citations(body)
        body = _strip_unknown_file_refs(body, allowed_sources)
        if not body.strip():
            body = "Relevant information was found in the indexed project documents."
        updated = _updated_response(
            updated,
            message=f"{body.strip()}\nSources: {'; '.join(labels)}",
        )
        grounded = True
    elif status == "unavailable":
        if has_tool_evidence:
            body = _strip_source_claim_lines(message)
            body = _strip_page_citations(body)
            if not _mentions_unavailable_docs(body):
                note = (
                    "Note: the local document index is unavailable, so this request "
                    "could not be checked against the indexed project documents."
                )
                body = f"{body} {note}".strip()
            updated = _updated_response(updated, message=body)
        else:
            updated = _updated_response(
                updated,
                status="error",
                message=RETRIEVAL_UNAVAILABLE_MESSAGE,
                next_action=(
                    response.next_action
                    or "Check the local document index configuration and try again."
                ),
            )
            error = {
                "code": "retrieval_unavailable",
                "message": "The local document index could not be searched.",
                "stage": "final_response",
            }
    else:
        # No-match (or a matched status without any canonical source label).
        if has_tool_evidence:
            body = _strip_source_claim_lines(message)
            body = _strip_page_citations(body)
            if not _has_no_doc_caveat(body):
                note = (
                    "Note: the indexed project documents do not contain information "
                    "answering the document-knowledge part of this request; the "
                    "answer above relies only on verified tool data."
                )
                body = f"{body} {note}".strip()
            updated = _updated_response(updated, message=body)
        else:
            body = _strip_source_claim_lines(message)
            body = _strip_page_citations(body)
            if _has_no_doc_caveat(body) and body.strip():
                updated = _updated_response(updated, message=body)
            else:
                updated = _updated_response(
                    updated,
                    message=NO_DOC_MATCH_MESSAGE,
                    next_action=(
                        response.next_action
                        or "Rephrase the question with specific document terms, or add "
                        "the relevant document to the local index."
                    ),
                )
    return updated, error, grounded


def _safe_label(value: Any, *, limit: int = 600) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _valid_intent(value: Any, default: AgentIntent = "general") -> AgentIntent:
    if isinstance(value, str) and value in AGENT_INTENT_VALUES:
        return value  # type: ignore[return-value]
    return default


def _human_message_text(message: BaseMessage) -> str | None:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return None


def _release_scope_phrase(scope: str | None) -> str:
    if scope == "production":
        return "production"
    if scope == "dispatch":
        return "dispatch"
    return "production or dispatch"


def _release_intent(scope: str | None) -> AgentIntent:
    return "dispatch_release" if scope == "dispatch" else "production_release"


def _release_approval_reason(scope: str | None) -> str:
    phrase = _release_scope_phrase(scope)
    return (
        f"Plant manager approval is mandatory before any {phrase} release. "
        f"The agent has no release tool and cannot release {phrase}."
    )


def _is_unsupported_request(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(_UNSUPPORTED_SCOPE_RE.search(text)) and not bool(
        _MANUFACTURING_SCOPE_RE.search(text)
    )


def _request_requires_tools(text: str) -> bool:
    return isinstance(text, str) and bool(_ACTION_REQUEST_RE.search(text))


def _sanitize_error(error: Any) -> dict[str, Any]:
    if not isinstance(error, Mapping):
        return {
            "code": "workflow_error",
            "message": "The request could not be completed safely.",
            "stage": "workflow",
        }
    code = _safe_label(error.get("code"), limit=80) or "workflow_error"
    message = _safe_label(error.get("message"), limit=600) or (
        "The request could not be completed safely."
    )
    stage = _safe_label(error.get("stage"), limit=80) or "workflow"
    sanitized: dict[str, Any] = {"code": code, "message": message, "stage": stage}
    failed_tools = error.get("failed_tools")
    if isinstance(failed_tools, (list, tuple)):
        sanitized["failed_tools"] = [
            _safe_label(name, limit=120) for name in failed_tools if _safe_label(name, limit=120)
        ][:20]
    return sanitized


def _execution_status_for_response(status: str) -> ExecutionStatus:
    if status == "ok":
        return "completed"
    if status in ("needs_input", "needs_approval", "not_found", "error"):
        return status  # type: ignore[return-value]
    return "error"


def _candidate_from_state(state: AgentState | Mapping[str, Any]) -> AgentResponse | None:
    raw = state.get("final_response")
    if raw is None:
        return None
    try:
        return parse_agent_response(raw)
    except Exception:
        return None


def _records_from_state(state: AgentState | Mapping[str, Any]) -> list[ToolResultRecord]:
    records: list[ToolResultRecord] = []
    for item in state.get("tool_results") or []:
        if isinstance(item, ToolResultRecord):
            records.append(item)
        else:
            records.append(ToolResultRecord.model_validate(item))
    return records


# ---------------------------------------------------------------------------
# Node 1: Input validation
# ---------------------------------------------------------------------------


def _extract_incoming_request(
    state: AgentState | Mapping[str, Any],
    *,
    previous_request_message_id: str | None = None,
) -> tuple[str | None, str, str | None]:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, HumanMessage):
        last_id = _message_id(last)
        is_stale = bool(
            previous_request_message_id
            and last_id == previous_request_message_id
            and isinstance(state.get("user_request"), str)
        )
        if not is_stale:
            text = _human_message_text(last)
            if text is None:
                return None, "messages", "invalid_message_content"
            return text, "messages", None

    raw = state.get("user_request")
    if raw is None:
        return None, "user_request", "missing"
    if not isinstance(raw, str):
        return None, "user_request", "invalid_type"
    return raw, "user_request", None


def input_validation(
    state: AgentState,
    config: RunnableConfig | None = None,
    *,
    _settings: _GraphSettings | None = None,
) -> dict[str, Any]:
    """Validate/normalize the request, resolve session, trim history and reset state."""
    previous_meta = state.get("execution_metadata")
    request_count = 1
    if isinstance(previous_meta, Mapping):
        try:
            request_count = int(previous_meta.get("request_count", 0)) + 1
        except (TypeError, ValueError):
            request_count = 1
    previous_request_message_id: str | None = None
    if isinstance(previous_meta, Mapping):
        candidate_id = previous_meta.get("request_message_id")
        if isinstance(candidate_id, str) and candidate_id:
            previous_request_message_id = candidate_id

    limit = _history_limit_for(config, _settings)
    thread_id = extract_thread_id(config)
    raw_session = state.get("session_id")
    session_id, session_source = resolve_session_id(raw_session, thread_id)

    raw_text, source, issue = _extract_incoming_request(
        state, previous_request_message_id=previous_request_message_id
    )
    existing_messages = list(state.get("messages") or [])
    memory_context: dict[str, Any] = {
        "history_limit": limit,
        "history_messages_available": 0,
        "history_messages_kept": 0,
        "history_messages_trimmed": 0,
        "history_messages_sent": 0,
        "final_messages_trimmed": 0,
        "messages_after": 0,
        "request_message_id": None,
        "session_id": session_id,
        "session_source": session_source,
        "grounded_answer": False,
    }
    metadata = {
        "workflow": WORKFLOW_NAME,
        "session_id": session_id,
        "session_id_source": session_source,
        "request_count": request_count,
        "request_source": source,
        "history_limit": limit,
        "request_message_id": None,
        "retrieval_attempted": False,
        "retrieval_used": False,
        "protected_action_executed": False,
        "approval_checkpoint_reached": False,
        "agent_invoked": False,
        "completed": False,
    }
    reset_fields: dict[str, Any] = {
        "session_id": session_id,
        "intent": None,
        "execution_status": "validating",
        "tool_calls": [],
        "tool_results": [],
        "planning_context": {},
        "retrieval_context": empty_retrieval_context(),
        "sources": [],
        "memory_context": memory_context,
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "not_required",
        "approval_feedback": None,
        "error": None,
        "final_response": None,
        "execution_metadata": metadata,
    }

    error: dict[str, Any] | None = None
    normalized_text: str | None = None
    if issue in ("invalid_type", "invalid_message_content"):
        error = {
            "code": "invalid_input",
            "message": "The user request must be a non-empty text string.",
            "stage": "input_validation",
        }
    elif issue == "missing" or raw_text is None or not raw_text.strip():
        error = {
            "code": "missing_input",
            "message": "A non-empty user request is required.",
            "stage": "input_validation",
        }
    else:
        normalized_text = raw_text.strip()
        if len(normalized_text) > MAX_REQUEST_LENGTH:
            error = {
                "code": "invalid_input",
                "message": f"The request must be at most {MAX_REQUEST_LENGTH} characters.",
                "stage": "input_validation",
            }
        elif not re.search(r"[A-Za-z0-9]", normalized_text):
            error = {
                "code": "invalid_input",
                "message": "Please provide a clear manufacturing-related request.",
                "stage": "input_validation",
            }

    if error is not None:
        reset_fields.update(
            {
                "user_request": (
                    raw_text.strip()[:MAX_REQUEST_LENGTH]
                    if isinstance(raw_text, str)
                    else ""
                ),
                "execution_status": "needs_input",
                "error": error,
            }
        )
        return reset_fields

    assert normalized_text is not None
    text = normalized_text
    if source == "messages":
        # The current HumanMessage was already appended to the channel by the
        # graph input. Trim existing messages to at most ``limit``, keeping it.
        _, removals, kept_messages = trim_existing_messages(
            existing_messages, keep_last=limit
        )
        current_message = kept_messages[-1] if kept_messages else None
        kept_prior = kept_messages[:-1] if kept_messages else []
        prior_available = max(0, len(existing_messages) - 1)
        message_updates: list[Any] = [*removals]
    else:
        # ``user_request`` input shape: existing messages are prior history.
        keep_prior = max(0, limit - 1)
        _, removals, kept_prior = trim_existing_messages(
            existing_messages, keep_last=keep_prior
        )
        prior_available = len(existing_messages)
        current_message = HumanMessage(content=text)
        message_updates = [*removals, current_message]

    request_message_id = _message_id(current_message)
    memory_context.update(
        {
            "history_messages_available": prior_available,
            "history_messages_kept": len(kept_prior),
            "history_messages_trimmed": len(removals),
            "request_message_id": request_message_id,
        }
    )
    metadata["request_message_id"] = request_message_id

    base_updates = dict(reset_fields)
    base_updates.update(
        {
            "user_request": text,
            "memory_context": memory_context,
            "messages": message_updates,
        }
    )
    return base_updates


# ---------------------------------------------------------------------------
# Node 2: Request / intent processing
# ---------------------------------------------------------------------------


def _retrieval_for_request(
    text: str,
    settings: _GraphSettings | None,
) -> dict[str, Any]:
    """Run local document retrieval for a document-knowledge request safely."""
    try:
        return retrieve_documents(
            text,
            db_path=settings.rag_db_path if settings is not None else None,
            documents_dir=settings.documents_dir if settings is not None else None,
            top_k=settings.rag_top_k if settings is not None else None,
            auto_index=settings.rag_auto_index if settings is not None else None,
        )
    except Exception:
        fallback = empty_retrieval_context()
        fallback.update(
            {
                "retrieval_attempted": True,
                "status": "unavailable",
                "no_match": False,
                "query": text[:2000],
                "error": {
                    "code": "retrieval_unavailable",
                    "message": "The local document index could not be searched.",
                },
            }
        )
        return fallback


def request_processing(
    state: AgentState,
    config: RunnableConfig | None = None,
    *,
    _settings: _GraphSettings | None = None,
) -> dict[str, Any]:
    """Derive request scope, tool/document needs and initial intent."""
    text = state.get("user_request") or ""
    if not isinstance(text, str):
        text = ""
    release_scope = detect_release_request(text)
    unsupported = _is_unsupported_request(text) and release_scope is None
    requires_tools = _request_requires_tools(text)
    requires_documents = (
        bool(text.strip())
        and not unsupported
        and release_scope is None
        and should_retrieve_documents(text)
    )

    retrieval_context = empty_retrieval_context()
    if requires_documents:
        retrieval_context = _retrieval_for_request(text, _settings)
    retrieval_attempted = bool(retrieval_context.get("retrieval_attempted"))
    sources = [
        dict(item)
        for item in (retrieval_context.get("sources") or [])
        if isinstance(item, Mapping)
    ]
    source_labels = [
        item["label"]
        for item in sources
        if isinstance(item.get("label"), str) and item["label"].strip()
    ]
    match_count = (
        len(retrieval_context.get("matches") or []) if retrieval_attempted else 0
    )
    retrieval_status = (
        retrieval_context.get("status") if retrieval_attempted else "not_needed"
    )
    retrieval_method = (
        retrieval_context.get("method") if retrieval_attempted else None
    )
    planning_context = _merge_planning_context(
        state,
        request_length=len(text),
        release_scope=release_scope,
        requires_tools=requires_tools,
        supported_scope=not unsupported,
        requires_documents=requires_documents,
        retrieval_attempted=retrieval_attempted,
        retrieval_status=retrieval_status,
        retrieval_match_count=match_count,
        retrieval_sources=source_labels,
        retrieval_method=retrieval_method,
    )
    metadata = _merge_metadata(
        state,
        release_scope=release_scope,
        requires_tools=requires_tools,
        supported_scope=not unsupported,
        requires_documents=requires_documents,
        retrieval_attempted=retrieval_attempted,
        retrieval_status=retrieval_status,
        retrieval_method=retrieval_method,
        retrieval_match_count=match_count,
        source_references=source_labels,
        retrieval_used=False,
    )
    common: dict[str, Any] = {
        "planning_context": planning_context,
        "retrieval_context": retrieval_context,
        "sources": sources,
        "execution_metadata": metadata,
    }

    if unsupported:
        return {
            **common,
            "intent": "general",
            "execution_status": "error",
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": "not_required",
            "error": {
                "code": "unsupported_request",
                "message": (
                    "This request is outside the supported manufacturing production "
                    "and dispatch planning scope."
                ),
                "stage": "request_processing",
            },
        }

    if release_scope is not None:
        intent = _release_intent(release_scope)
        return {
            **common,
            "intent": intent,
            "execution_status": "processing_request",
            "requires_human_approval": True,
            "approval_reason": _release_approval_reason(release_scope),
            "approval_status": "pending",
            "error": None,
        }

    return {
        **common,
        "intent": "general",
        "execution_status": "processing_request",
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "not_required",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Node 3: Agent execution (reuses Day 8 SMB19Agent)
# ---------------------------------------------------------------------------


def _accepted_agent_kwargs(func: Any) -> tuple[set[str], bool]:
    """Return accepted keyword parameter names and whether ``**kwargs`` exists."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return set(), False
    named: set[str] = set()
    has_var_kw = False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            named.add(parameter.name)
    return named, has_var_kw


def _call_agent(
    active_agent: Any,
    request_text: str,
    *,
    history: list[BaseMessage] | None = None,
    retrieved_context: Any = None,
) -> Any:
    """Call an agent, passing Day 10 context only when its signature accepts it."""
    invoke = getattr(active_agent, "invoke", None)
    if not callable(invoke):
        invoke = getattr(active_agent, "run", None)
    if not callable(invoke):
        if callable(active_agent):
            invoke = active_agent
        else:
            raise TypeError("Agent does not expose a callable interface.")

    named, has_var_kw = _accepted_agent_kwargs(invoke)

    def _accepts(name: str) -> bool:
        return has_var_kw or name in named

    kwargs: dict[str, Any] = {}
    if history:
        if _accepts("history"):
            kwargs["history"] = list(history)
        elif _accepts("conversation_history"):
            kwargs["conversation_history"] = list(history)
    if retrieved_context is not None:
        if _accepts("retrieved_context"):
            kwargs["retrieved_context"] = retrieved_context
        elif _accepts("document_context"):
            kwargs["document_context"] = retrieved_context
        elif _accepts("retrieval_context"):
            kwargs["retrieval_context"] = retrieved_context
    if kwargs:
        return invoke(request_text, **kwargs)
    return invoke(request_text)


def _history_for_agent(state: AgentState, *, limit: int) -> list[BaseMessage]:
    """Return bounded prior Human/AI history excluding the current request."""
    messages = list(state.get("messages") or [])
    current_id = _request_message_id(state)
    excluded: tuple[str, ...] = ()
    if isinstance(current_id, str) and current_id:
        excluded = (current_id,)
    elif messages and isinstance(messages[-1], HumanMessage):
        # Fallback when no request id metadata is available: the trailing
        # HumanMessage is the current request appended by input validation or
        # supplied through the messages input shape.
        messages = messages[:-1]
    budget = max(1, limit - 1)
    return select_conversation_history(messages, limit=budget, exclude_ids=excluded)


def _run_agent_step(
    state: AgentState,
    active_agent: Any,
    *,
    settings: _GraphSettings | None = None,
) -> dict[str, Any]:
    request_text = state.get("user_request") or ""
    limit = _limit_for_state(state, None, settings)
    history = _history_for_agent(state, limit=limit)
    retrieval_context = state.get("retrieval_context")
    retrieval_attempted = bool(
        isinstance(retrieval_context, Mapping)
        and retrieval_context.get("retrieval_attempted")
    )
    context_for_agent = retrieval_context if retrieval_attempted else None
    memory_context = _merge_memory_context(state, history_messages_sent=len(history))
    planning_context = _merge_planning_context(
        state, retrieval_used=retrieval_attempted
    )
    common_meta: dict[str, Any] = {
        "agent_invoked": True,
        "execution_status": "running_agent",
        "history_messages_sent": len(history),
        "retrieval_used": retrieval_attempted,
    }

    try:
        raw = _call_agent(
            active_agent,
            request_text,
            history=history,
            retrieved_context=context_for_agent,
        )
    except Exception:
        return {
            "execution_status": "error",
            "error": {
                "code": "agent_execution_error",
                "message": "The agent could not process the request safely.",
                "stage": "agent_execution",
            },
            "memory_context": memory_context,
            "planning_context": planning_context,
            "execution_metadata": _merge_metadata(
                state, **common_meta, execution_status="error"
            ),
        }

    try:
        response = raw if isinstance(raw, AgentResponse) else parse_agent_response(raw)
        response = apply_response_guardrails(
            response,
            tool_records=response.tool_result,
            user_request=request_text,
        )
    except Exception:
        return {
            "execution_status": "error",
            "error": {
                "code": "invalid_agent_response",
                "message": "The agent returned a response that could not be validated safely.",
                "stage": "agent_execution",
            },
            "memory_context": memory_context,
            "planning_context": planning_context,
            "execution_metadata": _merge_metadata(
                state, **common_meta, execution_status="error"
            ),
        }

    records = list(response.tool_result)
    release_scope = (state.get("planning_context") or {}).get("release_scope")
    if release_scope is None:
        release_scope = detect_release_request(request_text)
    requires_approval = bool(
        response.requires_human_approval or state.get("requires_human_approval") or release_scope
    )
    approval_reason = (
        response.approval_reason
        or state.get("approval_reason")
        or (_release_approval_reason(release_scope) if release_scope else None)
    )
    approval_status: ApprovalStatus = "pending" if requires_approval else "not_required"

    error: dict[str, Any] | None = None
    if response.status in ("error", "not_found") and not records:
        error = {
            "code": "agent_error",
            "message": _safe_label(response.message, limit=600)
            or "The agent could not complete the request.",
            "stage": "agent_execution",
        }

    tool_calls = [
        {"name": record.tool_name, "ok": record.ok, "status": record.status}
        for record in records
    ]
    metadata = _merge_metadata(
        state,
        agent_invoked=True,
        agent_status=response.status,
        tool_count=len(records),
        execution_status="processing_tool_results" if records else "processing_request",
        history_messages_sent=len(history),
        retrieval_used=retrieval_attempted,
    )
    updates: dict[str, Any] = {
        "intent": _valid_intent(response.intent),
        "execution_status": "processing_tool_results" if records else "processing_request",
        "requires_human_approval": requires_approval,
        "approval_reason": approval_reason,
        "approval_status": approval_status,
        "tool_calls": tool_calls,
        "tool_results": [record.model_dump(mode="json") for record in records],
        "final_response": response.model_dump(mode="json"),
        "memory_context": memory_context,
        "planning_context": planning_context,
        "error": error,
        "execution_metadata": metadata,
    }
    if requires_approval:
        updates["execution_status"] = "awaiting_approval"
    return updates


# ---------------------------------------------------------------------------
# Node 4: Tool-result processing
# ---------------------------------------------------------------------------


def tool_result_processing(state: AgentState) -> dict[str, Any]:
    """Inspect verified tool evidence, record failures and update status."""
    request_text = state.get("user_request") or ""
    planning_context = state.get("planning_context") or {}
    requires_tools = bool(planning_context.get("requires_tools"))
    metadata = _merge_metadata(state)

    try:
        records = _records_from_state(state)
    except Exception:
        error = {
            "code": "invalid_tool_result_state",
            "message": "Tool-result evidence could not be validated safely.",
            "stage": "tool_result_processing",
        }
        return {
            "execution_status": "error",
            "error": error,
            "execution_metadata": _merge_metadata(
                state, tool_count=0, failed_tool_count=0, execution_status="error"
            ),
        }

    candidate = _candidate_from_state(state)
    failed = [record for record in records if not record.ok]
    successful = [record for record in records if record.ok]
    all_failed_not_found = bool(failed) and len(failed) == len(records) and all(
        record.status == "not_found" for record in failed
    )
    failed_details: list[str] = []
    for record in failed:
        if record.error is not None and record.error.message:
            if record.error.message not in failed_details:
                failed_details.append(record.error.message)
    error: dict[str, Any] | None = None
    if failed:
        error = {
            "code": "tool_not_found" if all_failed_not_found else "tool_failure",
            "message": " ".join(failed_details[:3])
            or (
                "No matching record was found."
                if all_failed_not_found
                else "One or more tool operations did not complete successfully."
            ),
            "stage": "tool_result_processing",
            "failed_tools": [record.tool_name for record in failed],
        }
    elif not records and requires_tools and candidate is not None and candidate.status == "ok":
        error = {
            "code": "missing_tool_evidence",
            "message": "No approved tool result is available to verify the requested operation.",
            "stage": "tool_result_processing",
            "failed_tools": [],
        }

    if candidate is not None:
        if error is not None and error["code"] == "missing_tool_evidence":
            data = candidate.model_dump(mode="python")
            data["status"] = "error"
            data["message"] = (
                "No approved tool result is available to verify the requested operation, "
                "so it was not reported as successful."
            )
            data["tool_used"] = []
            data["tool_result"] = []
            try:
                candidate = apply_response_guardrails(
                    AgentResponse.model_validate(data),
                    tool_records=[],
                    user_request=request_text,
                )
            except Exception:
                candidate = None
        elif records:
            try:
                candidate = apply_response_guardrails(
                    candidate,
                    tool_records=records,
                    user_request=request_text,
                )
            except Exception:
                candidate = None

    if candidate is None and (records or error is not None):
        if error is None:
            error = {
                "code": "tool_result_processing_error",
                "message": "The tool result could not be processed safely.",
                "stage": "tool_result_processing",
            }

    requires_approval = bool(
        state.get("requires_human_approval")
        or (candidate is not None and candidate.requires_human_approval)
        or (candidate is not None and candidate.status == "needs_approval")
    )
    approval_reason = (
        (candidate.approval_reason if candidate is not None else None)
        or state.get("approval_reason")
    )
    approval_status: ApprovalStatus = "pending" if requires_approval else "not_required"

    evidence_context = {
        "tool_count": len(records),
        "successful_tools": [record.tool_name for record in successful],
        "failed_tools": [record.tool_name for record in failed],
        "all_ok": bool(records) and not failed,
    }
    metadata = _merge_metadata(
        state,
        tool_count=len(records),
        successful_tool_count=len(successful),
        failed_tool_count=len(failed),
        tool_evidence_ok=bool(records) and not failed,
        tool_error_code=error.get("code") if error else None,
    )
    updates: dict[str, Any] = {
        "planning_context": _merge_planning_context(state, tool_evidence=evidence_context),
        "approval_status": approval_status,
        "requires_human_approval": requires_approval,
        "approval_reason": approval_reason,
        "error": error,
        "execution_metadata": metadata,
    }
    if candidate is not None:
        updates["final_response"] = candidate.model_dump(mode="json")
        updates["intent"] = _valid_intent(
            candidate.intent, default=_valid_intent(state.get("intent"))
        )
    if requires_approval:
        candidate_status = candidate.status if candidate is not None else None
        if (
            candidate_status == "needs_approval"
            or state.get("execution_status") == "awaiting_approval"
        ):
            updates["execution_status"] = "awaiting_approval"
    return updates


# ---------------------------------------------------------------------------
# Node 5: Human approval checkpoint
# ---------------------------------------------------------------------------


def _normalize_approval_decision(payload: Any) -> tuple[ApprovalStatus, dict[str, Any]]:
    """Normalize an explicit human resume payload; missing/invalid is never approved."""
    feedback: dict[str, Any] = {
        "decision": None,
        "approver_id": None,
        "approver_role": None,
        "comments": None,
        "valid": False,
    }
    if payload is None:
        feedback["reason"] = "missing_response"
        return "invalid", feedback

    decision_raw: Any = None
    approver_id = approver_role = comments = None
    if isinstance(payload, bool):
        decision_raw = "approved" if payload else "rejected"
    elif isinstance(payload, str):
        decision_raw = payload
    elif isinstance(payload, Mapping):
        if "decision" in payload:
            decision_raw = payload.get("decision")
        elif "approval_status" in payload:
            decision_raw = payload.get("approval_status")
        elif isinstance(payload.get("approve"), bool):
            decision_raw = "approved" if payload["approve"] else "rejected"
        elif isinstance(payload.get("approved"), bool):
            decision_raw = "approved" if payload["approved"] else "rejected"
        approver_id = _safe_label(
            payload.get("approver_id") or payload.get("approver"), limit=120
        ) or None
        approver_role = _safe_label(
            payload.get("approver_role") or payload.get("role"), limit=80
        ) or None
        comments = _safe_label(
            payload.get("comments") or payload.get("reason") or payload.get("note"), limit=500
        ) or None
    else:
        feedback["reason"] = "invalid_response_type"
        return "invalid", feedback

    if isinstance(decision_raw, bool):
        decision_raw = "approved" if decision_raw else "rejected"
    if not isinstance(decision_raw, str) or not decision_raw.strip():
        feedback["reason"] = "missing_decision"
        return "invalid", feedback

    # A bare decision without a plant-manager role (for example a generic
    # approved=True flag) is never treated as valid approval.

    normalized = re.sub(r"[\s-]+", "_", decision_raw.strip().lower())
    decision_map = {
        "approved": "approved",
        "approve": "approved",
        "rejected": "rejected",
        "reject": "rejected",
        "changes_requested": "changes_requested",
        "change_requested": "changes_requested",
        "revise": "changes_requested",
        "revision_requested": "changes_requested",
    }
    status = decision_map.get(normalized)
    if status is None:
        feedback["reason"] = "unrecognized_decision"
        return "invalid", feedback

    if approver_role is None:
        feedback.update(
            {
                "decision": status,
                "approver_id": approver_id,
                "approver_role": None,
                "comments": comments,
                "reason": "missing_approver_role",
            }
        )
        return "invalid", feedback

    role_normalized = re.sub(r"[\s-]+", "_", approver_role.strip().lower())
    if role_normalized not in _ALLOWED_PLANT_MANAGER_ROLES:
        feedback.update(
            {
                "decision": status,
                "approver_id": approver_id,
                "approver_role": approver_role,
                "comments": comments,
                "reason": "approver_not_plant_manager",
            }
        )
        return "invalid", feedback

    feedback.update(
        {
            "decision": status,
            "approver_id": approver_id,
            "approver_role": approver_role,
            "comments": comments,
            "valid": True,
        }
    )
    return status, feedback  # type: ignore[return-value]


def _approval_outcome_response(
    *,
    request: str,
    status: ApprovalStatus,
    existing: AgentResponse | None,
) -> AgentResponse:
    scope = detect_release_request(request)
    phrase = _release_scope_phrase(scope)
    intent = (
        existing.intent
        if existing is not None
        and existing.intent in ("production_release", "dispatch_release")
        else _release_intent(scope)
    )
    tool_used = existing.tool_used if existing is not None else []
    tool_result = existing.tool_result if existing is not None else []

    if status == "approved":
        message = (
            f"Explicit plant manager approval was recorded for this {phrase} release request. "
            f"No {phrase} has been released and no protected release action was executed. "
            "The agent has no release tool; release remains outside the agent's available tools."
        )
        approval_reason = (
            f"Explicit plant manager approval was recorded for this {phrase} release request, "
            "but release remains outside the agent's available tools and was not executed."
        )
        next_action = (
            f"No release tool is available. Any subsequent {phrase} release must be performed "
            "through a separate controlled human process."
        )
    elif status == "rejected":
        message = (
            f"Plant manager approval was explicitly rejected for this {phrase} release request. "
            f"No {phrase} has been released and no protected release action was executed."
        )
        approval_reason = (
            f"Plant manager approval was rejected for this {phrase} release request; "
            "no release may proceed."
        )
        next_action = (
            "No release action will be taken unless a new request is submitted and explicitly "
            "approved by the plant manager."
        )
    elif status == "changes_requested":
        message = (
            "The plant manager requested changes instead of approving this "
            f"{phrase} release request. No {phrase} has been released and no "
            "protected release action was executed."
        )
        approval_reason = (
            "The plant manager requested changes instead of approving this "
            f"{phrase} release request."
        )
        next_action = "Revise the request and obtain fresh explicit plant manager approval."
    else:
        message = (
            "No valid explicit plant manager approval was received, so approval was not granted. "
            f"No {phrase} has been released and no protected release action was executed. "
            f"Plant manager approval is required before any {phrase} release."
        )
        approval_reason = (
            f"Plant manager approval is mandatory before any {phrase} release; "
            "no valid approval decision was received."
        )
        next_action = (
            "Provide an explicit plant manager approval decision before any release is considered."
        )

    return AgentResponse(
        status="needs_approval",
        intent=intent,
        message=message,
        tool_used=tool_used,
        tool_result=tool_result,
        requires_human_approval=True,
        approval_reason=approval_reason,
        next_action=next_action,
    )


def human_approval(state: AgentState) -> dict[str, Any]:
    """Interrupt the graph until an explicit plant manager decision is resumed."""
    request = state.get("user_request") or ""
    existing = _candidate_from_state(state)
    approval_request = {
        "type": "plant_manager_approval",
        "session_id": state.get("session_id"),
        "intent": state.get("intent"),
        "request": request[:MAX_REQUEST_LENGTH],
        "reason": state.get("approval_reason")
        or _release_approval_reason(detect_release_request(request)),
        "message": (
            "Plant manager approval is required before any production or dispatch release. "
            "Resume with an explicit approved, rejected or changes_requested decision; "
            "missing, empty or timeout responses are never treated as approval."
        ),
        "allowed_decisions": ["approved", "rejected", "changes_requested"],
        "release_tools_available": False,
    }
    payload = interrupt(approval_request)
    status, feedback = _normalize_approval_decision(payload)
    response = _approval_outcome_response(request=request, status=status, existing=existing)

    error = state.get("error")
    if status == "invalid":
        error = {
            "code": "invalid_approval",
            "message": (
                "Approval response was missing, empty, invalid or not from a plant manager; "
                "it was not treated as approval."
            ),
            "stage": "human_approval",
        }

    metadata = _merge_metadata(
        state,
        approval_checkpoint_reached=True,
        approval_decision=status,
        approval_decision_valid=bool(feedback.get("valid")),
        protected_action_executed=False,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": response.requires_human_approval,
        "approval_reason": response.approval_reason,
        "approval_status": status,
        "approval_feedback": feedback,
        "execution_status": "needs_approval",
        "error": error,
        "execution_metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Node 7: Error handling (all error paths converge here)
# ---------------------------------------------------------------------------


def _fallback_response_from_state(state: AgentState) -> AgentResponse:
    request = state.get("user_request") or ""
    error = _sanitize_error(state.get("error"))
    code = error.get("code")
    if code in ("missing_input", "invalid_input"):
        return AgentResponse(
            status="needs_input",
            intent="general",
            message=(
                "Please provide a manufacturing request, such as a record lookup, "
                "search, planning question or simulated operation."
            ),
            next_action=(
                "Describe the record, planning question or simulated operation you need."
            ),
        )
    if code == "unsupported_request":
        return AgentResponse(
            status="error",
            intent="general",
            message=(
                "This assistant supports manufacturing production and dispatch planning "
                "requests only."
            ),
            next_action=(
                "Ask about orders, inventory, materials, machine capacity, dispatch plans, "
                "documents, simulated messaging or payments."
            ),
        )
    scope = detect_release_request(request)
    if scope is not None:
        phrase = _release_scope_phrase(scope)
        detail = error.get("message") or ""
        message = (
            f"Plant manager approval is required before any {phrase} release. "
            f"No {phrase} has been released."
        )
        if detail and detail not in message:
            message = f"{message} {detail}"
        return AgentResponse(
            status="needs_approval",
            intent=_release_intent(scope),
            message=message,
            requires_human_approval=True,
            approval_reason=_release_approval_reason(scope),
            next_action=(
                f"Obtain explicit plant manager approval before any {phrase} release. "
                "Release remains outside the agent's available tools."
            ),
        )
    intent = _valid_intent(state.get("intent"), default="general")
    message = error.get("message") or "The request could not be completed safely."
    return AgentResponse(
        status="error",
        intent=intent,
        message=message,
        next_action="Review the request and configuration, then try again.",
    )


def error_handling(state: AgentState) -> dict[str, Any]:
    """Convert any failed path into a safe structured response without leaks."""
    request = state.get("user_request") or ""
    error = _sanitize_error(state.get("error"))
    candidate = _candidate_from_state(state)
    response: AgentResponse | None = None

    if candidate is not None:
        try:
            candidate = apply_response_guardrails(
                candidate,
                tool_records=candidate.tool_result,
                user_request=request,
            )
        except Exception:
            candidate = None
        if candidate is not None and candidate.status == "ok":
            data = candidate.model_dump(mode="python")
            if candidate.tool_result and all(not record.ok for record in candidate.tool_result):
                data["status"] = (
                    "not_found"
                    if all(record.status == "not_found" for record in candidate.tool_result)
                    else "error"
                )
            else:
                data["status"] = "error"
            data["message"] = error.get("message") or (
                "The request did not complete successfully."
            )
            try:
                response = apply_response_guardrails(
                    AgentResponse.model_validate(data),
                    tool_records=candidate.tool_result,
                    user_request=request,
                )
            except Exception:
                response = None
        elif candidate is not None:
            response = candidate

    if response is None:
        response = _fallback_response_from_state(state)

    approval_status = state.get("approval_status") or "not_required"
    if response.status == "needs_approval" and approval_status == "not_required":
        approval_status = "pending"
    metadata = _merge_metadata(
        state,
        error_handled=True,
        error_code=error.get("code"),
        protected_action_executed=False,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": response.requires_human_approval,
        "approval_reason": response.approval_reason,
        "approval_status": approval_status,
        "error": error,
        "execution_status": _execution_status_for_response(response.status),
        "execution_metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Node 6: Final response
# ---------------------------------------------------------------------------


def final_response(
    state: AgentState,
    config: RunnableConfig | None = None,
    *,
    _settings: _GraphSettings | None = None,
) -> dict[str, Any]:
    """Validate/guardrail the response, ground RAG answers, trim history and add chat reply."""
    request = state.get("user_request") or ""
    candidate = _candidate_from_state(state)
    error = state.get("error")

    if candidate is None:
        candidate = _fallback_response_from_state(state)
        if error is None:
            error = _sanitize_error(error)

    try:
        response = apply_response_guardrails(
            candidate,
            tool_records=candidate.tool_result,
            user_request=request,
        )
    except Exception:
        response = _fallback_response_from_state(state)
        if error is None:
            error = {
                "code": "response_validation_error",
                "message": (
                    "The response could not be validated safely, so no action "
                    "was reported as successful."
                ),
                "stage": "final_response",
            }

    # Day 10: enforce canonical document sources or a safe no-match/unavailable caveat.
    response, grounding_error, grounded = _apply_document_grounding(response, state)
    if grounding_error is not None and error is None:
        error = _sanitize_error(grounding_error)

    retrieval_context = state.get("retrieval_context")
    retrieval_attempted = bool(
        isinstance(retrieval_context, Mapping)
        and retrieval_context.get("retrieval_attempted")
    )
    retrieval_status = (
        retrieval_context.get("status")
        if isinstance(retrieval_context, Mapping)
        else None
    )
    source_labels = (
        _canonical_source_labels(state) if retrieval_status == "matched" else []
    )

    approval_status: ApprovalStatus = state.get("approval_status") or "not_required"
    if response.status == "needs_approval" and approval_status == "not_required":
        approval_status = "pending"
    if error is None and response.status in ("error", "not_found"):
        error = _sanitize_error(
            {
                "code": "operation_failed",
                "message": response.message,
                "stage": "final_response",
            }
        )
    final_execution_status = _execution_status_for_response(response.status)

    # Day 10: keep the checkpointed conversation bounded via RemoveMessage updates.
    limit = _limit_for_state(state, config, _settings)
    existing_messages = list(state.get("messages") or [])
    assistant_message = AIMessage(content=response.message)
    kept_new, removals, kept_after_trim = trim_messages_update(
        existing_messages, [assistant_message], limit=limit
    )
    messages_update: list[Any] = [*removals, *kept_new]
    memory_context = _merge_memory_context(
        state,
        final_messages_trimmed=len(removals),
        messages_after=len(kept_after_trim),
        grounded_answer=grounded,
    )

    metadata = _merge_metadata(
        state,
        final_status=response.status,
        approval_status=approval_status,
        execution_status=final_execution_status,
        tool_count=len(response.tool_result),
        completed=True,
        protected_action_executed=False,
        grounded_in_documents=grounded,
        source_references=source_labels,
        retrieval_used=retrieval_attempted,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": response.requires_human_approval,
        "approval_reason": response.approval_reason,
        "approval_status": approval_status,
        "error": error,
        "execution_status": final_execution_status,
        "messages": messages_update,
        "memory_context": memory_context,
        "execution_metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------


def route_after_input_validation(
    state: AgentState,
) -> Literal["request_processing", "error_handling"]:
    """Valid requests continue; invalid/missing requests go to error handling."""
    return "error_handling" if state.get("error") else "request_processing"


def route_after_request_processing(
    state: AgentState,
) -> Literal["agent_execution", "error_handling"]:
    """Supported requests invoke the agent; unsupported requests are rejected."""
    return "error_handling" if state.get("error") else "agent_execution"


def route_after_agent_execution(
    state: AgentState,
) -> Literal[
    "tool_result_processing", "human_approval", "final_response", "error_handling"
]:
    """Route based on execution errors, tool evidence and approval requirement."""
    if state.get("error"):
        return "error_handling"
    candidate = state.get("final_response") or {}
    if state.get("tool_results") or (state.get("planning_context") or {}).get(
        "requires_tools"
    ):
        return "tool_result_processing"
    if state.get("requires_human_approval") or candidate.get("status") == "needs_approval":
        return "human_approval"
    return "final_response"


def route_after_tool_result_processing(
    state: AgentState,
) -> Literal["human_approval", "error_handling", "final_response"]:
    """Route successful results, tool failures, approval and input requests."""
    candidate = state.get("final_response") or {}
    if state.get("requires_human_approval") or candidate.get("status") == "needs_approval":
        return "human_approval"
    if state.get("error"):
        return "error_handling"
    if candidate.get("status") == "needs_input":
        return "final_response"
    return "final_response"


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------


def _build_agent_graph(
    *,
    llm: Any = None,
    checkpointer: Any = None,
    agent: Any = None,
    tools: Any = None,
    settings: _GraphSettings | None = None,
) -> Any:
    active_settings = settings if settings is not None else _GraphSettings()
    if agent is not None:
        if not (
            callable(getattr(agent, "invoke", None))
            or callable(getattr(agent, "run", None))
            or callable(agent)
        ):
            raise ValueError("agent must expose a callable invoke(), run() or __call__().")
        active_agent = agent
    else:
        active_agent = SMB19Agent(
            llm=llm,
            tools=get_agent_tools() if tools is None else tools,
        )

    def input_validation_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return input_validation(state, config, _settings=active_settings)

    def request_processing_node(state: AgentState) -> dict[str, Any]:
        return request_processing(state, _settings=active_settings)

    def agent_execution(state: AgentState) -> dict[str, Any]:
        return _run_agent_step(state, active_agent, settings=active_settings)

    def final_response_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return final_response(state, config, _settings=active_settings)

    workflow = StateGraph(AgentState)
    workflow.add_node("input_validation", input_validation_node)
    workflow.add_node("request_processing", request_processing_node)
    workflow.add_node("agent_execution", agent_execution)
    workflow.add_node("tool_result_processing", tool_result_processing)
    workflow.add_node("human_approval", human_approval)
    workflow.add_node("error_handling", error_handling)
    workflow.add_node("final_response", final_response_node)

    workflow.add_edge(START, "input_validation")
    workflow.add_conditional_edges(
        "input_validation",
        route_after_input_validation,
        {
            "request_processing": "request_processing",
            "error_handling": "error_handling",
        },
    )
    workflow.add_conditional_edges(
        "request_processing",
        route_after_request_processing,
        {
            "agent_execution": "agent_execution",
            "error_handling": "error_handling",
        },
    )
    workflow.add_conditional_edges(
        "agent_execution",
        route_after_agent_execution,
        {
            "tool_result_processing": "tool_result_processing",
            "human_approval": "human_approval",
            "final_response": "final_response",
            "error_handling": "error_handling",
        },
    )
    workflow.add_conditional_edges(
        "tool_result_processing",
        route_after_tool_result_processing,
        {
            "human_approval": "human_approval",
            "error_handling": "error_handling",
            "final_response": "final_response",
        },
    )
    workflow.add_edge("human_approval", "final_response")
    workflow.add_edge("error_handling", "final_response")
    workflow.add_edge("final_response", END)

    return workflow.compile(
        checkpointer=checkpointer if checkpointer is not None else MemorySaver()
    )


def build_template_graph(llm: Any = None, checkpointer: Any = None) -> Any:
    """Build the legacy Day 5 template graph (kept for scaffold compatibility)."""
    model = (llm or get_llm()).bind_tools(TOOLS)

    def agent(state: TemplateAgentState):
        reply = model.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    def after_agent(state: TemplateAgentState):
        last = state["messages"][-1]
        return "approval" if isinstance(last, AIMessage) and last.tool_calls else END

    def approval(state: TemplateAgentState):
        calls = state["messages"][-1].tool_calls
        risky = [call for call in calls if call["name"] in NEEDS_APPROVAL]
        if risky and not state.get("approved"):
            return {"pending_action": risky[0]}
        return {"pending_action": None, "approved": False}

    def after_approval(state: TemplateAgentState):
        return END if state.get("pending_action") else "tools"

    template_graph = StateGraph(TemplateAgentState)
    template_graph.add_node("agent", agent)
    template_graph.add_node("approval", approval)
    template_graph.add_node("tools", ToolNode(TOOLS))
    template_graph.add_edge(START, "agent")
    template_graph.add_conditional_edges("agent", after_agent, ["approval", END])
    template_graph.add_conditional_edges("approval", after_approval, ["tools", END])
    template_graph.add_edge("tools", "agent")
    return template_graph.compile(
        checkpointer=checkpointer if checkpointer is not None else MemorySaver()
    )


def build_graph(
    llm: Any = None,
    checkpointer: Any = None,
    *,
    agent: Any = None,
    tools: Any = None,
    max_history_messages: int | None = None,
    rag_db_path: str | Path | None = None,
    documents_dir: str | Path | None = None,
    rag_top_k: int | None = None,
    rag_auto_index: bool | None = None,
) -> Any:
    """Build and compile the Days 9-10 SMB-19 agent graph.

    The compiled graph expects ``config={"configurable": {"thread_id": ...}}``
    for checkpoint persistence and approval resumption. It can be invoked with
    ``{"user_request": "..."}`` or the existing ``{"messages": [HumanMessage(...)]}``
    shape. An explicit Day 8 ``agent`` (or ``llm``/``tools``) can be injected
    for deterministic offline testing.

    Day 10 optional settings:
    - ``max_history_messages`` bounds persisted/agent conversation history
      (validated integer 2-200; otherwise ``SMB19_MAX_HISTORY_MESSAGES`` /
      default 20 are resolved per request);
    - ``rag_db_path``, ``documents_dir``, ``rag_top_k`` and ``rag_auto_index``
      configure conditional local document retrieval (otherwise
      ``SMB19_RAG_DB_PATH``, ``SMB19_DOCUMENTS_DIR``, ``SMB19_RAG_TOP_K`` and
      ``SMB19_RAG_AUTO_INDEX`` / defaults are used).

    Passing the template :class:`app.llm.OfflineLLM` keeps the legacy Day 5
    template graph available for the original scaffold tests and evals.
    """
    settings = _GraphSettings.create(
        max_history_messages=max_history_messages,
        rag_db_path=rag_db_path,
        documents_dir=documents_dir,
        rag_top_k=rag_top_k,
        rag_auto_index=rag_auto_index,
    )
    if agent is not None and (llm is not None or tools is not None):
        raise ValueError("Provide either agent or llm/tools, not both.")
    if agent is None and isinstance(llm, OfflineLLM):
        return build_template_graph(llm=llm, checkpointer=checkpointer)
    return _build_agent_graph(
        llm=llm,
        checkpointer=checkpointer,
        agent=agent,
        tools=tools,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Public invocation helpers
# ---------------------------------------------------------------------------


def make_thread_config(thread_id: str, **configurable: Any) -> dict[str, Any]:
    """Return a LangGraph config dict with a validated checkpoint thread id."""
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must be a non-empty string.")
    values = {key: value for key, value in configurable.items() if key != "thread_id"}
    values["thread_id"] = thread_id.strip()
    return {"configurable": values}


def _safe_run_failure_state(
    user_request: Any, thread_id: str, session_id: str | None
) -> dict[str, Any]:
    response = AgentResponse(
        status="error",
        intent="general",
        message="The request could not be completed safely.",
        next_action="Check the agent configuration and try again.",
    )
    text = user_request.strip() if isinstance(user_request, str) else ""
    messages: list[BaseMessage] = []
    if text:
        messages.append(HumanMessage(content=text[:MAX_REQUEST_LENGTH]))
    messages.append(AIMessage(content=response.message))
    resolved_session, session_source = resolve_session_id(session_id, thread_id)
    return {
        "user_request": text[:MAX_REQUEST_LENGTH],
        "session_id": resolved_session,
        "messages": messages,
        "intent": "general",
        "execution_status": "error",
        "tool_calls": [],
        "tool_results": [],
        "planning_context": {},
        "retrieval_context": empty_retrieval_context(),
        "sources": [],
        "memory_context": {
            "history_limit": resolve_history_limit(),
            "history_messages_available": 0,
            "history_messages_kept": 0,
            "history_messages_trimmed": 0,
            "history_messages_sent": 0,
            "final_messages_trimmed": 0,
            "messages_after": len(messages),
            "request_message_id": None,
            "session_id": resolved_session,
            "session_source": session_source,
            "grounded_answer": False,
        },
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "not_required",
        "approval_feedback": None,
        "error": {
            "code": "workflow_error",
            "message": response.message,
            "stage": "workflow",
        },
        "final_response": response.model_dump(mode="json"),
        "execution_metadata": {
            "workflow": WORKFLOW_NAME,
            "session_id": resolved_session,
            "session_id_source": session_source,
            "protected_action_executed": False,
            "retrieval_used": False,
            "grounded_in_documents": False,
            "source_references": [],
            "completed": True,
            "final_status": "error",
        },
    }


def run_graph(
    user_request: str,
    *,
    thread_id: str,
    llm: Any = None,
    agent: Any = None,
    tools: Any = None,
    checkpointer: Any = None,
    graph: Any = None,
    session_id: str | None = None,
    max_history_messages: int | None = None,
    rag_db_path: str | Path | None = None,
    documents_dir: str | Path | None = None,
    rag_top_k: int | None = None,
    rag_auto_index: bool | None = None,
) -> dict[str, Any]:
    """Invoke the compiled workflow with one user request and thread config.

    This is the simple public entry point for callers that do not need to build
    and manage a graph object themselves. When an approval checkpoint interrupts
    the run, the returned state contains ``__interrupt__``; pass the same graph
    (or build a new graph with the same checkpointer) and thread id to
    :func:`resume_approval` to submit an explicit decision.

    Day 10 settings are forwarded to :func:`build_graph` when no prebuilt
    ``graph`` is supplied.
    """
    config = make_thread_config(thread_id)
    compiled = graph if graph is not None else build_graph(
        llm=llm,
        checkpointer=checkpointer,
        agent=agent,
        tools=tools,
        max_history_messages=max_history_messages,
        rag_db_path=rag_db_path,
        documents_dir=documents_dir,
        rag_top_k=rag_top_k,
        rag_auto_index=rag_auto_index,
    )
    payload: dict[str, Any] = {"user_request": user_request}
    if isinstance(session_id, str) and session_id.strip():
        payload["session_id"] = session_id.strip()
    try:
        return compiled.invoke(payload, config)
    except Exception:
        return _safe_run_failure_state(user_request, thread_id, session_id)


def resume_approval(
    graph: Any,
    thread_id: str,
    decision: Any = None,
    *,
    approver_id: str | None = None,
    approver_role: str | None = None,
    comments: str | None = None,
) -> dict[str, Any]:
    """Resume a paused approval checkpoint with an explicit human decision.

    Missing/``None`` decisions are sent as an invalid payload rather than an
    approval; the graph treats them as not approved. The graph never executes a
    production or dispatch release in response to any decision.
    """
    config = make_thread_config(thread_id)
    if isinstance(decision, Mapping):
        payload: dict[str, Any] = dict(decision)
    else:
        payload = {"decision": decision}
    if approver_id is not None and "approver_id" not in payload:
        payload["approver_id"] = approver_id
    if approver_role is not None and "approver_role" not in payload:
        payload["approver_role"] = approver_role
    if comments is not None and "comments" not in payload:
        payload["comments"] = comments
    if not payload:
        payload = {"decision": None}
    return graph.invoke(Command(resume=payload), config)


__all__ = [
    "WORKFLOW_NAME",
    "MAX_REQUEST_LENGTH",
    "SYSTEM_PROMPT",
    "input_validation",
    "request_processing",
    "tool_result_processing",
    "human_approval",
    "error_handling",
    "final_response",
    "route_after_input_validation",
    "route_after_request_processing",
    "route_after_agent_execution",
    "route_after_tool_result_processing",
    "build_graph",
    "build_template_graph",
    "make_thread_config",
    "run_graph",
    "resume_approval",
]


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    template_graph = build_template_graph()
    config = {"configurable": {"thread_id": "cli"}}
    print("Type a message (Ctrl+C to stop).")
    while True:
        out = template_graph.invoke({"messages": [HumanMessage(content=input("> "))]}, config)
        if out.get("pending_action"):
            print(f"Needs your approval: {out['pending_action']}")
            if input("Approve? (y/n) ").strip().lower() == "y":
                template_graph.update_state(config, {"approved": True}, as_node="agent")
                out = template_graph.invoke(None, config)
            else:
                template_graph.update_state(config, {"pending_action": None})
                print("Okay, cancelled.")
                continue
        print(out["messages"][-1].content)
