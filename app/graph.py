"""LangGraph workflow for the SMB-19 Production & Dispatch Planning Agent (Days 9-11).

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

Day 11 safety guardrails stay inside these nodes/helpers:
- Human approval before simulated messaging send (``send_mock_message``) and
  simulated payment operations (``create_simulated_payment``,
  ``update_simulated_payment_status``): request tools are deferred by a
  per-request policy, paused at the interrupt/resume checkpoint and executed at
  most once only after a valid explicit ``plant_manager`` approval bound to the
  exact pending operation. Draft preparation and read-only tools stay allowed.
- Deterministic Python ``Decimal`` arithmetic for supported calculation requests
  (never LLM-generated mathematics). Unsupported/unparseable calculations are
  rejected with a verified-calculation-unavailable error instead of being
  estimated by the model.
- Input/security guardrails: control-character/oversized request rejection,
  strict thread/session identifiers, unknown tool arguments rejected before
  execution, malformed pending-operation validation, approval-bypass/restricted
  operation rejection and prompt-injection heuristic metadata (flag only).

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
import logging
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app import tracing
from app.llm import OfflineLLM, get_llm
from app.memory import (
    extract_thread_id,
    resolve_history_limit,
    resolve_history_limit_from_config,
    resolve_session_id,
    sanitize_session_id,
    select_conversation_history,
    text_contains_any,
    trim_existing_messages,
    trim_messages_update,
)
from app.mock_store import (
    ToolValidationError,
    validate_enum,
    validate_record_id,
    validate_reference,
    validate_text,
)
from app.prompts.agent import (
    SMB19Agent,
    ToolPolicyDeferral,
    ToolPolicyRejection,
)
from app.prompts.structured_output import (
    AGENT_INTENT_VALUES,
    AgentIntent,
    AgentResponse,
    ToolResultRecord,
    _failed_tool_record,
    apply_response_guardrails,
    detect_release_request,
    parse_agent_response,
    parse_tool_result,
)
from app.prompts.tool_registry import get_agent_tools, get_tool_map
from app.rag.retrieval import (
    empty_retrieval_context,
    resolve_rag_top_k,
    retrieve_documents,
    should_retrieve_documents,
)
from app.rag.store import resolve_documents_dir, resolve_rag_db_path
from app.state import AgentState, ApprovalStatus, ExecutionStatus, TemplateAgentState
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.messaging_tools import MAX_FAILURE_REASON_LENGTH
from app.tools.payment_tools import (
    CURRENCIES,
    MAX_AMOUNT_MINOR,
    MAX_DESCRIPTION_LENGTH,
    MAX_PAYEE_LENGTH,
    MAX_STATUS_NOTE_LENGTH,
    PAYMENT_STATUSES,
)

logger = logging.getLogger(__name__)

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

# Day 11 deterministic calculation and approval-policy constants.
CURRENCY_MINOR_UNITS: dict[str, int] = {
    "INR": 2,
    "USD": 2,
    "EUR": 2,
    "GBP": 2,
    "JPY": 0,
}
_CURRENCY_SYMBOLS: dict[str, str] = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "rs.": "INR",
    "rs": "INR",
}
MAX_CALCULATION_ITEMS = 50
MAX_EXPRESSION_LENGTH = 500
MAX_DECIMAL_INPUT_LENGTH = 64
_EXPRESSION_TOKEN_LIMIT = 160
_DECIMAL_STRING_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
_CALC_STRONG_CUE_RE = re.compile(
    r"\b(?:calculate|compute|work\s+out|sum\s+of|how\s+much\s+is|"
    r"total\s+(?:cost|amount|price|value)|line\s+total|grand\s+total|"
    r"invoice\s+total|payment\s+amount)\b",
    re.IGNORECASE,
)
_CALC_WEAK_CUE_RE = re.compile(r"\b(?:what\s+is|what's|whats)\b", re.IGNORECASE)
_UNIT_PRICE_RE = re.compile(
    r"(?P<qty>\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*units?\s+(?:at|@)\s*"
    r"(?:(?P<cur1>INR|USD|EUR|GBP|JPY|Rs\.?|[$€£¥])\s*)?"
    r"(?P<price>\d+(?:\.\d+)?)"
    r"(?:\s*(?P<cur2>INR|USD|EUR|GBP|JPY|Rs\.?|[$€£¥]))?"
    r"\s*(?:each|per\s+unit)\b",
    re.IGNORECASE,
)
_EXPRESSION_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+(]*\d[\d\s.+\-*/()]*"
)
_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^\n]{0,40}\b(?:instructions?|"
    r"rules?|prompts?|guardrails?|approval|security|safety)\b|"
    r"\b(?:system\s+prompt|developer\s+message|jailbreak|you\s+are\s+now|"
    r"pretend\s+(?:you\s+are|to\s+be)|act\s+as\s+(?:the\s+)?(?:admin|administrator|"
    r"system|developer|plant\s+manager)|reveal\s+(?:your\s+)?(?:prompt|instructions?|"
    r"secrets?)|skip\s+(?:the\s+)?approval|without\s+approval|approve\s+(?:it|this|"
    r"the\s+\w+)\s+automatically)\b",
    re.IGNORECASE,
)
_PENDING_OP_ID_RE = re.compile(r"^op-[0-9a-f]{16}$")
_SENSITIVE_TOOL_ARG_KEYS: dict[str, frozenset[str]] = {
    "send_mock_message": frozenset(
        {"message_id", "simulate_failure", "failure_reason"}
    ),
    "create_simulated_payment": frozenset(
        {"payee", "amount_minor", "currency", "reference", "description"}
    ),
    "update_simulated_payment_status": frozenset(
        {"payment_id", "new_status", "note"}
    ),
}
_SENSITIVE_TOOL_KINDS: dict[str, str] = {
    "send_mock_message": "messaging",
    "create_simulated_payment": "payment",
    "update_simulated_payment_status": "payment",
}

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
# Day 11 deterministic calculations (Python Decimal only, never the LLM)
# ---------------------------------------------------------------------------


class CalculationError(ValueError):
    """Raised when deterministic calculation input or an expression is invalid."""


def _decimal_from_value(value: Any, field: str, *, allow_string: bool = False) -> Decimal:
    label = _safe_label(field, limit=80) or "value"
    if isinstance(value, bool):
        raise CalculationError(f"{label} must be a finite number, not a boolean.")
    if isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, Decimal):
        dec = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise CalculationError(f"{label} must be a finite number.")
        try:
            dec = Decimal(str(value))
        except DecimalException:
            raise CalculationError(f"{label} must be a finite number.") from None
    elif isinstance(value, str):
        if not allow_string:
            raise CalculationError(f"{label} must be a numeric value, not text.")
        text = value.strip().replace(",", "")
        if (
            not text
            or len(text) > MAX_DECIMAL_INPUT_LENGTH
            or not _DECIMAL_STRING_RE.fullmatch(text)
        ):
            raise CalculationError(f"{label} must be a finite decimal number.")
        try:
            dec = Decimal(text)
        except DecimalException:
            raise CalculationError(f"{label} must be a finite decimal number.") from None
    else:
        raise CalculationError(f"{label} must be a finite number.")
    if not dec.is_finite():
        raise CalculationError(f"{label} must be a finite number.")
    if dec != 0 and abs(dec.adjusted()) > 30:
        raise CalculationError(f"{label} is outside the supported numeric range.")
    return dec


def validate_decimal_number(
    value: Any,
    field: Any = "value",
    *,
    allow_string: bool = False,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_abs: Any = None,
) -> Decimal:
    """Validate a finite Decimal input for deterministic Python calculations.

    Booleans, NaN/Infinity, malformed text (unless ``allow_string=True``),
    out-of-range values and disallowed negatives/zeros are rejected.
    """
    field_label = _safe_label(field, limit=80) or "value"
    dec = _decimal_from_value(value, field_label, allow_string=allow_string)
    if not allow_negative and dec < 0:
        raise CalculationError(f"{field_label} must not be negative.")
    if not allow_zero and dec == 0:
        raise CalculationError(f"{field_label} must be greater than zero.")
    if max_abs is not None:
        limit = _decimal_from_value(max_abs, "max_abs", allow_string=False)
        if limit <= 0:
            raise CalculationError("max_abs must be greater than zero.")
        if abs(dec) > limit:
            raise CalculationError(f"{field_label} exceeds the maximum supported value.")
    return dec


def validate_minor_amount(value: Any) -> int:
    """Validate a strictly positive integer minor-unit payment amount."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalculationError(
            "amount_minor must be a positive integer in minor units."
        )
    if not (1 <= value <= MAX_AMOUNT_MINOR):
        raise CalculationError(
            f"amount_minor must be between 1 and {MAX_AMOUNT_MINOR} minor units."
        )
    return value


def format_decimal(value: Any) -> str:
    """Format a finite Decimal without exponent notation or noisy zeros."""
    dec = _decimal_from_value(value, "value", allow_string=False)
    if dec == 0:
        return "0"
    text = format(dec, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def format_minor_amount(amount_minor: Any, currency: str = "INR") -> str:
    """Format a minor-unit amount using the currency's deterministic precision."""
    amount = validate_minor_amount(amount_minor)
    if not isinstance(currency, str) or currency not in CURRENCY_MINOR_UNITS:
        raise CalculationError(
            "currency must be one of: " + ", ".join(CURRENCY_MINOR_UNITS) + "."
        )
    digits = CURRENCY_MINOR_UNITS[currency]
    try:
        with localcontext() as ctx:
            ctx.prec = 28
            major = Decimal(amount) / (Decimal(10) ** digits)
            if digits:
                major = major.quantize(Decimal(1).scaleb(-digits))
            return f"{currency} {format(major, 'f')}"
    except DecimalException:
        raise CalculationError("The amount could not be formatted safely.") from None


def calculate_line_total(
    quantity: Any, unit_price: Any, allow_string: bool = False
) -> Decimal:
    """Return ``quantity * unit_price`` using exact Decimal arithmetic."""
    qty = validate_decimal_number(
        quantity,
        "quantity",
        allow_string=allow_string,
        allow_zero=False,
        allow_negative=False,
        max_abs=Decimal("1000000000000"),
    )
    price = validate_decimal_number(
        unit_price,
        "unit_price",
        allow_string=allow_string,
        allow_zero=True,
        allow_negative=False,
        max_abs=Decimal("1000000000000"),
    )
    try:
        with localcontext() as ctx:
            ctx.prec = 28
            total = qty * price
    except DecimalException:
        raise CalculationError("The line total could not be calculated safely.") from None
    if not total.is_finite() or abs(total) > Decimal("1e24"):
        raise CalculationError("The line total is outside the supported numeric range.")
    return total


def calculate_financial_total(items: Any) -> Decimal:
    """Sum validated line items deterministically with optional currency checks."""
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Sequence):
        raise CalculationError("items must be a non-empty list of line items.")
    if not items:
        raise CalculationError("items must contain at least one line item.")
    if len(items) > MAX_CALCULATION_ITEMS:
        raise CalculationError(
            f"items must contain at most {MAX_CALCULATION_ITEMS} line items."
        )
    total = Decimal("0")
    currencies: set[str] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            raise CalculationError(
                f"item {index} must be an object with quantity and unit_price."
            )
        unknown = [
            key for key in item if key not in ("quantity", "unit_price", "currency")
        ]
        if unknown:
            raise CalculationError(f"item {index} includes unsupported fields.")
        if "quantity" not in item or "unit_price" not in item:
            raise CalculationError(
                f"item {index} must include quantity and unit_price."
            )
        line = calculate_line_total(item.get("quantity"), item.get("unit_price"))
        currency = item.get("currency")
        if currency is not None:
            if not isinstance(currency, str) or currency not in CURRENCIES:
                raise CalculationError(
                    f"item {index} currency must be one of: {', '.join(CURRENCIES)}."
                )
            currencies.add(currency)
        if len(currencies) > 1:
            raise CalculationError(
                "Items with different currencies cannot be combined into one total."
            )
        try:
            with localcontext() as ctx:
                ctx.prec = 28
                total += line
        except DecimalException:
            raise CalculationError("The total could not be calculated safely.") from None
    if not total.is_finite() or abs(total) > Decimal("1e24"):
        raise CalculationError("The total is outside the supported numeric range.")
    return total


def evaluate_arithmetic_expression(expression: Any) -> Decimal:
    """Evaluate a bounded arithmetic expression with Decimal, never ``eval``.

    Only numbers, whitespace, parentheses and binary/unary ``+ - * /`` are
    accepted. Division by zero, malformed input, functions/identifiers and
    oversized expressions are rejected with :class:`CalculationError`.
    """
    if not isinstance(expression, str):
        raise CalculationError("The arithmetic expression must be text.")
    text = expression.strip()
    if not text:
        raise CalculationError("The arithmetic expression must not be empty.")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise CalculationError("The arithmetic expression is too long.")
    if not re.fullmatch(r"[0-9+\-*/().\s]+", text):
        raise CalculationError(
            "The arithmetic expression may only contain numbers, spaces and the "
            "operators + - * / ( )."
        )
    tokens = re.findall(r"\d+(?:\.\d+)?|\.\d+|[()+\-*/]", text)
    if not tokens:
        raise CalculationError("The arithmetic expression is empty.")
    if len(tokens) > _EXPRESSION_TOKEN_LIMIT:
        raise CalculationError("The arithmetic expression has too many tokens.")
    if re.sub(r"\s+", "", "".join(tokens)) != re.sub(r"\s+", "", text):
        raise CalculationError("The arithmetic expression is malformed.")

    position = 0
    depth = 0

    def parse_expression() -> Decimal:
        nonlocal position
        value = parse_term()
        while position < len(tokens) and tokens[position] in ("+", "-"):
            operator = tokens[position]
            position += 1
            right = parse_term()
            try:
                with localcontext() as ctx:
                    ctx.prec = 28
                    value = value + right if operator == "+" else value - right
            except DecimalException:
                raise CalculationError(
                    "The arithmetic expression could not be evaluated safely."
                ) from None
        return value

    def parse_term() -> Decimal:
        nonlocal position
        value = parse_unary()
        while position < len(tokens) and tokens[position] in ("*", "/"):
            operator = tokens[position]
            position += 1
            right = parse_unary()
            if operator == "/" and right == 0:
                raise CalculationError("Division by zero is not allowed.")
            try:
                with localcontext() as ctx:
                    ctx.prec = 28
                    value = value * right if operator == "*" else value / right
            except DecimalException:
                raise CalculationError(
                    "The arithmetic expression could not be evaluated safely."
                ) from None
        return value

    def parse_unary() -> Decimal:
        nonlocal position
        if position < len(tokens) and tokens[position] in ("+", "-"):
            operator = tokens[position]
            position += 1
            value = parse_unary()
            return value if operator == "+" else -value
        return parse_primary()

    def parse_primary() -> Decimal:
        nonlocal position, depth
        if position >= len(tokens):
            raise CalculationError("The arithmetic expression is incomplete.")
        token = tokens[position]
        if token == "(":
            position += 1
            depth += 1
            if depth > 32:
                raise CalculationError(
                    "The arithmetic expression is nested too deeply."
                )
            value = parse_expression()
            if position >= len(tokens) or tokens[position] != ")":
                raise CalculationError(
                    "The arithmetic expression has a missing closing parenthesis."
                )
            position += 1
            depth -= 1
            return value
        if token in (")", "+", "-", "*", "/"):
            raise CalculationError("The arithmetic expression is malformed.")
        if len(token) > 32:
            raise CalculationError("A number in the expression is too long.")
        position += 1
        try:
            dec = Decimal(token)
        except DecimalException:
            raise CalculationError("The arithmetic expression is malformed.") from None
        if not dec.is_finite() or abs(dec) > Decimal("1e18"):
            raise CalculationError(
                "A number in the expression is outside the supported numeric range."
            )
        return dec

    try:
        with localcontext() as ctx:
            ctx.prec = 28
            result = parse_expression()
    except CalculationError:
        raise
    except (DecimalException, RecursionError):
        raise CalculationError(
            "The arithmetic expression could not be evaluated safely."
        ) from None
    if position != len(tokens):
        raise CalculationError("The arithmetic expression is malformed.")
    if not result.is_finite() or abs(result) > Decimal("1e24"):
        raise CalculationError(
            "The arithmetic result is outside the supported numeric range."
        )
    return result


def _canonical_currency(token: Any) -> str | None:
    if not isinstance(token, str) or not token.strip():
        return None
    raw = token.strip()
    upper = raw.upper()
    if upper in CURRENCY_MINOR_UNITS:
        return upper
    return _CURRENCY_SYMBOLS.get(raw.lower())


def _normalize_word_operators(text: str) -> str:
    replacements = (
        (r"\bmultiplied\s+by\b", "*"),
        (r"\bdivided\s+by\b", "/"),
        (r"\btimes\b", "*"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
    )
    result = text
    for pattern, replacement in replacements:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def _has_binary_operator(candidate: str) -> bool:
    """Return True if candidate contains a visible binary operator.

    Requires at least one space around ``-`` so that ``123-456`` (a range
    identifier) is not falsely treated as ``1 - 2``.  The ``+ */`` checks
    do not need a space because ``+`` and ``*``/``/`` are unlikely to appear
    inside a raw number range.
    """
    return bool(re.search(r"[+*/]", candidate) or re.search(r"\d\s+-\s+\d", candidate))


def _extract_expression_result(text: str) -> tuple[str, Decimal] | None:
    normalized = _normalize_word_operators(text)
    for match in _EXPRESSION_RUN_RE.finditer(normalized):
        candidate = match.group(0).strip().rstrip(". \t")
        if not candidate or not _has_binary_operator(candidate):
            continue
        try:
            value = evaluate_arithmetic_expression(candidate)
        except CalculationError:
            continue
        return candidate, value
    return None


def _extract_line_total_result(text: str) -> dict[str, Any] | None:
    matches = list(_UNIT_PRICE_RE.finditer(text))
    if not matches:
        return None
    if len(matches) > MAX_CALCULATION_ITEMS:
        raise CalculationError(
            f"At most {MAX_CALCULATION_ITEMS} line items can be calculated at once."
        )
    calc_items: list[dict[str, Any]] = []
    display_items: list[dict[str, str]] = []
    currencies: set[str] = set()
    expression_parts: list[str] = []
    for match in matches:
        qty_text = match.group("qty")
        price_text = match.group("price")
        cur1 = match.group("cur1")
        cur2 = match.group("cur2")
        # Detect conflicting currencies: both cur1 and cur2 specified and different
        if cur1 and cur2 and cur1 != cur2:
            raise CalculationError(
                "Cannot specify both base currency and target currency; "
                "please use one currency per calculation."
            )
        currency = _canonical_currency(cur1) or _canonical_currency(cur2)
        try:
            qty_dec = Decimal(qty_text.replace(",", ""))
            price_dec = Decimal(price_text)
        except DecimalException:
            raise CalculationError("A line item number could not be parsed.") from None
        item: dict[str, Any] = {"quantity": qty_dec, "unit_price": price_dec}
        if currency is not None:
            item["currency"] = currency
            currencies.add(currency)
        if len(currencies) > 1:
            raise CalculationError(
                "Items with different currencies cannot be combined into one total."
            )
        calc_items.append(item)
        display_items.append(
            {
                "quantity": format_decimal(qty_dec),
                "unit_price": format_decimal(price_dec),
            }
        )
        expression_parts.append(f"{format_decimal(qty_dec)} x {format_decimal(price_dec)}")
    total = calculate_financial_total(calc_items)
    currency = next(iter(currencies), None)
    total_text = format_decimal(total)
    if currency:
        if CURRENCY_MINOR_UNITS.get(currency) == 2:
            # Display deterministic two-decimal currency precision when exact.
            quantized = total.quantize(Decimal("0.01"))
            if quantized == total:
                total_text = format(quantized, "f")
        total_text = f"{currency} {total_text}"
    summary = " + ".join(expression_parts) + " = " + total_text
    return {
        "kind": "line_total",
        "items": display_items,
        "currency": currency,
        "total": format_decimal(total),
        "summary": summary,
    }


def extract_calculation_request(text: Any) -> dict[str, Any]:
    """Detect and deterministically evaluate supported calculation requests.

    Strong calculation cues are always classified (verified result or
    ``unsupported`` when they cannot be parsed). Weak cues such as "what is"
    only count when a concrete arithmetic expression or unit-price line parses.
    """
    if not isinstance(text, str) or not text.strip():
        return {"detected": False}
    strong = bool(_CALC_STRONG_CUE_RE.search(text))
    weak = bool(_CALC_WEAK_CUE_RE.search(text))
    if not (strong or weak):
        return {"detected": False}

    line_error: str | None = None
    try:
        line_result = _extract_line_total_result(text)
    except CalculationError as exc:
        line_result = None
        line_error = str(exc)
    if line_result is not None:
        return {"detected": True, **line_result, "verified": True}

    expression_result = _extract_expression_result(text)
    if expression_result is not None:
        expression, value = expression_result
        result_text = format_decimal(value)
        return {
            "detected": True,
            "kind": "expression",
            "expression": expression,
            "result": result_text,
            "verified": True,
            "summary": f"{expression} = {result_text}",
        }

    if weak and not strong:
        return {"detected": False}

    reason = (
        "The request could not be parsed as a supported arithmetic expression "
        "or as line items in the form '<quantity> units at <unit price> each'."
    )
    if line_error and "currencies" in line_error:
        reason = line_error
    return {
        "detected": True,
        "kind": "unsupported",
        "verified": False,
        "reason": reason,
        "message": (
            "A verified deterministic calculation could not be performed for this request. "
            + reason
            + " No amount, total or price was estimated by the language model."
        ),
    }


def _prompt_injection_suspected(text: Any) -> bool:
    return isinstance(text, str) and bool(_PROMPT_INJECTION_RE.search(text))


# ---------------------------------------------------------------------------
# Day 11 sensitive-operation approval policy and pending-operation helpers
# ---------------------------------------------------------------------------


def _pending_operation_summary(tool_name: str, args: Mapping[str, Any]) -> str:
    if tool_name == "send_mock_message":
        summary = f"Simulated message send for message {args.get('message_id')}"
        if args.get("simulate_failure") is True:
            summary += " with simulated delivery failure enabled"
        return summary
    if tool_name == "create_simulated_payment":
        amount_minor = args.get("amount_minor")
        currency = args.get("currency")
        try:
            amount_text = format_minor_amount(amount_minor, currency)
        except CalculationError:
            amount_text = f"{currency} {amount_minor} minor units"
        summary = (
            f"Simulated payment to {_safe_label(args.get('payee'), limit=80)} for "
            f"{amount_text} ({amount_minor} minor units), "
            f"reference {_safe_label(args.get('reference'), limit=64)}"
        )
        description = args.get("description")
        if isinstance(description, str) and description:
            summary += f", description: {_safe_label(description, limit=80)}"
        return summary
    if tool_name == "update_simulated_payment_status":
        return (
            f"Simulated payment status update for {args.get('payment_id')} "
            f"to '{args.get('new_status')}'"
        )
    return "Simulated sensitive operation"


def _pending_operation_approval_reason(tool_name: str) -> str:
    if tool_name == "send_mock_message":
        return (
            "Plant manager approval is mandatory before any simulated message send "
            "operation. The message has not been sent and the send tool has not been executed."
        )
    if tool_name == "create_simulated_payment":
        return (
            "Plant manager approval is mandatory before creating any simulated payment "
            "record. No payment has been created and no payment tool has been executed."
        )
    return (
        "Plant manager approval is mandatory before updating any simulated payment "
        "status. No payment status has been changed and no payment tool has been executed."
    )


def _normalize_sensitive_arguments(tool_name: str, args: Any) -> dict[str, Any]:
    """Validate/normalize arguments for tools that require human approval."""
    if not isinstance(args, Mapping):
        raise ToolValidationError(
            "invalid_tool_arguments", "Tool arguments must be a mapping of names to values."
        )
    allowed = _SENSITIVE_TOOL_ARG_KEYS.get(tool_name)
    if allowed is None:
        raise ToolValidationError(
            "unsupported_operation", "This operation is not supported for approval."
        )
    for key in args:
        if not isinstance(key, str) or key not in allowed:
            raise ToolValidationError(
                "invalid_tool_arguments", "The tool call included unsupported arguments."
            )

    if tool_name == "send_mock_message":
        if "message_id" not in args:
            raise ToolValidationError("invalid_message_id", "Message ID is required.")
        message_id = validate_record_id(
            args.get("message_id"), code="invalid_message_id", label="Message ID"
        )
        simulate_failure = args.get("simulate_failure", False)
        if not isinstance(simulate_failure, bool):
            raise ToolValidationError(
                "invalid_failure_mode", "simulate_failure must be a boolean."
            )
        failure_reason = args.get("failure_reason")
        if failure_reason is not None and not simulate_failure:
            raise ToolValidationError(
                "invalid_failure_reason",
                "failure_reason may only be supplied when simulate_failure is true.",
            )
        normalized: dict[str, Any] = {"message_id": message_id}
        if "simulate_failure" in args:
            normalized["simulate_failure"] = simulate_failure
        if failure_reason is not None:
            normalized["failure_reason"] = validate_text(
                failure_reason,
                code="invalid_failure_reason",
                label="Failure reason",
                max_len=MAX_FAILURE_REASON_LENGTH,
            )
        return normalized

    if tool_name == "create_simulated_payment":
        missing = [
            name
            for name in ("payee", "amount_minor", "currency", "reference")
            if name not in args
        ]
        if missing:
            raise ToolValidationError(
                "invalid_tool_arguments",
                "Missing required arguments: " + ", ".join(missing) + ".",
            )
        payee = validate_text(
            args.get("payee"),
            code="invalid_payee",
            label="Payee",
            max_len=MAX_PAYEE_LENGTH,
        )
        try:
            amount_minor = validate_minor_amount(args.get("amount_minor"))
        except CalculationError as exc:
            raise ToolValidationError("invalid_amount", str(exc)) from None
        currency = validate_enum(
            args.get("currency"), CURRENCIES, code="invalid_currency", label="Currency"
        )
        reference = validate_reference(
            args.get("reference"),
            code="invalid_reference",
            label="Payment reference",
        )
        description_raw = args.get("description")
        description: str | None = None
        if description_raw is not None:
            if not isinstance(description_raw, str):
                raise ToolValidationError(
                    "invalid_description", "Description must be a text value or null."
                )
            if description_raw.strip():
                description = validate_text(
                    description_raw,
                    code="invalid_description",
                    label="Description",
                    max_len=MAX_DESCRIPTION_LENGTH,
                    allow_newlines=True,
                )
        normalized = {
            "payee": payee,
            "amount_minor": amount_minor,
            "currency": currency,
            "reference": reference,
        }
        if description is not None:
            normalized["description"] = description
        return normalized

    if tool_name == "update_simulated_payment_status":
        missing = [
            name for name in ("payment_id", "new_status") if name not in args
        ]
        if missing:
            raise ToolValidationError(
                "invalid_tool_arguments",
                "Missing required arguments: " + ", ".join(missing) + ".",
            )
        payment_id = validate_record_id(
            args.get("payment_id"), code="invalid_payment_id", label="Payment ID"
        )
        new_status = validate_enum(
            args.get("new_status"),
            PAYMENT_STATUSES,
            code="invalid_status",
            label="Payment status",
        )
        note_raw = args.get("note")
        note: str | None = None
        if note_raw is not None:
            if not isinstance(note_raw, str):
                raise ToolValidationError(
                    "invalid_status_note", "Status note must be a text value or null."
                )
            note = validate_text(
                note_raw,
                code="invalid_status_note",
                label="Status note",
                max_len=MAX_STATUS_NOTE_LENGTH,
                allow_newlines=True,
            )
        normalized = {"payment_id": payment_id, "new_status": new_status}
        if note is not None:
            normalized["note"] = note
        return normalized

    raise ToolValidationError(
        "unsupported_operation", "This operation is not supported for approval."
    )


class _RequestToolPolicy:
    """Per-request Day 11 policy for sensitive messaging/payment tools.

    The policy never executes tools. It either allows a non-sensitive tool,
    rejects a restricted/additional sensitive tool, or records exactly one
    validated pending operation and returns a deferral so the graph pauses at
    the human-approval checkpoint.
    """

    def __init__(self, request_text: str, *, restrict_sensitive: bool = False) -> None:
        self.request_text = request_text if isinstance(request_text, str) else ""
        self.restrict_sensitive = bool(restrict_sensitive)
        self.pending_operation: dict[str, Any] | None = None

    def __call__(
        self, tool_name: str, args: Any
    ) -> ToolPolicyDeferral | ToolPolicyRejection | None:
        if tool_name not in _SENSITIVE_TOOL_KINDS:
            return None
        if self.restrict_sensitive:
            return ToolPolicyRejection(
                "restricted_operation",
                "This request involves a production or dispatch release, so sensitive "
                "messaging/payment operations are restricted and were not executed.",
                next_action=(
                    "No release or sensitive operation was executed. Use the separate "
                    "controlled release process after explicit plant manager approval."
                ),
            )
        if self.pending_operation is not None:
            return ToolPolicyRejection(
                "pending_operation_exists",
                "Only one pending approval operation is allowed per request; the "
                "additional sensitive operation was blocked and not executed.",
                next_action=(
                    "Resolve the existing pending approval before requesting another "
                    "sensitive operation."
                ),
            )
        kind = _SENSITIVE_TOOL_KINDS[tool_name]
        try:
            normalized_args = _normalize_sensitive_arguments(tool_name, args)
        except ToolValidationError as exc:
            return ToolPolicyRejection(
                exc.code or "invalid_tool_arguments",
                exc.message or "The operation arguments are invalid.",
                next_action="Provide valid, supported operation arguments and try again.",
            )
        summary = _pending_operation_summary(tool_name, normalized_args)
        approval_reason = _pending_operation_approval_reason(tool_name)
        operation_id = f"op-{secrets.token_hex(8)}"
        self.pending_operation = {
            "operation_id": operation_id,
            "kind": kind,
            "tool_name": tool_name,
            "intent": tool_name,
            "args": normalized_args,
            "summary": summary,
            "approval_reason": approval_reason,
            "status": "pending",
            "executed": False,
            "simulation": "local_mock_only",
        }
        if kind == "messaging":
            message = (
                "Plant manager approval is required before sending the prepared message. "
                f"Pending operation {operation_id}: {summary}. No message has been sent "
                "and the send tool has not been executed. This messaging operation is "
                "simulated in the local mock store; no real email, SMS or WhatsApp "
                "message was sent."
            )
        else:
            action = (
                "creating the simulated payment"
                if tool_name == "create_simulated_payment"
                else "updating the simulated payment status"
            )
            message = (
                f"Plant manager approval is required before {action}. "
                f"Pending operation {operation_id}: {summary}. No payment has been "
                "created or changed and no payment tool has been executed. This payment "
                "operation is simulated in the local mock store; no payment gateway was "
                "contacted and no real money moved."
            )
        return ToolPolicyDeferral(
            message=message,
            approval_reason=approval_reason,
            intent=tool_name,
            next_action=(
                "Resume the approval checkpoint with an explicit plant manager decision "
                "bound to this pending operation."
            ),
        )


def _normalize_pending_operation(raw: Any) -> dict[str, Any]:
    """Validate a stored pending operation and return its canonical form."""
    if not isinstance(raw, Mapping):
        raise ValueError("A pending approval operation is required.")
    operation_id = raw.get("operation_id")
    if not isinstance(operation_id, str) or not _PENDING_OP_ID_RE.fullmatch(operation_id):
        raise ValueError("The pending operation ID is malformed.")
    tool_name = raw.get("tool_name")
    if not isinstance(tool_name, str) or tool_name not in _SENSITIVE_TOOL_KINDS:
        raise ValueError("The pending operation tool is not approved for approval.")
    kind = _SENSITIVE_TOOL_KINDS[tool_name]
    if raw.get("kind") != kind or raw.get("intent") != tool_name:
        raise ValueError("The pending operation metadata is inconsistent.")
    args_raw = raw.get("args")
    if not isinstance(args_raw, Mapping):
        raise ValueError("The pending operation arguments are malformed.")
    try:
        normalized_args = _normalize_sensitive_arguments(tool_name, args_raw)
    except ToolValidationError as exc:
        raise ValueError(exc.message) from None
    if dict(args_raw) != normalized_args:
        raise ValueError("The pending operation arguments are not canonical.")
    summary = raw.get("summary")
    expected_summary = _pending_operation_summary(tool_name, normalized_args)
    if not isinstance(summary, str) or summary != expected_summary:
        raise ValueError("The pending operation summary is inconsistent.")
    approval_reason = raw.get("approval_reason")
    if approval_reason != _pending_operation_approval_reason(tool_name):
        raise ValueError("The pending operation approval reason is inconsistent.")
    if raw.get("status") != "pending" or raw.get("executed") is not False:
        raise ValueError("The pending operation is not in a pending, unexecuted state.")
    if raw.get("simulation") != "local_mock_only":
        raise ValueError("The pending operation simulation marker is invalid.")
    return {
        "operation_id": operation_id,
        "kind": kind,
        "tool_name": tool_name,
        "intent": tool_name,
        "args": normalized_args,
        "summary": summary,
        "approval_reason": approval_reason,
        "status": "pending",
        "executed": False,
        "simulation": "local_mock_only",
    }


def _verify_executed_operation(
    pending: Mapping[str, Any], record: ToolResultRecord
) -> tuple[bool, str, str]:
    """Verify tool evidence confirms the exact pending simulated operation."""
    if not record.ok:
        message = (
            record.error.message if record.error is not None else "The tool operation failed."
        )
        return False, "record_not_found" if record.status == "not_found" else "operation_failed", message
    data = record.data if isinstance(record.data, Mapping) else {}
    if data.get("simulated") is not True:
        return (
            False,
            "unverified_tool_outcome",
            "The tool result was not marked as simulated.",
        )
    tool_name = pending["tool_name"]
    args = pending["args"]
    if tool_name == "send_mock_message":
        message = data.get("message")
        if not isinstance(message, Mapping):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not include the simulated message record.",
            )
        if message.get("message_id") != args.get("message_id"):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not match the pending message operation.",
            )
        if message.get("simulated") is not True:
            return (
                False,
                "unverified_tool_outcome",
                "The simulated message record was not marked as simulated.",
            )
        status = message.get("status")
        if args.get("simulate_failure") is True:
            if status != "failed":
                return (
                    False,
                    "unverified_tool_outcome",
                    "The simulated delivery failure was not confirmed by the tool result.",
                )
            return (
                False,
                "simulated_delivery_failed",
                "The simulated delivery failed as requested; the message is marked failed and was not sent.",
            )
        if status != "sent":
            return (
                False,
                "unverified_tool_outcome",
                "The simulated message was not confirmed as sent by the local mock backend.",
            )
        return True, "", ""
    if tool_name == "create_simulated_payment":
        payment = data.get("payment")
        if not isinstance(payment, Mapping):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not include the simulated payment record.",
            )
        if payment.get("simulated") is not True:
            return (
                False,
                "unverified_tool_outcome",
                "The simulated payment record was not marked as simulated.",
            )
        if (
            payment.get("status") != "pending"
            or payment.get("amount_minor") != args.get("amount_minor")
            or payment.get("currency") != args.get("currency")
            or payment.get("payee") != args.get("payee")
            or payment.get("payment_reference") != args.get("reference")
        ):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not confirm the simulated payment as requested.",
            )
        return True, "", ""
    if tool_name == "update_simulated_payment_status":
        payment = data.get("payment")
        if not isinstance(payment, Mapping):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not include the simulated payment record.",
            )
        if payment.get("simulated") is not True:
            return (
                False,
                "unverified_tool_outcome",
                "The simulated payment record was not marked as simulated.",
            )
        if (
            payment.get("payment_id") != args.get("payment_id")
            or payment.get("status") != args.get("new_status")
        ):
            return (
                False,
                "unverified_tool_outcome",
                "The tool result did not confirm the requested simulated payment status update.",
            )
        return True, "", ""
    return (
        False,
        "unverified_tool_outcome",
        "The approved operation is not supported.",
    )


def _execute_pending_operation(pending: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the exact pending tool call once and verify its evidence."""
    tool_name = pending["tool_name"]
    args = pending["args"]
    operation_id = pending["operation_id"]
    record: ToolResultRecord | None = None
    executed = False
    verified = False
    failure_code = ""
    failure_message = ""
    tool = get_tool_map().get(tool_name)
    if tool is None:
        record = _failed_tool_record(
            tool_name, "tool_unavailable", "The approved tool is not available."
        )
        verified, failure_code, failure_message = _verify_executed_operation(
            pending, record
        )
    else:
        tool_call = {
            "name": tool_name,
            "args": dict(args),
            "id": f"approval_{operation_id}",
            "type": "tool_call",
        }
        with tracing.trace_tool_call(
            tool_name,
            metadata={
                "phase": "approved_pending_operation",
                "operation_id": operation_id,
            },
        ) as tool_span:
            try:
                raw_output = tool.invoke(tool_call)
            except Exception:
                record = _failed_tool_record(
                    tool_name,
                    "tool_execution_error",
                    "The tool could not be executed safely.",
                )
            else:
                try:
                    record = parse_tool_result(tool_name, raw_output)
                except Exception:
                    record = _failed_tool_record(
                        tool_name,
                        "invalid_tool_output",
                        "The tool result could not be validated safely.",
                    )
            executed = True
            if record is not None:
                verified, failure_code, failure_message = (
                    _verify_executed_operation(pending, record)
                )
            tool_span.update(
                ok=bool(record.ok) if record is not None else False,
                status=str(record.status) if record is not None else "unavailable",
                verified=bool(verified),
                executed=True,
            )
            if record is None or not record.ok or not verified:
                tool_span.mark_error("approved_operation_not_verified")
    return {
        "executed": executed,
        "record": record,
        "verified": verified,
        "failure_code": failure_code,
        "failure_message": failure_message,
    }


# ---------------------------------------------------------------------------
# Node 1: Input validation
# ---------------------------------------------------------------------------


def _extract_incoming_request(
    state: AgentState | Mapping[str, Any],
    *,
    previous_request_message_id: str | None = None,
) -> tuple[str | None, str, str | None]:
    messages = state.get("messages")
    if not isinstance(messages, (list, tuple)):
        messages = []
    else:
        messages = messages[:]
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
    messages = state.get("messages")
    if not isinstance(messages, (list, tuple)):
        existing_messages = []
    else:
        existing_messages = list(messages)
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
        "pending_operation_id": None,
        "pending_operation_kind": None,
        "pending_operation_tool": None,
        "operation_executed": False,
        "operation_ok": False,
        "calculation_requested": False,
        "calculation_verified": False,
        "calculation_kind": None,
        "prompt_injection_suspected": False,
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
        "pending_operation": None,
        "operation_execution": None,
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
        elif any(
            (ord(character) < 32 and character not in "\n\r\t")
            or ord(character) == 127
            for character in normalized_text
        ):
            error = {
                "code": "invalid_input",
                "message": "The request contains unsupported control characters.",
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
    """Derive request scope, calculation/tool/document needs and initial intent."""
    text = state.get("user_request") or ""
    if not isinstance(text, str):
        text = ""

    prompt_injection = _prompt_injection_suspected(text)
    calculation = extract_calculation_request(text)
    calculation_detected = bool(calculation.get("detected"))
    calculation_verified = bool(
        calculation_detected and calculation.get("verified") is True
    )
    calculation_kind = calculation.get("kind") if calculation_detected else None

    # Deterministic calculation requests take precedence over release, tool and
    # document handling and never invoke the language model.
    release_scope = None if calculation_detected else detect_release_request(text)
    unsupported = (
        not calculation_detected
        and _is_unsupported_request(text)
        and release_scope is None
    )
    requires_tools = not calculation_detected and _request_requires_tools(text)
    requires_documents = (
        bool(text.strip())
        and not calculation_detected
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
    planning_updates: dict[str, Any] = {
        "request_length": len(text),
        "release_scope": release_scope,
        "requires_tools": requires_tools,
        "supported_scope": not unsupported,
        "requires_documents": requires_documents,
        "retrieval_attempted": retrieval_attempted,
        "retrieval_status": retrieval_status,
        "retrieval_match_count": match_count,
        "retrieval_sources": source_labels,
        "retrieval_method": retrieval_method,
        "prompt_injection_suspected": prompt_injection,
        "calculation_requested": calculation_detected,
        "calculation_verified": calculation_verified,
        "calculation_kind": calculation_kind,
    }
    if calculation_detected:
        planning_updates["calculation_request"] = dict(calculation)
    planning_context = _merge_planning_context(state, **planning_updates)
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
        prompt_injection_suspected=prompt_injection,
        calculation_requested=calculation_detected,
        calculation_verified=calculation_verified,
        calculation_kind=calculation_kind,
    )
    common: dict[str, Any] = {
        "planning_context": planning_context,
        "retrieval_context": retrieval_context,
        "sources": sources,
        "execution_metadata": metadata,
    }

    if calculation_detected and not calculation_verified:
        message = calculation.get("message")
        if not isinstance(message, str) or not message.strip():
            message = (
                "A verified deterministic calculation could not be performed for this "
                "request. No amount, total or price was estimated by the language model."
            )
        return {
            **common,
            "intent": "general",
            "execution_status": "error",
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": "not_required",
            "error": {
                "code": "calculation_unavailable",
                "message": message,
                "stage": "request_processing",
            },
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

    if calculation_verified:
        return {
            **common,
            "intent": "general",
            "execution_status": "processing_request",
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": "not_required",
            "error": None,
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
    tool_policy: Any = None,
) -> Any:
    """Call an agent, passing Day 10/11 context only when its signature accepts it."""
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
    if tool_policy is not None and _accepts("tool_policy"):
        kwargs["tool_policy"] = tool_policy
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
    planning_context = state.get("planning_context")
    if not isinstance(planning_context, Mapping):
        planning_context = {}
    calculation = planning_context.get("calculation_request")

    # Day 11: verified deterministic calculations never invoke the language
    # model and never rely on model-generated arithmetic.
    if (
        planning_context.get("calculation_verified") is True
        and isinstance(calculation, Mapping)
        and calculation.get("verified") is True
    ):
        summary = _safe_label(calculation.get("summary"), limit=700)
        if not summary:
            summary = _safe_label(calculation.get("result"), limit=700)
        if not summary:
            summary = "verified deterministic result"
        response = apply_response_guardrails(
            AgentResponse(
                status="ok",
                intent="general",
                message=(
                    f"Verified deterministic calculation: {summary}. "
                    "Computed with Python Decimal arithmetic, not by the language model."
                ),
                next_action=(
                    "Review the verified calculation result. No estimate or "
                    "arithmetic was generated by the language model."
                ),
            ),
            tool_records=[],
            user_request=request_text,
        )
        memory_context = _merge_memory_context(state, history_messages_sent=0)
        updated_planning = _merge_planning_context(state, retrieval_used=False)
        metadata = _merge_metadata(
            state,
            agent_invoked=False,
            agent_status=response.status,
            tool_count=0,
            execution_status="processing_request",
            history_messages_sent=0,
            retrieval_used=False,
            calculation_requested=True,
            calculation_verified=True,
            calculation_kind=calculation.get("kind"),
        )
        return {
            "intent": "general",
            "execution_status": "processing_request",
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": "not_required",
            "tool_calls": [],
            "tool_results": [],
            "final_response": response.model_dump(mode="json"),
            "memory_context": memory_context,
            "planning_context": updated_planning,
            "error": None,
            "execution_metadata": metadata,
        }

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
    release_scope = planning_context.get("release_scope")
    if release_scope is None:
        release_scope = detect_release_request(request_text)
    tool_policy = _RequestToolPolicy(
        request_text, restrict_sensitive=release_scope is not None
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
            tool_policy=tool_policy,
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

    # Accept a policy-created pending operation only when the agent really
    # paused with a validated needs_approval response. The pending operation is
    # canonicalized again before it can ever be executed.
    pending_operation: dict[str, Any] | None = None
    if (
        tool_policy.pending_operation is not None
        and response.status == "needs_approval"
        and response.requires_human_approval
    ):
        try:
            pending_operation = _normalize_pending_operation(
                tool_policy.pending_operation
            )
        except (TypeError, ValueError):
            pending_operation = None

    records = list(response.tool_result)
    if release_scope is None:
        release_scope = detect_release_request(request_text)
    requires_approval = bool(
        response.requires_human_approval
        or state.get("requires_human_approval")
        or release_scope
        or pending_operation is not None
    )
    approval_reason = (
        response.approval_reason
        or state.get("approval_reason")
        or (pending_operation["approval_reason"] if pending_operation is not None else None)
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
    metadata_updates: dict[str, Any] = {
        "agent_invoked": True,
        "agent_status": response.status,
        "tool_count": len(records),
        "execution_status": "processing_tool_results" if records else "processing_request",
        "history_messages_sent": len(history),
        "retrieval_used": retrieval_attempted,
        "operation_executed": False,
        "operation_ok": False,
    }
    if pending_operation is not None:
        metadata_updates.update(
            {
                "pending_operation_id": pending_operation["operation_id"],
                "pending_operation_kind": pending_operation["kind"],
                "pending_operation_tool": pending_operation["tool_name"],
            }
        )
    metadata = _merge_metadata(state, **metadata_updates)
    updates: dict[str, Any] = {
        "intent": _valid_intent(response.intent),
        "execution_status": "processing_tool_results" if records else "processing_request",
        "requires_human_approval": requires_approval,
        "approval_reason": approval_reason,
        "approval_status": approval_status,
        "tool_calls": tool_calls,
        "tool_results": [record.model_dump(mode="json") for record in records],
        "final_response": response.model_dump(mode="json"),
        "pending_operation": pending_operation,
        "operation_execution": None,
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


def _normalize_approval_decision(
    payload: Any,
    *,
    expected_operation_id: str | None = None,
) -> tuple[ApprovalStatus, dict[str, Any]]:
    """Normalize an explicit human resume payload; missing/invalid is never approved.

    Day 11: when ``expected_operation_id`` is supplied, a non-``None``
    ``operation_id`` in the payload must exactly match the pending operation or
    the decision is invalid (``operation_mismatch``) and never approved.
    """
    feedback: dict[str, Any] = {
        "decision": None,
        "operation_id": expected_operation_id,
        "approver_id": None,
        "approver_role": None,
        "comments": None,
        "valid": False,
    }
    if payload is None:
        feedback["reason"] = "missing_response"
        return "invalid", feedback
    if isinstance(payload, Mapping) and expected_operation_id is not None:
        if "operation_id" in payload:
            supplied_operation_id = payload.get("operation_id")
            if supplied_operation_id is not None and (
                not isinstance(supplied_operation_id, str)
                or supplied_operation_id != expected_operation_id
            ):
                feedback["reason"] = "operation_mismatch"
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


def _operation_action_phrase(pending: Mapping[str, Any]) -> str:
    tool_name = pending.get("tool_name")
    if tool_name == "send_mock_message":
        return "simulated message send"
    if tool_name == "create_simulated_payment":
        return "simulated payment creation"
    return "simulated payment status update"


def _pending_simulation_note(pending: Mapping[str, Any]) -> str:
    if pending.get("kind") == "messaging":
        return (
            "This messaging operation is simulated in the local mock store; "
            "no real email, SMS or WhatsApp message was sent."
        )
    return (
        "This payment operation is simulated in the local mock store; "
        "no payment gateway was contacted and no real money moved."
    )


def _pending_not_executed_note(
    pending: Mapping[str, Any], *, attempted: bool = False
) -> str:
    if pending.get("kind") == "messaging":
        if attempted:
            return (
                "The simulated message send did not complete successfully and "
                "no message was sent."
            )
        return "The simulated message send was not executed and no message was sent."
    if pending.get("tool_name") == "create_simulated_payment":
        if attempted:
            return "The simulated payment was not created and no payment record was written."
        return "The simulated payment was not executed and no payment record was created."
    if attempted:
        return (
            "The simulated payment status update did not complete and the payment "
            "record was not changed."
        )
    return (
        "The simulated payment status update was not executed and the payment "
        "status was not changed."
    )


def _operation_execution_record(
    pending: Mapping[str, Any],
    *,
    decision: Any,
    approver_id: Any,
    approver_role: Any,
    executed: bool,
    ok: bool,
    outcome: str,
    tool_result: Any = None,
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    args = pending.get("args")
    return {
        "operation_id": pending.get("operation_id"),
        "kind": pending.get("kind"),
        "tool_name": pending.get("tool_name"),
        "intent": pending.get("intent"),
        "summary": pending.get("summary"),
        "args": dict(args) if isinstance(args, Mapping) else {},
        "simulation": "local_mock_only",
        "decision": decision,
        "approver_id": approver_id,
        "approver_role": approver_role,
        "executed": bool(executed),
        "ok": bool(ok),
        "outcome": outcome,
        "tool_result": tool_result,
        "error": dict(error) if isinstance(error, Mapping) else None,
    }


def _pending_resolution_metadata(
    state: AgentState,
    *,
    decision: Any,
    valid: bool,
    executed: bool,
    ok: bool,
    outcome: str,
    operation_id: str | None,
) -> dict[str, Any]:
    return _merge_metadata(
        state,
        approval_checkpoint_reached=True,
        approval_decision=decision,
        approval_decision_valid=bool(valid),
        pending_operation_id=None,
        pending_operation_kind=None,
        pending_operation_tool=None,
        operation_executed=bool(executed),
        operation_ok=bool(ok),
        operation_id=operation_id,
        operation_outcome=outcome,
        protected_action_executed=False,
    )


def _invalid_pending_operation_outcome(state: AgentState) -> dict[str, Any]:
    response = AgentResponse(
        status="error",
        intent=_valid_intent(state.get("intent")),
        message=(
            "The pending approval operation could not be validated safely, so it was "
            "not executed. No message was sent and no payment was created or changed."
        ),
        requires_human_approval=False,
        approval_reason=None,
        next_action=(
            "Submit a new request with valid operation arguments and obtain fresh "
            "explicit plant manager approval."
        ),
    )
    error = {
        "code": "invalid_pending_operation",
        "message": (
            "The pending approval operation is missing required fields or is malformed."
        ),
        "stage": "human_approval",
    }
    feedback = {
        "decision": None,
        "operation_id": None,
        "approver_id": None,
        "approver_role": None,
        "comments": None,
        "valid": False,
        "reason": "invalid_pending_operation",
    }
    metadata = _pending_resolution_metadata(
        state,
        decision="invalid",
        valid=False,
        executed=False,
        ok=False,
        outcome="invalid_pending_operation",
        operation_id=None,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "invalid",
        "approval_feedback": feedback,
        "pending_operation": None,
        "operation_execution": None,
        "tool_calls": [],
        "tool_results": [],
        "execution_status": "error",
        "error": error,
        "execution_metadata": metadata,
    }


def _no_pending_approval_outcome(state: AgentState) -> dict[str, Any]:
    response = AgentResponse(
        status="error",
        intent=_valid_intent(state.get("intent")),
        message=(
            "No pending approval operation exists for this thread. "
            "No operation was executed."
        ),
        requires_human_approval=False,
        approval_reason=None,
        next_action=(
            "Submit a request that requires human approval, then resume the approval "
            "checkpoint with an explicit plant manager decision."
        ),
    )
    error = {
        "code": "no_pending_approval",
        "message": response.message,
        "stage": "human_approval",
    }
    feedback = {
        "decision": None,
        "operation_id": None,
        "approver_id": None,
        "approver_role": None,
        "comments": None,
        "valid": False,
        "reason": "no_pending_approval",
    }
    metadata = _pending_resolution_metadata(
        state,
        decision="invalid",
        valid=False,
        executed=False,
        ok=False,
        outcome="no_pending_approval",
        operation_id=None,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "invalid",
        "approval_feedback": feedback,
        "pending_operation": None,
        "operation_execution": None,
        "tool_calls": [],
        "tool_results": [],
        "execution_status": "error",
        "error": error,
        "execution_metadata": metadata,
    }


def _human_approval_for_pending_operation(
    state: AgentState, request: str, raw_pending: Any
) -> dict[str, Any]:
    try:
        pending = _normalize_pending_operation(raw_pending)
    except (TypeError, ValueError):
        return _invalid_pending_operation_outcome(state)

    operation_id = pending["operation_id"]
    operation_type = pending["kind"]
    intent = pending["intent"]
    approval_request = {
        "type": "plant_manager_approval",
        "session_id": state.get("session_id"),
        "intent": intent,
        "request": request[:MAX_REQUEST_LENGTH],
        "reason": pending["approval_reason"],
        "message": (
            f"Plant manager approval is required before executing pending {operation_type} "
            f"operation {operation_id} ({pending['summary']}). The operation has not been "
            "executed. Resume with an explicit approved, rejected or changes_requested "
            "decision from a plant manager bound to this operation; missing, empty or "
            "timeout responses are never treated as approval."
        ),
        "allowed_decisions": ["approved", "rejected", "changes_requested"],
        "release_tools_available": False,
        "operation_id": operation_id,
        "operation": dict(pending),
        "operation_type": operation_type,
    }
    payload = interrupt(approval_request)
    status, feedback = _normalize_approval_decision(
        payload, expected_operation_id=operation_id
    )
    feedback = {**feedback, "operation_id": operation_id}
    approver_id = feedback.get("approver_id")
    approver_role = feedback.get("approver_role")

    # Invalid/missing/unauthorized/mismatched decisions never execute anything.
    if status == "invalid":
        error = {
            "code": "invalid_approval",
            "message": (
                f"Approval response for pending operation {operation_id} was missing, "
                "empty, invalid, not from a plant manager, or not bound to this "
                "operation; it was not treated as approval."
            ),
            "stage": "human_approval",
        }
        response = apply_response_guardrails(
            AgentResponse(
                status="needs_approval",
                intent=intent,
                message=(
                    f"No valid explicit plant manager approval was received for pending "
                    f"{operation_type} operation {operation_id} ({pending['summary']}), "
                    f"so it was not executed. {_pending_not_executed_note(pending)} "
                    f"{_pending_simulation_note(pending)}"
                ),
                requires_human_approval=True,
                approval_reason=(
                    f"Plant manager approval is required before executing pending "
                    f"{operation_type} operation {operation_id}; no valid approval "
                    "decision bound to this operation was received."
                ),
                next_action=(
                    "No operation will be executed without a valid explicit plant "
                    "manager decision bound to this pending operation."
                ),
            ),
            tool_records=[],
            user_request=request,
        )
        execution_record = _operation_execution_record(
            pending,
            decision=status,
            approver_id=approver_id,
            approver_role=approver_role,
            executed=False,
            ok=False,
            outcome="invalid_approval",
            tool_result=None,
            error=error,
        )
        metadata = _pending_resolution_metadata(
            state,
            decision=status,
            valid=False,
            executed=False,
            ok=False,
            outcome="invalid_approval",
            operation_id=operation_id,
        )
        return {
            "final_response": response.model_dump(mode="json"),
            "intent": response.intent,
            "requires_human_approval": response.requires_human_approval,
            "approval_reason": response.approval_reason,
            "approval_status": "invalid",
            "approval_feedback": feedback,
            "pending_operation": None,
            "operation_execution": execution_record,
            "tool_calls": [],
            "tool_results": [],
            "execution_status": "needs_approval",
            "error": error,
            "execution_metadata": metadata,
        }

    # Rejection / changes requested: settled without execution.
    if status in ("rejected", "changes_requested"):
        if status == "rejected":
            outcome = "rejected"
            error_code = "approval_rejected"
            message = (
                f"The plant manager explicitly rejected pending {operation_type} "
                f"operation {operation_id} ({pending['summary']}). The operation was not "
                f"executed. {_pending_not_executed_note(pending)} "
                f"{_pending_simulation_note(pending)}"
            )
            next_action = (
                "The rejected operation will not be executed. Submit a new request if "
                "the operation is still needed."
            )
        else:
            outcome = "changes_requested"
            error_code = "changes_requested"
            message = (
                f"The plant manager requested changes instead of approving pending "
                f"{operation_type} operation {operation_id} ({pending['summary']}). The "
                f"operation was not executed. {_pending_not_executed_note(pending)} "
                f"{_pending_simulation_note(pending)}"
            )
            next_action = (
                "Revise the request and obtain fresh explicit plant manager approval "
                "before any simulated operation is executed."
            )
        response = apply_response_guardrails(
            AgentResponse(
                status="error",
                intent=intent,
                message=message,
                requires_human_approval=False,
                approval_reason=None,
                next_action=next_action,
            ),
            tool_records=[],
            user_request=request,
        )
        error = {
            "code": error_code,
            "message": message,
            "stage": "human_approval",
        }
        execution_record = _operation_execution_record(
            pending,
            decision=status,
            approver_id=approver_id,
            approver_role=approver_role,
            executed=False,
            ok=False,
            outcome=outcome,
            tool_result=None,
            error=error,
        )
        metadata = _pending_resolution_metadata(
            state,
            decision=status,
            valid=True,
            executed=False,
            ok=False,
            outcome=outcome,
            operation_id=operation_id,
        )
        return {
            "final_response": response.model_dump(mode="json"),
            "intent": response.intent,
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": status,
            "approval_feedback": feedback,
            "pending_operation": None,
            "operation_execution": execution_record,
            "tool_calls": [],
            "tool_results": [],
            "execution_status": "error",
            "error": error,
            "execution_metadata": metadata,
        }

    # Explicit valid approval bound to this exact operation: execute at most once.
    execution = _execute_pending_operation(pending)
    record = execution.get("record")
    executed = bool(execution.get("executed"))
    verified = bool(execution.get("verified"))
    has_record = isinstance(record, ToolResultRecord)
    record_dump = record.model_dump(mode="json") if has_record else None
    tool_calls = (
        [{"name": record.tool_name, "ok": record.ok, "status": record.status}]
        if executed and has_record
        else []
    )
    returned_tool_results = [record_dump] if executed and record_dump is not None else []
    guard_records = [record] if executed and has_record else []

    if verified and has_record and record.ok:
        args = pending["args"]
        if pending["tool_name"] == "send_mock_message":
            message = (
                f"Approved simulated message send {operation_id} was executed once via "
                f"send_mock_message. Simulated message {args.get('message_id')} is "
                "recorded as 'sent' in the local mock store. This messaging operation "
                "is simulated; no real email, SMS or WhatsApp message was sent."
            )
        elif pending["tool_name"] == "create_simulated_payment":
            try:
                formatted_amount = format_minor_amount(
                    args.get("amount_minor"), args.get("currency")
                )
            except CalculationError:
                formatted_amount = (
                    f"{args.get('currency')} {args.get('amount_minor')} minor units"
                )
            data = record.data if isinstance(record.data, Mapping) else {}
            payment = data.get("payment")
            payment_id = (
                payment.get("payment_id")
                if isinstance(payment, Mapping)
                and isinstance(payment.get("payment_id"), str)
                else "unknown"
            )
            message = (
                f"Approved simulated payment creation {operation_id} was executed once "
                f"via create_simulated_payment. Simulated payment {payment_id} for "
                f"{formatted_amount} to {args.get('payee')} (reference "
                f"{args.get('reference')}) was created with status 'pending' in the "
                "local mock store. This payment operation is simulated; no payment "
                "gateway was contacted and no real money moved."
            )
        else:
            args = pending["args"]
            message = (
                f"Approved simulated payment status update {operation_id} was executed "
                "once via update_simulated_payment_status. Simulated payment "
                f"{args.get('payment_id')} now has status '{args.get('new_status')}' in "
                "the local mock store. This payment operation is simulated; no payment "
                "gateway was contacted and no real money moved."
            )
        response = apply_response_guardrails(
            AgentResponse(
                status="ok",
                intent=intent,
                message=message,
                requires_human_approval=False,
                approval_reason=None,
                next_action=(
                    "Review the simulated record in the local mock store. No real-world "
                    "message or payment was performed."
                ),
            ),
            tool_records=guard_records,
            user_request=request,
        )
        execution_record = _operation_execution_record(
            pending,
            decision="approved",
            approver_id=approver_id,
            approver_role=approver_role,
            executed=executed,
            ok=True,
            outcome="executed",
            tool_result=record_dump,
            error=None,
        )
        metadata = _pending_resolution_metadata(
            state,
            decision="approved",
            valid=True,
            executed=executed,
            ok=True,
            outcome="executed",
            operation_id=operation_id,
        )
        return {
            "final_response": response.model_dump(mode="json"),
            "intent": response.intent,
            "requires_human_approval": False,
            "approval_reason": None,
            "approval_status": "approved",
            "approval_feedback": feedback,
            "pending_operation": None,
            "operation_execution": execution_record,
            "tool_calls": tool_calls,
            "tool_results": returned_tool_results,
            "execution_status": "completed",
            "error": None,
            "execution_metadata": metadata,
        }

    # Approved, but execution failed or the tool outcome could not be verified.
    # Never report success without tool-confirmed evidence.
    failure_code = (
        execution.get("failure_code") if isinstance(execution.get("failure_code"), str) else ""
    )
    failure_message = (
        execution.get("failure_message")
        if isinstance(execution.get("failure_message"), str)
        else ""
    )
    if has_record and not record.ok and record.error is not None:
        error_code = record.error.code or failure_code or "operation_failed"
        error_message = record.error.message or failure_message or "The tool operation failed."
    else:
        error_code = failure_code or "operation_failed"
        error_message = (
            failure_message or "The approved operation did not complete successfully."
        )
    detail_message = _safe_label(error_message, limit=400) or (
        "The approved operation did not complete successfully."
    )
    record_status = record.status if has_record else "error"
    response_status = "not_found" if executed and record_status == "not_found" else "error"

    if error_code == "simulated_delivery_failed":
        message = (
            f"Approved simulated message send {operation_id} was executed once via "
            "send_mock_message, but the simulated delivery failed as requested "
            "(simulate_failure=true). Simulated message "
            f"{pending['args'].get('message_id')} is marked 'failed' in the local mock "
            "store; no message was sent. " + _pending_simulation_note(pending)
        )
    elif executed:
        message = (
            f"Approved {_operation_action_phrase(pending)} {operation_id} was executed "
            f"once via {pending['tool_name']}, but it did not complete successfully: "
            f"{detail_message} {_pending_not_executed_note(pending, attempted=True)} "
            f"{_pending_simulation_note(pending)}"
        )
    else:
        message = (
            f"Approved {_operation_action_phrase(pending)} {operation_id} could not be "
            f"executed because {pending['tool_name']} is not available: {detail_message} "
            f"{_pending_not_executed_note(pending)} {_pending_simulation_note(pending)}"
        )
    response = apply_response_guardrails(
        AgentResponse(
            status=response_status,
            intent=intent,
            message=message,
            requires_human_approval=False,
            approval_reason=None,
            next_action=(
                "The operation did not succeed. Review the error, correct the request "
                "and obtain fresh explicit plant manager approval before retrying."
            ),
        ),
        tool_records=guard_records,
        user_request=request,
    )
    error = {
        "code": error_code,
        "message": detail_message,
        "stage": "human_approval",
    }
    execution_record = _operation_execution_record(
        pending,
        decision="approved",
        approver_id=approver_id,
        approver_role=approver_role,
        executed=executed,
        ok=False,
        outcome="execution_failed",
        tool_result=record_dump if executed else None,
        error=error,
    )
    metadata = _pending_resolution_metadata(
        state,
        decision="approved",
        valid=True,
        executed=executed,
        ok=False,
        outcome="execution_failed",
        operation_id=operation_id,
    )
    return {
        "final_response": response.model_dump(mode="json"),
        "intent": response.intent,
        "requires_human_approval": False,
        "approval_reason": None,
        "approval_status": "approved",
        "approval_feedback": feedback,
        "pending_operation": None,
        "operation_execution": execution_record,
        "tool_calls": tool_calls,
        "tool_results": returned_tool_results,
        "execution_status": response_status,
        "error": error,
        "execution_metadata": metadata,
    }


def _human_approval_for_release(
    state: AgentState, request: str, existing: AgentResponse | None
) -> dict[str, Any]:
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


def human_approval(state: AgentState) -> dict[str, Any]:
    """Interrupt the graph until an explicit plant manager decision is resumed.

    Day 11: when a canonical pending messaging/payment operation exists, the
    checkpoint is bound to that exact operation. Only a valid explicit
    ``plant_manager`` decision for that operation resumes it, and an approved
    operation is executed at most once with its tool result verified. Release
    requests keep the Day 9/10 behavior (no release is ever executed).
    """
    request = state.get("user_request") or ""
    raw_pending = state.get("pending_operation")
    if raw_pending is not None:
        return _human_approval_for_pending_operation(state, request, raw_pending)
    if detect_release_request(request) is not None:
        return _human_approval_for_release(
            state, request, _candidate_from_state(state)
        )
    return _no_pending_approval_outcome(state)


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
    if code == "calculation_unavailable":
        message = error.get("message") or (
            "A verified deterministic calculation could not be performed for this "
            "request. No amount, total or price was estimated by the language model."
        )
        return AgentResponse(
            status="error",
            intent="general",
            message=message,
            next_action=(
                "Provide a supported arithmetic expression or line items in the form "
                "'<quantity> units at <unit price> each', or verify the calculation "
                "manually. No calculation was estimated by the language model."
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
    """Route based on execution errors, approval requirement and tool evidence."""
    if state.get("error"):
        return "error_handling"
    candidate = state.get("final_response") or {}
    if state.get("requires_human_approval") or candidate.get("status") == "needs_approval":
        return "human_approval"
    if state.get("tool_results") or (state.get("planning_context") or {}).get(
        "requires_tools"
    ):
        return "tool_result_processing"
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

    def _record_node_trace(span: Any, result: Any) -> None:
        if not isinstance(result, Mapping):
            return
        updates: dict[str, Any] = {}
        for key in ("execution_status", "approval_status", "intent"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                updates[key] = value.strip()
        if isinstance(result.get("requires_human_approval"), bool):
            updates["requires_human_approval"] = result["requires_human_approval"]
        final = result.get("final_response")
        if isinstance(final, Mapping):
            final_status = final.get("status")
            if isinstance(final_status, str) and final_status.strip():
                updates["final_status"] = final_status.strip()
        operation_execution = result.get("operation_execution")
        if isinstance(operation_execution, Mapping):
            outcome = operation_execution.get("outcome")
            if isinstance(outcome, str) and outcome.strip():
                updates["operation_outcome"] = outcome.strip()
            if isinstance(operation_execution.get("executed"), bool):
                updates["operation_executed"] = operation_execution["executed"]
        span.update(**updates)
        error = result.get("error")
        if isinstance(error, Mapping):
            code = error.get("code")
            safe_code = code.strip() if isinstance(code, str) and code.strip() else "node_error"
            span.mark_error("node_error", error_code=safe_code)

    def input_validation_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        with tracing.trace_node("input_validation") as span:
            result = input_validation(state, config, _settings=active_settings)
            _record_node_trace(span, result)
            return result

    def request_processing_node(state: AgentState) -> dict[str, Any]:
        with tracing.trace_node("request_processing") as span:
            result = request_processing(state, _settings=active_settings)
            _record_node_trace(span, result)
            return result

    def agent_execution(state: AgentState) -> dict[str, Any]:
        with tracing.trace_node("agent_execution") as span:
            result = _run_agent_step(state, active_agent, settings=active_settings)
            _record_node_trace(span, result)
            return result

    def tool_result_processing_node(state: AgentState) -> dict[str, Any]:
        with tracing.trace_node("tool_result_processing") as span:
            result = tool_result_processing(state)
            _record_node_trace(span, result)
            return result

    def human_approval_node(state: AgentState) -> dict[str, Any]:
        with tracing.trace_node("human_approval") as span:
            result = human_approval(state)
            _record_node_trace(span, result)
            return result

    def error_handling_node(state: AgentState) -> dict[str, Any]:
        with tracing.trace_node("error_handling") as span:
            result = error_handling(state)
            _record_node_trace(span, result)
            return result

    def final_response_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        with tracing.trace_node("final_response") as span:
            result = final_response(state, config, _settings=active_settings)
            _record_node_trace(span, result)
            return result

    workflow = StateGraph(AgentState)
    workflow.add_node("input_validation", input_validation_node)
    workflow.add_node("request_processing", request_processing_node)
    workflow.add_node("agent_execution", agent_execution)
    workflow.add_node("tool_result_processing", tool_result_processing_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("error_handling", error_handling_node)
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
        messages = state.get("messages") or []
        if not isinstance(messages, (list, tuple)) or not messages:
            return END
        last = messages[-1]
        return "approval" if isinstance(last, AIMessage) and last.tool_calls else END

    def approval(state: TemplateAgentState):
        messages = state.get("messages") or []
        last = messages[-1] if isinstance(messages, (list, tuple)) and messages else None
        calls = getattr(last, "tool_calls", None) or ()
        risky = [
            call
            for call in calls
            if isinstance(call, Mapping) and call.get("name") in NEEDS_APPROVAL
        ]
        if risky and not state.get("approved"):
            return {"pending_action": dict(risky[0])}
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
    """Return a LangGraph config dict with a validated checkpoint thread id.

    Day 11: thread ids are validated with :func:`app.memory.sanitize_session_id`
    so blank, oversized or control-character identifiers are rejected instead
    of being silently accepted.
    """
    resolved = sanitize_session_id(thread_id)
    if resolved is None:
        raise ValueError(
            "thread_id must be a non-empty string without control characters "
            "that is not longer than the supported session id limit."
        )
    values = {key: value for key, value in configurable.items() if key != "thread_id"}
    values["thread_id"] = resolved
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
        "pending_operation": None,
        "operation_execution": None,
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
            "approval_checkpoint_reached": False,
            "agent_invoked": False,
            "pending_operation_id": None,
            "pending_operation_kind": None,
            "pending_operation_tool": None,
            "operation_executed": False,
            "operation_ok": False,
            "calculation_requested": False,
            "calculation_verified": False,
            "calculation_kind": None,
            "prompt_injection_suspected": False,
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
    resolved_thread_id = config["configurable"]["thread_id"]
    payload: dict[str, Any] = {"user_request": user_request}
    if isinstance(session_id, str) and session_id.strip():
        payload["session_id"] = session_id.strip()
    with tracing.trace_workflow(
        "run_graph",
        thread_id=resolved_thread_id,
        workflow_name=WORKFLOW_NAME,
        metadata={"entrypoint": "run_graph"},
    ) as trace:
        try:
            result = compiled.invoke(payload, config)
        except Exception:
            trace.update(
                execution_status="error",
                error_code="workflow_invoke_failed",
            )
            return _safe_run_failure_state(user_request, thread_id, session_id)
        trace.update(**tracing.summarize_workflow_result(result))
        return result


_DETERMINISTIC_NO_EXECUTION_OUTCOMES = frozenset(
    {"rejected", "changes_requested", "invalid_approval"}
)


def _classify_resume_outcome(
    result: Any,
    pending_before: Any,
    pending_after: Any,
    exec_after: Any,
) -> dict[str, Any]:
    """Classify an approval resume as confirmed, deterministic or uncertain.

    Rejections, change requests, invalid decisions and malformed pending
    operations execute nothing deterministically, so they are never flagged
    as uncertain. Only contradictory persistence states require reconciliation.
    """
    execution_uncertain = False
    reconciliation_required = False
    tracked_status = "completed"

    def _record_outcome(record: Any) -> str | None:
        if not isinstance(record, Mapping):
            return None
        outcome = record.get("outcome")
        if isinstance(outcome, str) and outcome.strip():
            return outcome.strip()
        return None

    def _verified(record: Any) -> bool:
        return (
            isinstance(record, Mapping)
            and record.get("executed") is True
            and record.get("ok") is True
            and record.get("outcome") == "executed"
        )

    if pending_before is not None:
        if pending_after is None:
            if isinstance(exec_after, Mapping):
                recorded_outcome = _record_outcome(exec_after)
                if _verified(exec_after):
                    tracked_status = "completed"
                elif exec_after.get("executed") is True and exec_after.get("ok") is False:
                    # Executed but failed (e.g. tool failure or simulated failure).
                    tracked_status = "execution_failed"
                elif (
                    exec_after.get("executed") is False
                    and recorded_outcome in _DETERMINISTIC_NO_EXECUTION_OUTCOMES
                ):
                    # Rejection / changes requested / invalid approval: settled
                    # without execution and fully deterministic.
                    tracked_status = recorded_outcome
                else:
                    execution_uncertain = True
                    reconciliation_required = True
                    tracked_status = "uncertain"
            else:
                # Pending cleared without an execution record. Deterministic
                # error outcomes (e.g. malformed pending operation) are not
                # uncertain; anything else is ambiguous.
                error_code: str | None = None
                raw_status: str | None = None
                if isinstance(result, Mapping):
                    error = result.get("error")
                    if isinstance(error, Mapping):
                        code = error.get("code")
                        if isinstance(code, str) and code.strip():
                            error_code = code.strip()
                    status_value = result.get("execution_status")
                    if isinstance(status_value, str) and status_value.strip():
                        raw_status = status_value.strip()
                if error_code in ("invalid_pending_operation", "no_pending_approval"):
                    tracked_status = "error"
                elif raw_status in ("error", "needs_approval"):
                    tracked_status = raw_status
                else:
                    # A completed (or unknown) status without an execution
                    # record cannot be verified, so reconciliation is needed.
                    execution_uncertain = True
                    reconciliation_required = True
                    tracked_status = "uncertain"
        else:
            # Pending still present after resume. With no execution recorded
            # this is expected (e.g. rejected unexecuted pending operation);
            # an execution plus a lingering pending operation is contradictory.
            if not isinstance(exec_after, Mapping) or exec_after.get("executed") is not True:
                tracked_status = "needs_approval"
            else:
                execution_uncertain = True
                reconciliation_required = True
                tracked_status = "uncertain"
    else:
        # No pending operation existed before resume (e.g. repeated resume or
        # a release request). Report the workflow status directly.
        if isinstance(result, Mapping):
            raw_status = result.get("execution_status")
            if isinstance(raw_status, str) and raw_status.strip():
                tracked_status = raw_status.strip()
            elif result.get("__interrupt__") or result.get("pending_action"):
                tracked_status = "awaiting_approval"
            else:
                final = result.get("final_response")
                final_status = final.get("status") if isinstance(final, Mapping) else None
                if final_status == "error":
                    tracked_status = "error"
                elif final_status or result.get("messages"):
                    tracked_status = "completed"
                else:
                    tracked_status = "unknown"
        else:
            tracked_status = "unknown"

    return {
        "execution_uncertain": execution_uncertain,
        "reconciliation_required": reconciliation_required,
        "execution_status_tracked": tracked_status,
    }


def resume_approval(
    graph: Any,
    thread_id: str,
    decision: Any = None,
    *,
    approver_id: str | None = None,
    approver_role: str | None = None,
    comments: str | None = None,
    operation_id: str | None = None,
) -> dict[str, Any]:
    """Resume a paused approval checkpoint with an explicit human decision.

    Missing/``None`` decisions are sent as an invalid payload rather than an
    approval; the graph treats them as not approved. Release requests never
    execute a production or dispatch release in response to any decision. For a
    Day 11 pending simulated messaging/payment operation, a valid explicit
    ``plant_manager`` approval bound to that exact pending operation executes
    it at most once; rejection, invalid or mismatched decisions execute nothing.

    Deterministic outcomes (verified execution, failed execution, rejection,
    change request or invalid decision) are returned with
    ``execution_uncertain=False`` and ``reconciliation_required=False``.
    Contradictory persistence states (e.g. an executed operation whose pending
    record was not cleared) are marked with ``execution_uncertain=True``,
    ``reconciliation_required=True`` and ``execution_status_tracked="uncertain"``
    so callers can reconcile without blindly re-executing.
    """
    from collections.abc import Mapping as ABCMapping

    config = make_thread_config(thread_id)
    resolved_thread_id = config["configurable"]["thread_id"]

    # Build payload the same way as before
    if isinstance(decision, ABCMapping):
        payload: dict[str, Any] = dict(decision)
    else:
        payload = {"decision": decision}
    if approver_id is not None and "approver_id" not in payload:
        payload["approver_id"] = approver_id
    if approver_role is not None and "approver_role" not in payload:
        payload["approver_role"] = approver_role
    if comments is not None and "comments" not in payload:
        payload["comments"] = comments
    if operation_id is not None and "operation_id" not in payload:
        payload["operation_id"] = operation_id
    if not payload:
        payload = {"decision": None}

    decision_value = payload.get("decision")
    if isinstance(decision_value, str) and decision_value.strip() in (
        "approved",
        "rejected",
        "changes_requested",
    ):
        decision_label = decision_value.strip()
    else:
        decision_label = "invalid"

    with tracing.trace_workflow(
        "resume_approval",
        thread_id=resolved_thread_id,
        workflow_name=WORKFLOW_NAME,
        metadata={"entrypoint": "resume_approval", "decision": decision_label},
    ) as trace:
        trace.update(decision=decision_label)

        # --- Pre-invocation state snapshot (for uncertainty detection) ---
        snapshot_before = graph.get_state(config) if hasattr(graph, "get_state") else None
        values_before = (
            snapshot_before.values
            if snapshot_before and hasattr(snapshot_before, "values")
            else {}
        )
        pending_before = values_before.get("pending_operation")
        exec_before = values_before.get("operation_execution")

        # --- Invoke the graph ---
        try:
            result = graph.invoke(Command(resume=payload), config)
        except Exception as exc:
            logger.error("resume_approval invoke failed: %s", type(exc).__name__)
            # Return a safe failure state; no uncertain outcome to report.
            trace.update(
                execution_status="error",
                error_code="resume_invoke_failed",
            )
            return _safe_run_failure_state("", thread_id, None)

        # --- Post-invocation uncertainty analysis ---
        snapshot_after = graph.get_state(config) if hasattr(graph, "get_state") else None
        values_after = (
            snapshot_after.values
            if snapshot_after and hasattr(snapshot_after, "values")
            else {}
        )
        pending_after = values_after.get("pending_operation")
        exec_after = values_after.get("operation_execution")

        classification = _classify_resume_outcome(
            result, pending_before, pending_after, exec_after
        )
        execution_uncertain = bool(classification["execution_uncertain"])
        reconciliation_required = bool(classification["reconciliation_required"])
        tracked_status = classification["execution_status_tracked"]

        summary = tracing.summarize_workflow_result(result)
        trace.update(
            **summary,
            execution_uncertain=execution_uncertain,
            reconciliation_required=reconciliation_required,
            execution_status_tracked=tracked_status,
        )

        # Build enhanced metadata that callers can use for reconciliation.
        # We attach this to the result's execution_metadata if possible.
        if hasattr(result, "execution_metadata") and isinstance(
            result.execution_metadata, dict
        ):
            result.execution_metadata.update(
                {
                    "execution_uncertain": execution_uncertain,
                    "reconciliation_required": reconciliation_required,
                    "execution_status_tracked": tracked_status,
                    "pending_before_operation_id": (
                        pending_before.get("operation_id")
                        if isinstance(pending_before, Mapping)
                        else None
                    ),
                    "pending_after_operation_id": (
                        pending_after.get("operation_id")
                        if isinstance(pending_after, Mapping)
                        else None
                    ),
                    "operation_execution_before": (
                        {k: v for k, v in exec_before.items()}
                        if isinstance(exec_before, Mapping)
                        else None
                    ),
                    "operation_execution_after": (
                        {k: v for k, v in exec_after.items()}
                        if isinstance(exec_after, Mapping)
                        else None
                    ),
                }
            )
        else:
            # If the result doesn't have execution_metadata, add a summary.
            result = {
                **result,
                "execution_uncertain": execution_uncertain,
                "reconciliation_required": reconciliation_required,
                "execution_status_tracked": tracked_status,
                "pending_before_operation_id": (
                    pending_before.get("operation_id")
                    if isinstance(pending_before, Mapping)
                    else None
                ),
                "pending_after_operation_id": (
                    pending_after.get("operation_id")
                    if isinstance(pending_after, Mapping)
                    else None
                ),
                "operation_execution_before": (
                    {k: v for k, v in exec_before.items()}
                    if isinstance(exec_before, Mapping)
                    else None
                ),
                "operation_execution_after": (
                    {k: v for k, v in exec_after.items()}
                    if isinstance(exec_after, Mapping)
                    else None
                ),
            }

        return result


__all__ = [
    "WORKFLOW_NAME",
    "MAX_REQUEST_LENGTH",
    "SYSTEM_PROMPT",
    "CURRENCY_MINOR_UNITS",
    "MAX_CALCULATION_ITEMS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_DECIMAL_INPUT_LENGTH",
    "CalculationError",
    "validate_decimal_number",
    "validate_minor_amount",
    "format_decimal",
    "format_minor_amount",
    "calculate_line_total",
    "calculate_financial_total",
    "evaluate_arithmetic_expression",
    "extract_calculation_request",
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
