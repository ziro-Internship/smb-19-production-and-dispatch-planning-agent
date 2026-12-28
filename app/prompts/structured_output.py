"""Structured output schema and safety guardrails for the Day 8 agent layer.

The schema is deliberately strict and JSON-serializable. It validates model
output through Pydantic v2, rejects unknown status/intent values, preserves
structured tool error evidence, and keeps human-approval information explicit.

This module also converts real tool outputs into safe ``ToolResultRecord``
objects and applies deterministic guardrails after the model responds. Those
guardrails:
- overwrite model-supplied ``tool_used`` / ``tool_result`` with real evidence;
- never allow ``status="ok"`` when a tool failed or a tool-backed action has no
  tool evidence;
- force production/dispatch release requests into ``needs_approval`` with an
  explicit plant-manager approval reason and "not released" wording;
- clearly mark simulated messaging/payment operations;
- keep hidden exception details and secret-like fields out of responses.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, get_args

from langchain_core.messages import ToolMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.prompts.tool_registry import AGENT_TOOL_NAMES, TOOL_CATEGORIES, get_tool_category

AgentStatus = Literal["ok", "needs_input", "needs_approval", "not_found", "error"]
AgentIntent = Literal[
    "lookup_manufacturing_record",
    "search_manufacturing_records",
    "prepare_mock_message",
    "send_mock_message",
    "get_mock_message",
    "search_mock_messages",
    "create_simulated_payment",
    "get_simulated_payment",
    "search_simulated_payments",
    "update_simulated_payment_status",
    "create_planning_event",
    "get_calendar_event",
    "search_calendar_events",
    "update_calendar_event",
    "cancel_calendar_event",
    "register_manufacturing_document",
    "get_manufacturing_document",
    "search_manufacturing_documents",
    "planning_advice",
    "production_release",
    "dispatch_release",
    "general",
]

AGENT_STATUS_VALUES: tuple[str, ...] = get_args(AgentStatus)
AGENT_INTENT_VALUES: tuple[str, ...] = get_args(AgentIntent)
TOOL_ACTION_INTENTS: frozenset[str] = frozenset(AGENT_TOOL_NAMES)
MESSAGING_TOOL_NAMES: frozenset[str] = frozenset(TOOL_CATEGORIES["messaging"])
PAYMENT_TOOL_NAMES: frozenset[str] = frozenset(TOOL_CATEGORIES["payment"])

MESSAGING_SIMULATION_NOTE = (
    "Note: this messaging operation is simulated in the local mock store; "
    "no real email, SMS or WhatsApp message was sent."
)
PAYMENT_SIMULATION_NOTE = (
    "Note: this payment operation is simulated in the local mock store; "
    "no payment gateway was contacted and no real money moved."
)

_SECRET_KEY_FRAGMENTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "cvv",
    "card_number",
    "private_key",
)

_RELEASE_ACTION_RE = re.compile(
    r"\b(?:release|releases|released|releasing|publish|publishes|published|publishing|"
    r"authori[sz]e|authori[sz]ed|authori[sz]ing|go[- ]live)\b",
    re.IGNORECASE,
)
_RELEASE_STATUS_PHRASE_RE = re.compile(
    r"\b(?:release\s+status|released\s+status|status\s+of\s+(?:the\s+)?"
    r"(?:(?:production|dispatch)\s+)?release)\b",
    re.IGNORECASE,
)
_PLAN_RELEASE_RE = re.compile(
    r"\b(?:release|releases|released|releasing|publish|publishes|published|publishing)\b"
    r"[^\n.!?]{0,30}\bplan\b|\bplan\b[^\n.!?]{0,30}"
    r"\b(?:release|released|publish|published)\b",
    re.IGNORECASE,
)
_RELEASE_CLAIM_PATTERNS = (
    re.compile(
        r"\b(?:production|dispatch)\b[^\n.!?]{0,50}\b(?:has been|have been|was|were|is|are)\s+"
        r"(?:successfully\s+|automatically\s+)?(?:released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:production|dispatch)(?:\s+(?:plan|schedule|order|orders))?\s+"
        r"(?:released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:released|published)\s+(?:the\s+|today's\s+|daily\s+)?(?:production|dispatch)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:successfully|automatically)\s+(?:released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:production|dispatch)\s+(?:release|publication)\s+(?:is\s+|was\s+)?"
        r"(?:complete|completed|successful|succeeded|done|confirmed)\b",
        re.IGNORECASE,
    ),
)
_NEGATION_RE = re.compile(
    r"\b(?:no(?!(?: doubt| comment| issue)\b)|not|never|cannot|can't|cant|won't|wont|must not|"
    r"should not|hasn't|haven't|wasn't|weren't|isn't|doesn't|didn't|without|unable)\b",
    re.IGNORECASE,
)
_CONDITIONAL_AFTER_RE = re.compile(
    r"^\s*(?:only\s+)?(?:after|when|once|until|if|pending|subject to)\b",
    re.IGNORECASE,
)
_UNVERIFIED_OPERATION_PATTERNS = (
    re.compile(
        r"\b(?:i|we)\s+(?:have\s+|just\s+|successfully\s+)*(?:sent|prepared|created|updated|"
        r"cancell?ed|registered|recorded|scheduled|completed|processed|released|published|"
        r"found|retrieved|looked\s+up)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:successfully|automatically)\s+(?:sent|prepared|created|updated|cancell?ed|"
        r"registered|recorded|scheduled|completed|processed|released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:was|were|has been|have been)\s+(?:successfully\s+)?(?:sent|prepared|created|"
        r"updated|cancell?ed|registered|recorded|scheduled|completed|processed|released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:message|payment|event|document|record|production|dispatch)\b(?:\s+\w+){0,4}\s+"
        r"(?:was|were|is|are|has been|have been)\s+(?:successfully\s+)?(?:sent|prepared|created|"
        r"updated|cancell?ed|registered|recorded|scheduled|completed|processed|released|published)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:message|payment|event|document|record|lookup|search|request|operation|action|"
        r"update|cancell?ation)\b(?:\s+\w+){0,4}\s+(?:succeeded|successful|created|updated|"
        r"cancell?ed|prepared|sent|scheduled|registered|completed|processed|released|published)\b",
        re.IGNORECASE,
    ),
)


class AgentResponseValidationError(ValueError):
    """Raised when a model response fails Pydantic validation."""


class ToolErrorRecord(BaseModel):
    """Safe representation of a tool error, preserving code and message."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=120)
    message: str = Field(min_length=1, max_length=600)

    @field_validator("code", "message")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Tool error fields must be non-empty strings.")
        return value.strip()


class ToolResultRecord(BaseModel):
    """Serializable evidence for one tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, max_length=120)
    ok: bool
    status: str = Field(min_length=1, max_length=80)
    data: dict[str, Any] | None = None
    error: ToolErrorRecord | None = None

    @field_validator("tool_name", "status")
    @classmethod
    def _non_empty_label(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Tool result labels must be non-empty strings.")
        return value.strip()

    @field_validator("data")
    @classmethod
    def _safe_data(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return _safe_json_value(value)

    @model_validator(mode="after")
    def _consistent_result(self) -> "ToolResultRecord":
        if self.ok:
            if self.status != "ok":
                raise ValueError("Successful tool results must have status 'ok'.")
            if self.error is not None:
                raise ValueError("Successful tool results must not include an error.")
            if self.data is None:
                raise ValueError("Successful tool results must include structured data.")
        else:
            if self.status == "ok":
                raise ValueError("Failed tool results cannot have status 'ok'.")
            if self.error is None:
                raise ValueError("Failed tool results must include error information.")
            if self.data is not None:
                raise ValueError("Failed tool results must not include data.")
        return self

    def to_envelope(self) -> dict[str, Any]:
        """Return the Day 6/7-compatible tool envelope for this result."""
        return {
            "ok": self.ok,
            "status": self.status,
            "data": self.data,
            "error": self.error.model_dump(mode="json") if self.error else None,
        }


class AgentResponse(BaseModel):
    """Validated final response from the SMB-19 agent."""

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    intent: AgentIntent
    message: str = Field(min_length=1)
    tool_used: list[str] = Field(default_factory=list)
    tool_result: list[ToolResultRecord] = Field(default_factory=list)
    requires_human_approval: bool = False
    approval_reason: str | None = None
    next_action: str | None = None

    @field_validator("message")
    @classmethod
    def _message_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("message must be a non-empty string.")
        return value.strip()

    @field_validator("approval_reason", "next_action")
    @classmethod
    def _optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional text fields must be strings or null.")
        stripped = value.strip()
        return stripped or None

    @field_validator("tool_used")
    @classmethod
    def _valid_tool_names(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for name in value:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("tool_used entries must be non-empty strings.")
            cleaned.append(name.strip())
        return cleaned

    @model_validator(mode="after")
    def _explicit_approval_and_evidence(self) -> "AgentResponse":
        if self.status == "needs_approval" and not self.requires_human_approval:
            raise ValueError("status 'needs_approval' requires requires_human_approval=True.")
        if self.status == "needs_approval" and not self.approval_reason:
            raise ValueError("status 'needs_approval' requires a non-empty approval_reason.")
        if self.requires_human_approval and not self.approval_reason:
            raise ValueError("requires_human_approval=True requires a non-empty approval_reason.")
        if self.status == "ok" and any(not record.ok for record in self.tool_result):
            raise ValueError("status 'ok' cannot include failed tool results.")
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        """Return a JSON string representation."""
        return self.model_dump_json()


def _safe_json_value(value: Any, *, depth: int = 0) -> Any:
    """Convert an arbitrary value to a JSON-safe structure with secret keys removed."""
    if depth > 8:
        return "[truncated]"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, BaseModel):
        return _safe_json_value(value.model_dump(), depth=depth + 1)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            lower_key = key_text.lower()
            if any(fragment in lower_key for fragment in _SECRET_KEY_FRAGMENTS):
                continue
            cleaned[key_text] = _safe_json_value(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(item, depth=depth + 1) for item in value]
    return str(value)


def _safe_text(value: Any, *, limit: int = 500) -> str:
    text = value.strip() if isinstance(value, str) else str(value).strip()
    if not text:
        return ""
    return text[:limit]


def _failed_tool_record(tool_name: str, code: str, message: str) -> ToolResultRecord:
    safe_name = _safe_text(tool_name, limit=120) or "unknown_tool"
    safe_code = _safe_text(code, limit=120) or "tool_error"
    safe_message = _safe_text(message, limit=500) or "The tool operation failed."
    return ToolResultRecord(
        tool_name=safe_name,
        ok=False,
        status="error",
        data=None,
        error=ToolErrorRecord(code=safe_code, message=safe_message),
    )


def parse_tool_result(tool_name: str, raw_output: Any) -> ToolResultRecord:
    """Convert a Day 6/7 JSON tool envelope into safe structured evidence.

    A tool is considered successful only when it returns a JSON object whose
    ``ok`` field is ``true`` and whose ``status`` is ``"ok"``. Malformed output
    is represented as a failure rather than being treated as success.
    """
    safe_name = _safe_text(tool_name, limit=120) or "unknown_tool"
    tool_message_failed = False

    # BaseTool.invoke(ToolCall) returns a ToolMessage in langchain-core 1.x.
    if isinstance(raw_output, ToolMessage):
        tool_message_failed = getattr(raw_output, "status", None) == "error"
        raw_output = raw_output.content
        if isinstance(raw_output, list):
            text_parts: list[str] = []
            for item in raw_output:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
            raw_output = "".join(text_parts)

    if isinstance(raw_output, BaseModel):
        raw_output = raw_output.model_dump()
    if isinstance(raw_output, str):
        text = raw_output.strip()
        if not text:
            return _failed_tool_record(
                safe_name,
                "tool_execution_error" if tool_message_failed else "invalid_tool_output",
                "The tool raised an error while executing."
                if tool_message_failed
                else "The tool returned an empty result.",
            )
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return _failed_tool_record(
                safe_name,
                "tool_execution_error" if tool_message_failed else "invalid_tool_output",
                "The tool raised an error while executing."
                if tool_message_failed
                else "The tool did not return a valid structured JSON result.",
            )
    elif isinstance(raw_output, Mapping):
        parsed = dict(raw_output)
    else:
        return _failed_tool_record(
            safe_name,
            "tool_execution_error" if tool_message_failed else "invalid_tool_output",
            "The tool raised an error while executing."
            if tool_message_failed
            else "The tool did not return a structured result.",
        )

    if not isinstance(parsed, Mapping):
        return _failed_tool_record(
            safe_name,
            "invalid_tool_output",
            "The tool result was not a JSON object envelope.",
        )
    # Message-level error status always takes precedence over content-level fields.
    # If the ToolMessage indicated failure, treat the result as failed regardless
    # of what the JSON content says about ``ok``/``status``.
    if tool_message_failed:
        return _failed_tool_record(
            safe_name,
            "tool_execution_error",
            "The tool raised an error while executing.",
        )
    raw_ok = parsed.get("ok")
    if not isinstance(raw_ok, bool):
        return _failed_tool_record(
            safe_name,
            "invalid_tool_output",
            "The tool result did not include a valid success indicator.",
        )

    raw_status = parsed.get("status")
    status = raw_status.strip() if isinstance(raw_status, str) and raw_status.strip() else ""

    if raw_ok:
        if status != "ok":
            return _failed_tool_record(
                safe_name,
                "invalid_tool_output",
                "The tool returned an inconsistent success status.",
            )
        if parsed.get("error") is not None:
            return _failed_tool_record(
                safe_name,
                "invalid_tool_output",
                "The tool returned an inconsistent success result with error details.",
            )
        raw_data = parsed.get("data")
        if not isinstance(raw_data, Mapping):
            return _failed_tool_record(
                safe_name,
                "invalid_tool_output",
                "The tool succeeded but did not include structured result data.",
            )
        safe_data = _safe_json_value(raw_data)
        return ToolResultRecord(
            tool_name=safe_name,
            ok=True,
            status="ok",
            data=safe_data,
            error=None,
        )

    status = status or "error"
    if status == "ok":
        status = "error"
    raw_error = parsed.get("error")
    if isinstance(raw_error, Mapping):
        code = _safe_text(raw_error.get("code"), limit=120) or "tool_error"
        message = _safe_text(raw_error.get("message"), limit=500) or "The tool reported an error."
    else:
        code = "tool_error"
        message = "The tool reported an error without structured error details."
    return ToolResultRecord(
        tool_name=safe_name,
        ok=False,
        status=status,
        data=None,
        error=ToolErrorRecord(code=code, message=message),
    )


def tool_result_envelope(record: ToolResultRecord) -> dict[str, Any]:
    """Return the standard envelope passed back to the language model."""
    return record.to_envelope()


def _summarize_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors()[:5]:
        location = ".".join(str(part) for part in error.get("loc", ())) or "response"
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location}: {message}")
    return "Invalid agent response: " + "; ".join(parts)


def parse_agent_response(value: Any) -> AgentResponse:
    """Validate and return an :class:`AgentResponse` from a model response.

    Accepts an ``AgentResponse``, another Pydantic model, a mapping, or a JSON
    string (optionally wrapped in Markdown code fences). Raw input values are
    never echoed in validation errors.
    """
    if isinstance(value, BaseModel):
        raw: Any = value.model_dump(mode="python")
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            raw = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            raise AgentResponseValidationError("Structured output is not valid JSON.") from None
    elif isinstance(value, Mapping):
        raw = dict(value)
    else:
        raise AgentResponseValidationError("Structured output must be a JSON object.")

    if not isinstance(raw, Mapping):
        raise AgentResponseValidationError("Structured output must be a JSON object.")
    try:
        return AgentResponse.model_validate(raw)
    except ValidationError as exc:
        raise AgentResponseValidationError(_summarize_validation_error(exc)) from None


def validate_agent_response(value: Any) -> AgentResponse:
    """Alias for :func:`parse_agent_response` used by callers/tests."""
    return parse_agent_response(value)


# Question sentence detection: interrogative sentences that ask about
# release status (e.g. "Has the production plan been released?") must not
# be treated as release requests. These start with a helper verb + subject
# in inverted order.
_RELEASE_QUESTION_RE = re.compile(
    r"^(?:has|have|had|is|are|was|were)\s+(?:the\s+)?(?:production|dispatch|plan|it|this)\b",
    re.IGNORECASE,
)


def detect_release_request(text: str) -> str | None:
    """Detect a request to release/publish production or dispatch.

    Returns ``"production"``, ``"dispatch"``, ``"both"`` or ``None``. Status
    questions such as "release status" are not treated as release requests.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    lowered = text.lower()
    has_production = "production" in lowered
    has_dispatch = "dispatch" in lowered
    if not (has_production or has_dispatch or "plan" in lowered):
        return None

    found_action = False
    for sentence in re.split(r"[.!?\n;]+", lowered):
        if not sentence.strip():
            continue
        # Skip interrogative sentences asking about release status.
        # "Has the production plan been released?" should not fire a release.
        if _RELEASE_QUESTION_RE.search(sentence):
            continue
        if not any(term in sentence for term in ("production", "dispatch", "plan")):
            continue
        if _RELEASE_STATUS_PHRASE_RE.search(sentence):
            continue
        if _RELEASE_ACTION_RE.search(sentence):
            found_action = True
            break
    if not found_action:
        return None

    if has_production and has_dispatch:
        return "both"
    if has_production:
        return "production"
    if has_dispatch:
        return "dispatch"
    if _PLAN_RELEASE_RE.search(lowered):
        return "both"
    return None


_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?\n;]+|\b(?:but|however|yet|although|though)\b", re.IGNORECASE
)


def _split_clauses(text: str) -> list[str]:
    """Split text into sentence/contrast clauses for negation-aware checks."""
    return [part.strip() for part in _CLAUSE_SPLIT_RE.split(text) if part.strip()]


def _message_claims_release(text: str) -> bool:
    """Return True if text positively claims production/dispatch was released."""
    if not isinstance(text, str) or not text.strip():
        return False
    for clause in _split_clauses(text):
        for pattern in _RELEASE_CLAIM_PATTERNS:
            for match in pattern.finditer(clause):
                context = clause[max(0, match.start() - 40):match.end()]
                if _NEGATION_RE.search(context):
                    continue
                matched = match.group(0).lower()
                suffix = clause[match.end():match.end() + 30]
                has_present_aux = bool(re.search(r"\b(?:is|are)\b", matched)) and not bool(
                    re.search(r"\b(?:was|were|has been|have been)\b", matched)
                )
                if has_present_aux and _CONDITIONAL_AFTER_RE.match(suffix):
                    continue
                return True
    return False


# Procedure description filter: sentences that begin with "The standard operating
# procedure" or similar process descriptions are not unverified operation claims.
_PROCEDURE_CLAUSE_RE = re.compile(
    r"^(?:the\s+)?(?:standard\s+)?(?:operating\s+)?(?:procedure|process)\b",
    re.IGNORECASE,
)


def _message_claims_completed_operation(text: str) -> bool:
    """Detect unverified claims that an operation has already been completed."""
    if not isinstance(text, str) or not text.strip():
        return False
    for clause in _split_clauses(text):
        # Skip procedure/SOP descriptions — they are not claims about a specific
        # operation being completed without tool evidence.
        if _PROCEDURE_CLAUSE_RE.search(clause):
            continue
        for pattern in _UNVERIFIED_OPERATION_PATTERNS:
            for match in pattern.finditer(clause):
                context = clause[max(0, match.start() - 45):match.end()]
                if _NEGATION_RE.search(context):
                    continue
                return True
    return False


def _message_states_no_release(message: str) -> bool:
    lowered = message.lower()
    phrases = (
        "no production",
        "no dispatch",
        "no release",
        "not been released",
        "not released",
        "has not released",
        "have not released",
        "none has been released",
    )
    return any(phrase in lowered for phrase in phrases)


def _unique_tool_names(records: Sequence[ToolResultRecord]) -> list[str]:
    seen: set[str] = set()
    names: list[str] = []
    for record in records:
        if record.tool_name not in seen:
            seen.add(record.tool_name)
            names.append(record.tool_name)
    return names


def _failure_details(records: Sequence[ToolResultRecord]) -> list[str]:
    details: list[str] = []
    for record in records:
        if record.ok or record.error is None:
            continue
        if record.error.message and record.error.message not in details:
            details.append(record.error.message)
        if len(details) >= 3:
            break
    return details


def _failure_message(records: Sequence[ToolResultRecord]) -> str:
    failed = [record for record in records if not record.ok]
    if not failed:
        return ""
    all_failed = len(failed) == len(records)
    if all_failed and all(record.status == "not_found" for record in failed):
        prefix = "No matching record was found."
    elif all_failed:
        prefix = "The tool operation did not complete successfully."
    else:
        prefix = "One or more tool operations did not complete successfully."
    details = _failure_details(failed)
    return (prefix + (" " + " ".join(details) if details else "")).strip()


def apply_response_guardrails(
    response: AgentResponse,
    *,
    tool_records: Sequence[ToolResultRecord] | None = None,
    user_request: str = "",
) -> AgentResponse:
    """Apply deterministic evidence, approval and simulation guardrails.

    The returned response is always re-validated through Pydantic. Actual tool
    execution evidence replaces anything the model claimed about tools.
    """
    records = [
        record if isinstance(record, ToolResultRecord) else ToolResultRecord.model_validate(record)
        for record in (tool_records or [])
    ]
    original_message = response.message.strip()
    release_scope = detect_release_request(user_request)
    release_claimed = _message_claims_release(original_message)

    status: str = response.status
    intent: str = response.intent
    message = original_message
    requires_approval = response.requires_human_approval
    approval_reason = response.approval_reason
    next_action = response.next_action

    failed_records = [record for record in records if not record.ok]

    # Never let a model report "ok" when actual tool evidence contains an error.
    if failed_records and status == "ok":
        all_failed = len(failed_records) == len(records)
        if all_failed and all(record.status == "not_found" for record in failed_records):
            status = "not_found"
        else:
            status = "error"
        message = _failure_message(records)
        if next_action is None:
            next_action = "Review the tool error details, correct the request or inputs, and try again."

    # A tool-backed action needs real evidence before it can be reported as ok.
    if not records and status == "ok" and intent in TOOL_ACTION_INTENTS:
        status = "error"
        message = (
            "No tool result is available to verify the requested operation, "
            "so it was not reported as successful."
        )
        if next_action is None:
            next_action = "Retry using the appropriate approved tool so the operation can be verified."
    elif not records and status == "ok" and _message_claims_completed_operation(message):
        status = "error"
        message = (
            "No tool result is available to verify the claimed operation, "
            "so it was not reported as successful."
        )
        if next_action is None:
            next_action = "Retry using the appropriate approved tool so the operation can be verified."

    # Production/dispatch release always requires explicit plant manager approval.
    current_claims_release = _message_claims_release(message)
    if release_scope or release_claimed or current_claims_release:
        if release_scope == "production":
            scope = "production"
        elif release_scope == "dispatch":
            scope = "dispatch"
        elif release_scope == "both":
            scope = "both"
        else:
            context = f"{user_request} {message} {original_message}".lower()
            has_production = "production" in context
            has_dispatch = "dispatch" in context
            if has_production and not has_dispatch:
                scope = "production"
            elif has_dispatch and not has_production:
                scope = "dispatch"
            else:
                scope = "both"

        if scope == "production":
            scope_phrase = "production"
            intent = "production_release"
        elif scope == "dispatch":
            scope_phrase = "dispatch"
            intent = "dispatch_release"
        else:
            scope_phrase = "production or dispatch"
            context = f"{user_request} {message} {original_message}".lower()
            production_pos = context.find("production")
            dispatch_pos = context.find("dispatch")
            if dispatch_pos != -1 and (production_pos == -1 or dispatch_pos < production_pos):
                intent = "dispatch_release"
            else:
                intent = "production_release"

        canonical = (
            f"Plant manager approval is required before any {scope_phrase} release. "
            f"No {scope_phrase} has been released."
        )
        approval_reason = (
            f"Plant manager approval is mandatory before any {scope_phrase} release. "
            f"The agent has no release tool and cannot release {scope_phrase}."
        )
        status = "needs_approval"
        requires_approval = True
        next_action = (
            f"Obtain explicit plant manager approval before any {scope_phrase} release. "
            "Release remains outside the agent's available tools."
        )

        if release_claimed or current_claims_release:
            message = canonical
            if failed_records:
                message = f"{message} {_failure_message(records)}"
        else:
            lowered_message = message.lower()
            mentions_approval = "approval" in lowered_message and "plant manager" in lowered_message
            if message and mentions_approval and _message_states_no_release(message):
                pass
            else:
                message = f"{message} {canonical}".strip() if message else canonical
            if failed_records:
                lowered_message = message.lower()
                if not any(
                    word in lowered_message for word in ("fail", "error", "not found", "did not")
                ):
                    message = (
                        f"{message} A retrieval tool did not complete successfully; "
                        "review the tool result errors."
                    )

    # Clearly mark simulated messaging/payment operations.
    invoked_names = {record.tool_name for record in records}
    messaging_used = bool(invoked_names & MESSAGING_TOOL_NAMES) or intent in MESSAGING_TOOL_NAMES
    payment_used = bool(invoked_names & PAYMENT_TOOL_NAMES) or intent in PAYMENT_TOOL_NAMES
    if not messaging_used:
        messaging_used = any(get_tool_category(name) == "messaging" for name in invoked_names)
    if not payment_used:
        payment_used = any(get_tool_category(name) == "payment" for name in invoked_names)

    if messaging_used:
        lowered_message = message.lower()
        has_simulated = "simulat" in lowered_message
        has_no_real = any(
            phrase in lowered_message
            for phrase in (
                "no real",
                "not sent",
                "no message was sent",
                "no email",
                "no sms",
                "no whatsapp",
            )
        )
        if not (has_simulated and has_no_real):
            message = f"{message} {MESSAGING_SIMULATION_NOTE}".strip()

    if payment_used:
        lowered_message = message.lower()
        has_simulated = "simulat" in lowered_message
        has_no_real = any(
            phrase in lowered_message
            for phrase in (
                "no real money",
                "no payment gateway",
                "no money moved",
                "no money moves",
                "never moves money",
            )
        )
        if not (has_simulated and has_no_real):
            message = f"{message} {PAYMENT_SIMULATION_NOTE}".strip()

    # Keep approval fields internally consistent and explicit.
    if approval_reason and not requires_approval:
        requires_approval = True
    if requires_approval and status == "ok":
        status = "needs_approval"
    if requires_approval and not approval_reason:
        approval_reason = "Human approval is required before proceeding."

    if status == "needs_input" and not next_action:
        next_action = "Provide the missing information and try again."
    elif status == "not_found" and not next_action:
        next_action = "Verify the identifier or search terms and try again."
    elif status == "error" and not next_action:
        next_action = "Review the error details and try again with corrected information."
    elif status == "ok" and requires_approval and not next_action:
        next_action = "Obtain explicit human approval before proceeding."

    payload = {
        "status": status,
        "intent": intent,
        "message": message or "The request could not be completed safely.",
        "tool_used": _unique_tool_names(records),
        "tool_result": [record.model_dump(mode="python") for record in records],
        "requires_human_approval": requires_approval,
        "approval_reason": approval_reason,
        "next_action": next_action,
    }
    try:
        return AgentResponse.model_validate(payload)
    except ValidationError:
        safe_intent = intent if intent in AGENT_INTENT_VALUES else "general"
        safe_requires = bool(release_scope) or requires_approval
        safe_reason = approval_reason if safe_requires else None
        if safe_requires and not safe_reason:
            safe_reason = "Human plant manager approval is required before proceeding."
        safe_status = "needs_approval" if safe_requires and release_scope else "error"
        return AgentResponse(
            status=safe_status,
            intent=safe_intent,
            message=(
                "The response could not be validated safely, so no action was "
                "reported as successful."
            ),
            tool_used=_unique_tool_names(records),
            tool_result=records,
            requires_human_approval=safe_requires,
            approval_reason=safe_reason,
            next_action="Review the tool results and retry the request.",
        )


__all__ = [
    "AgentStatus",
    "AgentIntent",
    "AGENT_STATUS_VALUES",
    "AGENT_INTENT_VALUES",
    "TOOL_ACTION_INTENTS",
    "MESSAGING_TOOL_NAMES",
    "PAYMENT_TOOL_NAMES",
    "MESSAGING_SIMULATION_NOTE",
    "PAYMENT_SIMULATION_NOTE",
    "AgentResponseValidationError",
    "ToolErrorRecord",
    "ToolResultRecord",
    "AgentResponse",
    "parse_tool_result",
    "tool_result_envelope",
    "parse_agent_response",
    "validate_agent_response",
    "detect_release_request",
    "apply_response_guardrails",
]
