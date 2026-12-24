"""Conversation-memory helpers for the Day 10 SMB-19 LangGraph workflow.

The authoritative conversation history lives in the LangGraph state under the
``messages`` key (reduced by ``add_messages``) and is persisted per
``thread_id`` by the configured LangGraph checkpointer. This module contains
only deterministic, side-effect-free helpers:

- resolving a configurable history window (explicit argument, graph/config
  override, ``SMB19_MAX_HISTORY_MESSAGES`` environment variable, then default);
- validating/sanitizing session identifiers without echoing raw values;
- normalizing Human/AI chat messages and extracting safe text content;
- selecting the relevant recent messages passed to the agent;
- computing ``RemoveMessage`` updates so checkpointed state stays bounded.

No module-level global stores conversation history. Deleting/restarting the
process or using a different checkpointer depends only on the checkpointer
configuration (the default ``MemorySaver`` is in-process, matching Day 9).
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
)

HISTORY_LIMIT_ENV_VAR = "SMB19_MAX_HISTORY_MESSAGES"
DEFAULT_MAX_HISTORY_MESSAGES = 20
MIN_HISTORY_MESSAGES = 2
MAX_HISTORY_MESSAGES = 200
MAX_SESSION_ID_LENGTH = 100
MAX_HISTORY_MESSAGE_CHARS = 8000


def _parse_limit(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            candidate = int(text, 10)
        except ValueError:
            return None
    else:
        return None
    if candidate < MIN_HISTORY_MESSAGES or candidate > MAX_HISTORY_MESSAGES:
        return None
    return candidate


def resolve_history_limit(explicit: int | None = None) -> int:
    """Resolve the conversation history limit.

    Precedence: explicit integer argument, ``SMB19_MAX_HISTORY_MESSAGES``
    environment variable, then :data:`DEFAULT_MAX_HISTORY_MESSAGES`.

    An explicit invalid value raises ``ValueError`` because it is a caller
    programming error. An invalid environment value safely falls back to the
    default instead of crashing a request.
    """
    if explicit is not None:
        parsed = _parse_limit(explicit)
        if parsed is None:
            raise ValueError(
                "max_history_messages must be an integer between "
                f"{MIN_HISTORY_MESSAGES} and {MAX_HISTORY_MESSAGES}."
            )
        return parsed

    env_value = os.getenv(HISTORY_LIMIT_ENV_VAR, "")
    parsed_env = _parse_limit(env_value)
    if parsed_env is not None:
        return parsed_env
    return DEFAULT_MAX_HISTORY_MESSAGES


def resolve_history_limit_from_config(
    config: Mapping[str, Any] | None = None,
    *,
    configured_limit: int | None = None,
) -> int:
    """Resolve history limit with per-invocation config overrides.

    Precedence: configurable ``max_history_messages``, graph-configured limit,
    explicit/environment resolution. Invalid overrides are ignored safely.
    """
    if isinstance(config, Mapping):
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            raw = configurable.get("max_history_messages")
            if raw is not None:
                parsed = _parse_limit(raw)
                if parsed is not None:
                    return parsed
    if configured_limit is not None:
        return resolve_history_limit(configured_limit)
    return resolve_history_limit()


def sanitize_session_id(value: Any) -> str | None:
    """Return a safe session id string, or ``None`` when missing/invalid.

    Accepts non-empty strings up to :data:`MAX_SESSION_ID_LENGTH` characters
    with no control characters. Never raises and never echoes invalid input.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > MAX_SESSION_ID_LENGTH:
        return None
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        return None
    return text


def extract_thread_id(config: Mapping[str, Any] | None) -> str | None:
    """Extract a validated ``thread_id`` from a LangGraph runnable config."""
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    return sanitize_session_id(configurable.get("thread_id"))


def resolve_session_id(
    raw_session_id: Any,
    thread_id: Any,
    *,
    default: str = "default",
) -> tuple[str, str]:
    """Resolve a safe session id and its source label.

    Precedence: valid explicit session id, valid checkpoint thread id, then a
    safe constant default. Invalid/missing values never raise or leak.
    """
    session = sanitize_session_id(raw_session_id)
    if session is not None:
        return session, "session_id"
    thread = sanitize_session_id(thread_id)
    if thread is not None:
        return thread, "thread_id"
    return default, "default"


def message_content_to_text(content: Any) -> str:
    """Convert LangChain message content into plain text safely."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, (int, float, bool)):
                parts.append(str(item))
        return "".join(parts)
    if isinstance(content, (int, float, bool)):
        return str(content)
    return ""


def message_text(message: Any) -> str:
    """Return safe text for a message-like object."""
    if isinstance(message, BaseMessage):
        return message_content_to_text(message.content)
    if isinstance(message, Mapping):
        raw = message.get("content", message.get("text", ""))
        return message_content_to_text(raw)
    return ""


def _clean_chat_message(message: Any) -> HumanMessage | AIMessage | None:
    if isinstance(message, HumanMessage):
        text = message_content_to_text(message.content).strip()
        if not text:
            return None
        return HumanMessage(content=text[:MAX_HISTORY_MESSAGE_CHARS])
    if isinstance(message, AIMessage):
        text = message_content_to_text(message.content).strip()
        if not text:
            return None
        return AIMessage(content=text[:MAX_HISTORY_MESSAGE_CHARS])
    return None


def select_conversation_history(
    messages: Iterable[Any] | None,
    *,
    limit: int,
    exclude_ids: Sequence[str] = (),
) -> list[BaseMessage]:
    """Return recent Human/AI chat messages safe to pass to the agent.

    Only plain user and assistant text messages are kept; system/tool/other
    message types and empty messages are ignored. The result is the last
    ``limit`` messages in chronological order.
    """
    if limit <= 0:
        return []
    excluded = {value for value in exclude_ids if isinstance(value, str) and value}
    selected: list[BaseMessage] = []
    for message in messages or []:
        if not isinstance(message, (HumanMessage, AIMessage)):
            continue
        message_id = getattr(message, "id", None)
        if isinstance(message_id, str) and message_id in excluded:
            continue
        cleaned = _clean_chat_message(message)
        if cleaned is not None:
            selected.append(cleaned)
    if len(selected) > limit:
        selected = selected[-limit:]
    return selected


def _message_id(message: Any) -> str | None:
    value = getattr(message, "id", None)
    return value if isinstance(value, str) and value else None


def trim_messages_update(
    existing_messages: Iterable[Any] | None,
    new_messages: Sequence[BaseMessage],
    *,
    limit: int,
) -> tuple[list[BaseMessage], list[RemoveMessage], list[BaseMessage]]:
    """Compute bounded message updates for an ``add_messages`` reducer.

    Returns ``(new_messages_to_append, remove_messages, kept_after_trim)``.
    The combined ``existing + new`` list is trimmed from the front so that at
    most ``limit`` messages remain. Old messages are removed by id through
    ``RemoveMessage``; new messages are always kept.
    """
    existing = list(existing_messages or [])
    incoming = list(new_messages)
    combined = [*existing, *incoming]
    keep = combined[-limit:] if limit > 0 else []
    keep_object_ids = {id(item) for item in keep}
    removals: list[RemoveMessage] = []
    for item in existing:
        if id(item) in keep_object_ids:
            continue
        message_id = _message_id(item)
        if message_id is not None:
            removals.append(RemoveMessage(id=message_id))
    kept_new = [item for item in incoming if id(item) in keep_object_ids]
    kept_existing = [item for item in existing if id(item) in keep_object_ids]
    return kept_new, removals, [*kept_existing, *kept_new]


def trim_existing_messages(
    existing_messages: Iterable[Any] | None,
    *,
    keep_last: int,
) -> tuple[list[BaseMessage], list[RemoveMessage], list[Any]]:
    """Keep only the last ``keep_last`` existing messages.

    Returns ``(appended_messages, remove_messages, kept_existing)`` where
    ``appended_messages`` is always empty, making the helper convenient for
    input validation before appending the current request.
    """
    existing = list(existing_messages or [])
    if keep_last <= 0:
        kept: list[Any] = []
    elif len(existing) > keep_last:
        kept = existing[-keep_last:]
    else:
        kept = existing
    kept_ids = {id(item) for item in kept}
    removals: list[RemoveMessage] = []
    for item in existing:
        if id(item) in kept_ids:
            continue
        message_id = _message_id(item)
        if message_id is not None:
            removals.append(RemoveMessage(id=message_id))
    return [], removals, kept


def text_contains_any(text: str, phrases: Sequence[str]) -> bool:
    """Case-insensitive substring check used by deterministic guardrails."""
    if not isinstance(text, str):
        return False
    lowered = text.lower()
    return any(phrase.lower() in lowered for phrase in phrases)


__all__ = [
    "HISTORY_LIMIT_ENV_VAR",
    "DEFAULT_MAX_HISTORY_MESSAGES",
    "MIN_HISTORY_MESSAGES",
    "MAX_HISTORY_MESSAGES",
    "MAX_SESSION_ID_LENGTH",
    "MAX_HISTORY_MESSAGE_CHARS",
    "resolve_history_limit",
    "resolve_history_limit_from_config",
    "sanitize_session_id",
    "extract_thread_id",
    "resolve_session_id",
    "message_content_to_text",
    "message_text",
    "select_conversation_history",
    "trim_messages_update",
    "trim_existing_messages",
    "text_contains_any",
]
