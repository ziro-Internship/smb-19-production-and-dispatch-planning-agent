"""Simulated messaging tools backed by the separate local mock SQLite store.

Nothing in this module sends real email, SMS or WhatsApp messages. Messages are
prepared as ``pending`` rows in ``mock_messages`` and a local mock delivery
operation marks them ``sent`` or ``failed``. Every success payload says it is
simulated.

Layers:
- Core Python functions (independently testable):
  :func:`prepare_message`, :func:`send_message`, :func:`get_message`,
  :func:`search_messages`, :func:`list_messages`.
- Optional LangChain wrappers returning JSON envelopes:
  :func:`prepare_mock_message`, :func:`send_mock_message`,
  :func:`get_mock_message`, :func:`search_mock_messages`,
  :func:`list_mock_messages`.

All operations return the Day 6-compatible envelope::

    {"ok": bool, "status": "ok"|"not_found"|"invalid_input"|"database_error",
     "data": dict|None, "error": None|{"code": str, "message": str}}

These tools are standalone and are not added to ``app.tools.TOOLS`` or wired
into the graph/API.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.database import quote_identifier
from app.mock_store import (
    DEFAULT_LIMIT,
    INVALID_STORE_PATH_MESSAGE,
    MAX_LIMIT,
    MAX_OFFSET,
    MAX_QUERY_LENGTH,
    STORAGE_ERROR_MESSAGE,
    ToolNotFoundError,
    ToolValidationError,
    database_error,
    invalid_input,
    next_sequential_id,
    not_found,
    now_iso,
    open_tool_store,
    success,
    text_match_clause,
    validate_enum,
    validate_pagination,
    validate_query,
    validate_record_id,
    validate_text,
)

CHANNELS = ("email", "sms", "whatsapp")
MESSAGE_STATUSES = ("pending", "sent", "failed")
SEARCHABLE_COLUMNS = ("recipient", "subject", "body")
FILTERABLE_COLUMNS = ("status", "channel")
PUBLIC_COLUMNS = (
    "message_id",
    "channel",
    "recipient",
    "subject",
    "body",
    "status",
    "simulated",
    "attempt_count",
    "created_at",
    "updated_at",
    "sent_at",
    "failure_reason",
)

MAX_RECIPIENT_LENGTH = 254
MAX_SUBJECT_LENGTH = 200
MAX_BODY_LENGTH = 5000
MAX_FAILURE_REASON_LENGTH = 300
DEFAULT_FAILURE_REASON = "Simulated delivery failure."

_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)
_PHONE_STRIP_RE = re.compile(r"[\s().-]+")
_PHONE_RE = re.compile(r"^\+?[1-9]\d{6,14}$")

_SELECT_SQL = (
    f"SELECT {', '.join(quote_identifier(column) for column in PUBLIC_COLUMNS)} "
    "FROM mock_messages"
)


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    record = {column: row[column] for column in PUBLIC_COLUMNS}
    record["simulated"] = bool(record["simulated"])
    return record


def _normalize_recipient(channel: str, recipient: Any) -> str:
    if not isinstance(recipient, str):
        raise ToolValidationError("invalid_recipient", "Recipient must be a text value.")
    normalized = recipient.strip()
    if not normalized or len(normalized) > MAX_RECIPIENT_LENGTH:
        raise ToolValidationError(
            "invalid_recipient", "Recipient must be a non-empty valid address or phone number."
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in normalized):
        raise ToolValidationError(
            "invalid_recipient", "Recipient contains unsupported control characters."
        )

    if channel == "email":
        if ".." in normalized or normalized.startswith(".") or "@" not in normalized:
            raise ToolValidationError(
                "invalid_recipient", "Recipient must be a valid email address."
            )
        local_part, _, domain_part = normalized.rpartition("@")
        if (
            not local_part
            or local_part.endswith(".")
            or len(local_part) > 64
            or not domain_part
            or len(domain_part) > 253
            or not _EMAIL_RE.fullmatch(normalized)
        ):
            raise ToolValidationError(
                "invalid_recipient", "Recipient must be a valid email address."
            )
        return normalized.lower()

    compact = _PHONE_STRIP_RE.sub("", normalized)
    if not _PHONE_RE.fullmatch(compact):
        raise ToolValidationError(
            "invalid_recipient",
            "Recipient for sms/whatsapp must be a phone number with 7-15 digits and an optional leading '+'.",
        )
    return compact


def _dedupe_key(channel: str, recipient: str, subject: str, body: str) -> str:
    payload = "\x1f".join((channel, recipient.lower(), subject, body))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_columns(columns: Any) -> list[str]:
    if columns is None:
        return list(SEARCHABLE_COLUMNS)
    if isinstance(columns, (str, bytes)) or not isinstance(columns, (list, tuple)):
        raise ToolValidationError(
            "invalid_column", "Search columns must be a list of approved message columns."
        )
    if not columns:
        raise ToolValidationError(
            "invalid_column", "At least one approved search column must be provided."
        )
    resolved: list[str] = []
    for column in columns:
        if not isinstance(column, str) or column not in SEARCHABLE_COLUMNS:
            raise ToolValidationError(
                "invalid_column", "One or more search columns are not approved for messages."
            )
        if column in resolved:
            raise ToolValidationError(
                "invalid_column", "Search columns must not contain duplicates."
            )
        resolved.append(column)
    return resolved


def _resolve_filters(filters: Any) -> dict[str, str]:
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise ToolValidationError(
            "invalid_filter_value",
            "Filters must be an object of approved column names to scalar values.",
        )
    for key in filters:
        if not isinstance(key, str) or key not in FILTERABLE_COLUMNS:
            raise ToolValidationError(
                "invalid_filter_column",
                "One or more filter columns are not approved for messages.",
            )
    resolved: dict[str, str] = {}
    if "status" in filters:
        resolved["status"] = validate_enum(
            filters["status"],
            MESSAGE_STATUSES,
            code="invalid_filter_value",
            label="Filter 'status'",
        )
    if "channel" in filters:
        resolved["channel"] = validate_enum(
            filters["channel"],
            CHANNELS,
            code="invalid_filter_value",
            label="Filter 'channel'",
        )
    return resolved


def _query_messages(
    query: Any,
    columns: Any,
    filters: Any,
    limit: Any,
    offset: Any,
    *,
    list_all: bool,
    db_path: str | Path | None,
) -> dict[str, Any]:
    try:
        normalized_query = validate_query(query)
        resolved_columns = _resolve_columns(columns)
        resolved_filters = _resolve_filters(filters)
        limit, offset = validate_pagination(limit, offset)
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path) as connection:
            where_clauses: list[str] = []
            params: list[Any] = []

            if not list_all:
                if not normalized_query and not resolved_filters:
                    return success(
                        {
                            "records": [],
                            "count": 0,
                            "limit": limit,
                            "offset": offset,
                            "has_more": False,
                            "query": normalized_query,
                            "search_columns": resolved_columns,
                            "filters": resolved_filters,
                            "simulated": True,
                            "mock_backend": "local_sqlite",
                        }
                    )
                if normalized_query:
                    where_clauses.append(text_match_clause(tuple(resolved_columns)))
                    params.extend([normalized_query] * len(resolved_columns))

            for column, value in resolved_filters.items():
                where_clauses.append(f"{quote_identifier(column)} = ?")
                params.append(value)

            select_sql = _SELECT_SQL
            if where_clauses:
                select_sql += " WHERE " + " AND ".join(where_clauses)
            select_sql += " ORDER BY message_id ASC LIMIT ? OFFSET ?"
            params.extend([limit + 1, offset])
            rows = connection.execute(select_sql, params).fetchall()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    has_more = len(rows) > limit
    records = [_row_to_message(row) for row in rows[:limit]]
    return success(
        {
            "records": records,
            "count": len(records),
            "limit": limit,
            "offset": offset,
            "has_more": has_more,
            "query": normalized_query,
            "search_columns": resolved_columns,
            "filters": resolved_filters,
            "simulated": True,
            "mock_backend": "local_sqlite",
        }
    )


def prepare_message(
    channel: str,
    recipient: str,
    subject: str,
    body: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and store a pending simulated message.

    The message is not delivered. Identical content (same normalized channel,
    recipient, subject and body) is rejected as a duplicate.
    """
    try:
        normalized_channel = validate_enum(
            channel, CHANNELS, code="invalid_channel", label="Channel"
        )
        normalized_recipient = _normalize_recipient(normalized_channel, recipient)
        normalized_subject = validate_text(
            subject,
            code="invalid_subject",
            label="Subject",
            max_len=MAX_SUBJECT_LENGTH,
        )
        normalized_body = validate_text(
            body,
            code="invalid_body",
            label="Message body",
            max_len=MAX_BODY_LENGTH,
            allow_newlines=True,
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    dedupe_key = _dedupe_key(
        normalized_channel, normalized_recipient, normalized_subject, normalized_body
    )
    try:
        with open_tool_store(db_path, write=True) as connection:
            existing = connection.execute(
                "SELECT message_id FROM mock_messages WHERE dedupe_key = ? LIMIT 1",
                (dedupe_key,),
            ).fetchone()
            if existing is not None:
                raise ToolValidationError(
                    "duplicate_message",
                    "An identical message has already been prepared.",
                )
            message_id = next_sequential_id(
                connection,
                table="mock_messages",
                column="message_id",
                prefix="MSG-",
            )
            timestamp = now_iso()
            connection.execute(
                """
                INSERT INTO mock_messages (
                    message_id, channel, recipient, subject, body, status,
                    simulated, dedupe_key, attempt_count, created_at,
                    updated_at, sent_at, failure_reason
                ) VALUES (?, ?, ?, ?, ?, 'pending', 1, ?, 0, ?, ?, NULL, NULL)
                """,
                (
                    message_id,
                    normalized_channel,
                    normalized_recipient,
                    normalized_subject,
                    normalized_body,
                    dedupe_key,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                f"{_SELECT_SQL} WHERE message_id = ?", (message_id,)
            ).fetchone()
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)
    except sqlite3.IntegrityError:
        return invalid_input(
            "duplicate_message", "An identical message has already been prepared."
        )
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    assert row is not None
    return success(
        {
            "message": _row_to_message(row),
            "simulated": True,
            "delivery": "not_sent",
            "mock_backend": "local_sqlite",
        }
    )


def send_message(
    message_id: str,
    *,
    simulate_failure: bool = False,
    failure_reason: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Simulate delivery of a pending message through the local mock backend.

    No external channel is contacted and no real message is sent. A pending
    message becomes ``sent`` or (when ``simulate_failure=True``) ``failed``.
    Already processed messages are rejected to prevent duplicate delivery.
    """
    try:
        normalized_id = validate_record_id(
            message_id, code="invalid_message_id", label="Message ID"
        )
        if not isinstance(simulate_failure, bool):
            raise ToolValidationError(
                "invalid_failure_mode", "simulate_failure must be a boolean."
            )
        if simulate_failure:
            normalized_reason = (
                DEFAULT_FAILURE_REASON
                if failure_reason is None
                else validate_text(
                    failure_reason,
                    code="invalid_failure_reason",
                    label="Failure reason",
                    max_len=MAX_FAILURE_REASON_LENGTH,
                )
            )
        elif failure_reason is not None:
            raise ToolValidationError(
                "invalid_failure_reason",
                "failure_reason may only be supplied when simulate_failure is true.",
            )
        else:
            normalized_reason = None
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path, write=True) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE message_id = ?", (normalized_id,)
            ).fetchone()
            if row is None:
                raise ToolNotFoundError(
                    "message_not_found", "No message was found with that ID."
                )
            if row["status"] == "sent":
                raise ToolValidationError(
                    "message_already_sent",
                    "This message has already been processed by the simulated delivery backend.",
                )
            if row["status"] == "failed":
                raise ToolValidationError(
                    "message_already_failed",
                    "This failed message has already been processed and cannot be delivered again.",
                )

            timestamp = now_iso()
            if simulate_failure:
                connection.execute(
                    """
                    UPDATE mock_messages
                    SET status = 'failed', attempt_count = attempt_count + 1,
                        updated_at = ?, sent_at = NULL, failure_reason = ?
                    WHERE message_id = ?
                    """,
                    (timestamp, normalized_reason, normalized_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE mock_messages
                    SET status = 'sent', attempt_count = attempt_count + 1,
                        updated_at = ?, sent_at = ?, failure_reason = NULL
                    WHERE message_id = ?
                    """,
                    (timestamp, timestamp, normalized_id),
                )
            updated = connection.execute(
                f"{_SELECT_SQL} WHERE message_id = ?", (normalized_id,)
            ).fetchone()
    except ToolNotFoundError as exc:
        return not_found(exc.code, exc.message)
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    assert updated is not None
    return success(
        {
            "message": _row_to_message(updated),
            "simulated": True,
            "delivery": "simulated",
            "mock_backend": "local_sqlite",
        }
    )


def get_message(
    message_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve one simulated message by its message ID."""
    try:
        normalized_id = validate_record_id(
            message_id, code="invalid_message_id", label="Message ID"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE message_id = ?", (normalized_id,)
            ).fetchone()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    if row is None:
        return not_found("message_not_found", "No message was found with that ID.")
    return success(
        {
            "message": _row_to_message(row),
            "simulated": True,
            "mock_backend": "local_sqlite",
        }
    )


def search_messages(
    query: str = "",
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search simulated messages by literal substring and optional filters.

    An empty query without filters returns ``ok`` with no records. Filters
    (``status``, ``channel``) can be used alone.
    """
    return _query_messages(
        query,
        columns,
        filters,
        limit,
        offset,
        list_all=False,
        db_path=db_path,
    )


def list_messages(
    *,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """List simulated messages in message-ID order with optional filters."""
    return _query_messages(
        "",
        None,
        filters,
        limit,
        offset,
        list_all=True,
        db_path=db_path,
    )


@tool
def prepare_mock_message(
    channel: str,
    recipient: str,
    subject: str,
    body: str,
) -> str:
    """Prepare and validate a simulated message (email, sms or whatsapp).

    Stores a pending row in the local mock outbox; does NOT send anything.
    Rejects invalid recipients/subjects/bodies and identical duplicate
    messages. Returns a JSON envelope using the configured mock tool store
    (SMB19_TOOLS_DB_PATH or data/smb19_tools.db).
    """
    return json.dumps(
        prepare_message(channel, recipient, subject, body), ensure_ascii=False
    )


@tool
def send_mock_message(
    message_id: str,
    simulate_failure: bool = False,
    failure_reason: str | None = None,
) -> str:
    """Simulate delivery of a pending message through the local mock backend.

    Does NOT contact email/SMS/WhatsApp providers and sends no real message.
    Marks the message sent, or failed when simulate_failure is true. Returns a
    JSON envelope that clearly marks the delivery as simulated.
    """
    return json.dumps(
        send_message(
            message_id,
            simulate_failure=simulate_failure,
            failure_reason=failure_reason,
        ),
        ensure_ascii=False,
    )


@tool
def get_mock_message(message_id: str) -> str:
    """Retrieve one simulated message by ID from the local mock outbox.

    Returns a JSON envelope with the message and its pending/sent/failed
    status. Uses the configured local mock tool store.
    """
    return json.dumps(get_message(message_id), ensure_ascii=False)


@tool
def search_mock_messages(
    query: str = "",
    columns: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """Search simulated messages by case-insensitive literal text.

    Approved search columns are recipient, subject and body. Optional filters
    are status (pending/sent/failed) and channel (email/sms/whatsapp). Returns
    a JSON envelope; an empty query with no filters returns no records.
    """
    return json.dumps(
        search_messages(
            query,
            columns=columns,
            filters=filters,
            limit=limit,
            offset=offset,
        ),
        ensure_ascii=False,
    )


@tool
def list_mock_messages(
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """List simulated messages with optional status/channel filters.

    Results are ordered by message ID and bounded by limit (1-100) and offset.
    Returns a JSON envelope from the configured local mock tool store.
    """
    return json.dumps(
        list_messages(filters=filters, limit=limit, offset=offset),
        ensure_ascii=False,
    )
