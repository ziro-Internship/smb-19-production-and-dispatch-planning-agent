"""Local mock SQLite store and shared helpers for the Day 7 tools.

This module is intentionally separate from the Day 6 manufacturing database
(``app/database.py`` / ``data/smb19.db``). The manufacturing database remains a
read-only 20-table view of the synthetic CSV dataset. Day 7 tools need local
mutable state for simulated operations, so they use a small separate SQLite
store containing only these four tables:

- ``mock_messages``          simulated message outbox
- ``mock_payments``          simulated payment records
- ``mock_calendar_events``   local planning calendar events
- ``mock_documents``         local document metadata registry

Important properties:
- The 20-table manufacturing schema and source CSV files are never modified.
- No external services are contacted: no email/SMS/WhatsApp gateways, no
  payment processors and no external calendars.
- Every message and payment record is explicitly stored as simulated.
- The mock store path is configurable via an explicit ``db_path`` argument,
  the ``SMB19_TOOLS_DB_PATH`` environment variable, or the default
  ``data/smb19_tools.db``. Local ``*.db`` files are git-ignored.
- The document metadata registry validates file references relative to a
  configurable documents directory (``documents_dir`` argument,
  ``SMB19_DOCUMENTS_DIR`` or default ``data/documents``). File contents are
  never read into responses.

The store schema is created automatically with ``CREATE TABLE IF NOT EXISTS``
on first use. All SQL values are passed as parameters; identifiers are fixed
in this module or come from trusted allowlists and are quoted.
"""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.database import DEFAULT_DATA_DIR, quote_identifier

ROOT = DEFAULT_DATA_DIR.parent
DEFAULT_TOOL_DB_PATH = DEFAULT_DATA_DIR / "smb19_tools.db"
TOOL_DB_PATH_ENV_VAR = "SMB19_TOOLS_DB_PATH"
DEFAULT_DOCUMENTS_DIR = DEFAULT_DATA_DIR / "documents"
DOCUMENTS_DIR_ENV_VAR = "SMB19_DOCUMENTS_DIR"

DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_OFFSET = 1_000_000
MAX_QUERY_LENGTH = 200

STORAGE_ERROR_MESSAGE = "The local mock tool store could not be accessed."
INVALID_STORE_PATH_MESSAGE = "The configured mock tool store path is invalid."
INVALID_DOCUMENTS_DIR_MESSAGE = "The configured documents directory is invalid."

STORE_TABLES: tuple[str, ...] = (
    "mock_messages",
    "mock_payments",
    "mock_calendar_events",
    "mock_documents",
)

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS mock_messages (
        message_id TEXT PRIMARY KEY,
        channel TEXT NOT NULL CHECK (channel IN ('email', 'sms', 'whatsapp')),
        recipient TEXT NOT NULL,
        subject TEXT NOT NULL,
        body TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('pending', 'sent', 'failed')),
        simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
        dedupe_key TEXT NOT NULL UNIQUE,
        attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        sent_at TEXT,
        failure_reason TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mock_messages_status_channel
    ON mock_messages (status, channel)
    """,
    """
    CREATE TABLE IF NOT EXISTS mock_payments (
        payment_id TEXT PRIMARY KEY,
        payment_reference TEXT NOT NULL COLLATE NOCASE UNIQUE,
        payee TEXT NOT NULL,
        amount_minor INTEGER NOT NULL CHECK (amount_minor > 0),
        currency TEXT NOT NULL CHECK (currency IN ('INR', 'USD', 'EUR', 'GBP', 'JPY')),
        description TEXT,
        status TEXT NOT NULL
            CHECK (status IN ('pending', 'processing', 'completed', 'failed', 'cancelled')),
        simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT,
        status_note TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mock_payments_status_currency
    ON mock_payments (status, currency)
    """,
    """
    CREATE TABLE IF NOT EXISTS mock_calendar_events (
        event_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        event_type TEXT NOT NULL
            CHECK (event_type IN ('production', 'dispatch', 'maintenance',
                                  'quality_check', 'meeting', 'other')),
        start_at TEXT NOT NULL,
        end_at TEXT NOT NULL,
        location TEXT,
        notes TEXT,
        status TEXT NOT NULL
            CHECK (status IN ('scheduled', 'completed', 'cancelled')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        cancelled_at TEXT,
        cancellation_reason TEXT,
        CHECK (end_at > start_at)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mock_calendar_events_time
    ON mock_calendar_events (start_at, end_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS mock_documents (
        document_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        document_type TEXT NOT NULL
            CHECK (document_type IN ('purchase_order', 'invoice', 'production_report',
                                     'dispatch_note', 'quality_report',
                                     'inventory_report', 'other')),
        category TEXT NOT NULL
            CHECK (category IN ('commercial', 'production', 'logistics',
                                'quality', 'inventory', 'other')),
        reference TEXT NOT NULL COLLATE NOCASE UNIQUE,
        file_path TEXT,
        file_verified INTEGER NOT NULL DEFAULT 0 CHECK (file_verified IN (0, 1)),
        file_size_bytes INTEGER,
        file_verified_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mock_documents_type_category
    ON mock_documents (document_type, category)
    """,
)

_REFERENCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{2,63}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ToolValidationError(Exception):
    """A safe validation/conflict error mapped to an ``invalid_input`` envelope."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ToolNotFoundError(Exception):
    """A safe missing-record error mapped to a ``not_found`` envelope."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def success(data: dict[str, Any]) -> dict[str, Any]:
    """Build a successful Day 6-compatible result envelope."""
    return {"ok": True, "status": "ok", "data": data, "error": None}


def failure(
    status: str,
    code: str,
    message: str,
    *,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured failure envelope."""
    return {
        "ok": False,
        "status": status,
        "data": data,
        "error": {"code": code, "message": message},
    }


def invalid_input(code: str, message: str) -> dict[str, Any]:
    return failure("invalid_input", code, message)


def not_found(code: str, message: str) -> dict[str, Any]:
    return failure("not_found", code, message)


def database_error(
    code: str = "storage_error",
    message: str = STORAGE_ERROR_MESSAGE,
) -> dict[str, Any]:
    return failure("database_error", code, message)


def _resolve_path(
    value: str | Path | None,
    *,
    env_var: str,
    default: Path,
    label: str,
) -> Path:
    if value is not None:
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{label} must not be empty")
        if not isinstance(value, (str, Path)):
            raise ValueError(f"{label} must be a path or string")
        return Path(value).expanduser()
    env_value = os.getenv(env_var, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return default


def resolve_tool_db_path(db_path: str | Path | None = None) -> Path:
    """Return the local mock tool store path.

    Precedence: explicit ``db_path``, ``SMB19_TOOLS_DB_PATH``, then the default
    ``data/smb19_tools.db``.
    """
    return _resolve_path(
        db_path,
        env_var=TOOL_DB_PATH_ENV_VAR,
        default=DEFAULT_TOOL_DB_PATH,
        label="db_path",
    )


def resolve_documents_dir(documents_dir: str | Path | None = None) -> Path:
    """Return the root directory used to verify document file references.

    Precedence: explicit ``documents_dir``, ``SMB19_DOCUMENTS_DIR``, then the
    default ``data/documents``.
    """
    return _resolve_path(
        documents_dir,
        env_var=DOCUMENTS_DIR_ENV_VAR,
        default=DEFAULT_DOCUMENTS_DIR,
        label="documents_dir",
    )


def _ensure_schema(connection: sqlite3.Connection) -> None:
    existing = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    if set(STORE_TABLES) <= existing:
        return
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in _SCHEMA_STATEMENTS:
            connection.execute(statement)
        connection.execute("COMMIT")
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise


@contextmanager
def open_tool_store(
    db_path: str | Path | None = None,
    *,
    write: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Open the separate local mock store, creating its four tables if needed.

    With ``write=True`` the block runs inside ``BEGIN IMMEDIATE`` and commits
    on normal exit or rolls back on any exception. Read operations use
    autocommit and never modify tool records.
    """
    path = resolve_tool_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        _ensure_schema(connection)
        if write:
            connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
            if write:
                connection.execute("COMMIT")
        except Exception:
            if write and connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()


def now_iso() -> str:
    """Current UTC timestamp in the project's ``YYYY-MM-DDTHH:MM:SS`` format."""
    return (
        datetime.now(timezone.utc)
        .replace(tzinfo=None, microsecond=0)
        .strftime("%Y-%m-%dT%H:%M:%S")
    )


def validate_text(
    value: Any,
    *,
    code: str,
    label: str,
    min_len: int = 1,
    max_len: int,
    allow_newlines: bool = False,
) -> str:
    """Validate and trim caller text without echoing the value in errors."""
    if not isinstance(value, str):
        raise ToolValidationError(code, f"{label} must be a text value.")
    normalized = value.strip()
    if len(normalized) < min_len:
        if min_len == 1:
            raise ToolValidationError(code, f"{label} must not be empty.")
        raise ToolValidationError(
            code, f"{label} must be at least {min_len} characters long."
        )
    if len(normalized) > max_len:
        raise ToolValidationError(
            code, f"{label} must be at most {max_len} characters long."
        )
    for character in normalized:
        codepoint = ord(character)
        if codepoint == 0 or codepoint == 127:
            raise ToolValidationError(
                code, f"{label} contains unsupported control characters."
            )
        if codepoint < 32 and not (
            allow_newlines and character in "\n\r\t"
        ):
            raise ToolValidationError(
                code, f"{label} contains unsupported control characters."
            )
    return normalized


def validate_enum(
    value: Any,
    allowed: tuple[str, ...],
    *,
    code: str,
    label: str,
) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ToolValidationError(
            code, f"{label} must be one of: {', '.join(allowed)}."
        )
    return value


def validate_record_id(value: Any, *, code: str, label: str) -> str:
    """Validate an opaque record ID accepted by lookup/update operations."""
    if not isinstance(value, str):
        raise ToolValidationError(code, f"{label} must be a text value.")
    normalized = value.strip()
    if not _RECORD_ID_RE.fullmatch(normalized):
        raise ToolValidationError(
            code,
            f"{label} must be 1-64 characters using letters, digits, '_' or '-'.",
        )
    return normalized


def validate_reference(value: Any, *, code: str, label: str) -> str:
    """Validate a human-readable business reference (payment/document)."""
    if not isinstance(value, str):
        raise ToolValidationError(code, f"{label} must be a text value.")
    normalized = value.strip()
    if not _REFERENCE_RE.fullmatch(normalized) or ".." in normalized:
        raise ToolValidationError(
            code,
            f"{label} must be 3-64 characters using letters, digits, '.', '_', "
            "'/' or '-', starting with a letter or digit, with no '..'.",
        )
    return normalized


def validate_query(query: Any, *, max_length: int = MAX_QUERY_LENGTH) -> str:
    if not isinstance(query, str):
        raise ToolValidationError("invalid_query", "Search query must be a text value.")
    normalized = query.strip()
    if len(normalized) > max_length or "\x00" in normalized:
        raise ToolValidationError(
            "invalid_query",
            f"Search query must be at most {max_length} characters and contain no null bytes.",
        )
    return normalized


def validate_pagination(limit: Any, offset: Any) -> tuple[int, int]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIMIT):
        raise ToolValidationError(
            "invalid_limit",
            f"Limit must be an integer between 1 and {MAX_LIMIT}.",
        )
    if isinstance(offset, bool) or not isinstance(offset, int) or not (0 <= offset <= MAX_OFFSET):
        raise ToolValidationError(
            "invalid_offset",
            f"Offset must be an integer between 0 and {MAX_OFFSET}.",
        )
    return limit, offset


def validate_datetime(value: Any, *, code: str, label: str) -> str:
    """Validate ``YYYY-MM-DDTHH:MM:SS`` with real calendar/time checking."""
    if not isinstance(value, str) or not _DATETIME_RE.fullmatch(value):
        raise ToolValidationError(
            code, f"{label} must use the format YYYY-MM-DDTHH:MM:SS."
        )
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        raise ToolValidationError(
            code, f"{label} must be a valid calendar date and time."
        ) from None
    return value


def validate_date(value: Any, *, code: str, label: str) -> str:
    """Validate ``YYYY-MM-DD`` with real calendar checking."""
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise ToolValidationError(code, f"{label} must use the format YYYY-MM-DD.")
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise ToolValidationError(
            code, f"{label} must be a valid calendar date."
        ) from None
    return value


def text_match_clause(columns: tuple[str, ...]) -> str:
    """Build a parameterized case-insensitive literal substring OR clause."""
    conditions = [
        f"instr(LOWER(CAST({quote_identifier(column)} AS TEXT)), LOWER(?)) > 0"
        for column in columns
    ]
    return "(" + " OR ".join(conditions) + ")"


def next_sequential_id(
    connection: sqlite3.Connection,
    *,
    table: str,
    column: str,
    prefix: str,
    width: int = 6,
) -> str:
    """Return the next zero-padded ID for a trusted table/column/prefix."""
    q_table = quote_identifier(table)
    q_column = quote_identifier(column)
    row = connection.execute(
        f"SELECT COALESCE(MAX(CAST(SUBSTR({q_column}, ?) AS INTEGER)), 0) + 1 "
        f"FROM {q_table} WHERE {q_column} LIKE ?",
        (len(prefix) + 1, f"{prefix}%"),
    ).fetchone()
    return f"{prefix}{int(row[0]):0{width}d}"
