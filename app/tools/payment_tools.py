"""Simulated payment tools backed by the separate local mock SQLite store.

No real payment gateway is contacted and no money moves. Payments are local
``mock_payments`` rows with a ``simulated`` flag fixed to true. The API only
accepts a payee, a minor-unit integer amount, an allowlisted currency, a
business reference and an optional description. It deliberately has no fields
for card numbers, CVVs, passwords or banking credentials.

Layers:
- Core Python functions: :func:`create_payment`, :func:`get_payment`,
  :func:`search_payments`, :func:`list_payments`,
  :func:`update_payment_status`.
- Optional LangChain wrappers returning JSON envelopes:
  :func:`create_simulated_payment`, :func:`get_simulated_payment`,
  :func:`search_simulated_payments`, :func:`list_simulated_payments`,
  :func:`update_simulated_payment_status`.

Results use the Day 6-compatible envelope. These tools are standalone and are
not added to ``app.tools.TOOLS`` or wired into the graph/API.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.database import quote_identifier
from app.mock_store import (
    DEFAULT_LIMIT,
    INVALID_STORE_PATH_MESSAGE,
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
    validate_reference,
    validate_text,
)

CURRENCIES = ("INR", "USD", "EUR", "GBP", "JPY")
PAYMENT_STATUSES = ("pending", "processing", "completed", "failed", "cancelled")
ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "pending": ("processing", "failed", "cancelled"),
    "processing": ("completed", "failed", "cancelled"),
    "completed": (),
    "failed": (),
    "cancelled": (),
}
SEARCHABLE_COLUMNS = ("payment_reference", "payee", "description")
FILTERABLE_COLUMNS = ("status", "currency")
PUBLIC_COLUMNS = (
    "payment_id",
    "payment_reference",
    "payee",
    "amount_minor",
    "currency",
    "description",
    "status",
    "simulated",
    "created_at",
    "updated_at",
    "completed_at",
    "status_note",
)

MAX_AMOUNT_MINOR = 1_000_000_000_000
MAX_PAYEE_LENGTH = 200
MAX_DESCRIPTION_LENGTH = 500
MAX_STATUS_NOTE_LENGTH = 500

_SELECT_SQL = (
    f"SELECT {', '.join(quote_identifier(column) for column in PUBLIC_COLUMNS)} "
    "FROM mock_payments"
)


def _row_to_payment(row: sqlite3.Row) -> dict[str, Any]:
    record = {column: row[column] for column in PUBLIC_COLUMNS}
    record["simulated"] = bool(record["simulated"])
    return record


def _validate_amount_minor(value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (1 <= value <= MAX_AMOUNT_MINOR)
    ):
        raise ToolValidationError(
            "invalid_amount",
            f"Amount must be a positive integer in minor units between 1 and {MAX_AMOUNT_MINOR}.",
        )
    return value


def _validate_description(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolValidationError(
            "invalid_description", "Description must be a text value or null."
        )
    if not value.strip():
        return None
    return validate_text(
        value,
        code="invalid_description",
        label="Description",
        max_len=MAX_DESCRIPTION_LENGTH,
        allow_newlines=True,
    )


def _resolve_columns(columns: Any) -> list[str]:
    if columns is None:
        return list(SEARCHABLE_COLUMNS)
    if isinstance(columns, (str, bytes)) or not isinstance(columns, (list, tuple)):
        raise ToolValidationError(
            "invalid_column", "Search columns must be a list of approved payment columns."
        )
    if not columns:
        raise ToolValidationError(
            "invalid_column", "At least one approved search column must be provided."
        )
    resolved: list[str] = []
    for column in columns:
        if not isinstance(column, str) or column not in SEARCHABLE_COLUMNS:
            raise ToolValidationError(
                "invalid_column", "One or more search columns are not approved for payments."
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
                "One or more filter columns are not approved for payments.",
            )
    resolved: dict[str, str] = {}
    if "status" in filters:
        resolved["status"] = validate_enum(
            filters["status"],
            PAYMENT_STATUSES,
            code="invalid_filter_value",
            label="Filter 'status'",
        )
    if "currency" in filters:
        resolved["currency"] = validate_enum(
            filters["currency"],
            CURRENCIES,
            code="invalid_filter_value",
            label="Filter 'currency'",
        )
    return resolved


def _query_payments(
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
            select_sql += " ORDER BY payment_id ASC LIMIT ? OFFSET ?"
            params.extend([limit + 1, offset])
            rows = connection.execute(select_sql, params).fetchall()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    has_more = len(rows) > limit
    records = [_row_to_payment(row) for row in rows[:limit]]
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


def create_payment(
    payee: str,
    amount_minor: int,
    currency: str,
    reference: str,
    *,
    description: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a pending simulated payment record.

    ``amount_minor`` is a positive integer in the currency's minor unit (for
    example paise for INR or cents for USD). No gateway is called, no money
    moves, and payment references are unique case-insensitively.
    """
    try:
        normalized_payee = validate_text(
            payee,
            code="invalid_payee",
            label="Payee",
            max_len=MAX_PAYEE_LENGTH,
        )
        normalized_amount = _validate_amount_minor(amount_minor)
        normalized_currency = validate_enum(
            currency, CURRENCIES, code="invalid_currency", label="Currency"
        )
        normalized_reference = validate_reference(
            reference, code="invalid_reference", label="Payment reference"
        )
        normalized_description = _validate_description(description)
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path, write=True) as connection:
            existing = connection.execute(
                "SELECT payment_id FROM mock_payments "
                "WHERE payment_reference = ? COLLATE NOCASE LIMIT 1",
                (normalized_reference,),
            ).fetchone()
            if existing is not None:
                raise ToolValidationError(
                    "duplicate_payment_reference",
                    "A payment with this reference already exists.",
                )
            payment_id = next_sequential_id(
                connection,
                table="mock_payments",
                column="payment_id",
                prefix="PAY-",
            )
            timestamp = now_iso()
            connection.execute(
                """
                INSERT INTO mock_payments (
                    payment_id, payment_reference, payee, amount_minor,
                    currency, description, status, simulated, created_at,
                    updated_at, completed_at, status_note
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 1, ?, ?, NULL, NULL)
                """,
                (
                    payment_id,
                    normalized_reference,
                    normalized_payee,
                    normalized_amount,
                    normalized_currency,
                    normalized_description,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                f"{_SELECT_SQL} WHERE payment_id = ?", (payment_id,)
            ).fetchone()
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)
    except sqlite3.IntegrityError:
        return invalid_input(
            "duplicate_payment_reference",
            "A payment with this reference already exists.",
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
            "payment": _row_to_payment(row),
            "simulated": True,
            "gateway": "local_mock",
            "mock_backend": "local_sqlite",
        }
    )


def get_payment(
    payment_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve one simulated payment by payment ID."""
    try:
        normalized_id = validate_record_id(
            payment_id, code="invalid_payment_id", label="Payment ID"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE payment_id = ?", (normalized_id,)
            ).fetchone()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    if row is None:
        return not_found("payment_not_found", "No payment was found with that ID.")
    return success(
        {
            "payment": _row_to_payment(row),
            "simulated": True,
            "gateway": "local_mock",
            "mock_backend": "local_sqlite",
        }
    )


def search_payments(
    query: str = "",
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search simulated payments by literal text and optional filters.

    Searchable columns are payment_reference, payee and description. Filters
    are status and currency. An empty query without filters returns no
    records; filters may be used alone.
    """
    return _query_payments(
        query,
        columns,
        filters,
        limit,
        offset,
        list_all=False,
        db_path=db_path,
    )


def list_payments(
    *,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """List simulated payments in payment-ID order with optional filters."""
    return _query_payments(
        "",
        None,
        filters,
        limit,
        offset,
        list_all=True,
        db_path=db_path,
    )


def update_payment_status(
    payment_id: str,
    new_status: str,
    *,
    note: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update a simulated payment's status using enforced transitions.

    Allowed transitions: pending -> processing/failed/cancelled;
    processing -> completed/failed/cancelled. Completed, failed and cancelled
    are terminal. No external gateway is contacted.
    """
    try:
        normalized_id = validate_record_id(
            payment_id, code="invalid_payment_id", label="Payment ID"
        )
        normalized_status = validate_enum(
            new_status,
            PAYMENT_STATUSES,
            code="invalid_status",
            label="Payment status",
        )
        normalized_note = (
            None
            if note is None
            else validate_text(
                note,
                code="invalid_status_note",
                label="Status note",
                max_len=MAX_STATUS_NOTE_LENGTH,
                allow_newlines=True,
            )
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path, write=True) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE payment_id = ?", (normalized_id,)
            ).fetchone()
            if row is None:
                raise ToolNotFoundError(
                    "payment_not_found", "No payment was found with that ID."
                )
            current_status = row["status"]
            if normalized_status == current_status:
                raise ToolValidationError(
                    "invalid_status_transition",
                    f"Payment is already in status '{current_status}'.",
                )
            if normalized_status not in ALLOWED_TRANSITIONS[current_status]:
                raise ToolValidationError(
                    "invalid_status_transition",
                    f"Payment status cannot transition from '{current_status}' to '{normalized_status}'.",
                )

            timestamp = now_iso()
            completed_at = (
                timestamp if normalized_status == "completed" else row["completed_at"]
            )
            connection.execute(
                """
                UPDATE mock_payments
                SET status = ?, updated_at = ?, completed_at = ?, status_note = ?
                WHERE payment_id = ?
                """,
                (
                    normalized_status,
                    timestamp,
                    completed_at,
                    normalized_note,
                    normalized_id,
                ),
            )
            updated = connection.execute(
                f"{_SELECT_SQL} WHERE payment_id = ?", (normalized_id,)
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
            "payment": _row_to_payment(updated),
            "simulated": True,
            "gateway": "local_mock",
            "mock_backend": "local_sqlite",
        }
    )


@tool
def create_simulated_payment(
    payee: str,
    amount_minor: int,
    currency: str,
    reference: str,
    description: str | None = None,
) -> str:
    """Create a simulated payment record in the local mock store.

    Does NOT contact any payment gateway and never moves money. ``amount_minor``
    is a positive integer in minor units; currency is one of INR, USD, EUR, GBP,
    JPY. Reference is a unique business reference. Never supply card numbers,
    CVVs, passwords or banking credentials. Returns a JSON envelope.
    """
    return json.dumps(
        create_payment(
            payee,
            amount_minor,
            currency,
            reference,
            description=description,
        ),
        ensure_ascii=False,
    )


@tool
def get_simulated_payment(payment_id: str) -> str:
    """Retrieve one simulated payment by ID from the local mock store.

    Returns a JSON envelope marked simulated; no gateway is contacted.
    """
    return json.dumps(get_payment(payment_id), ensure_ascii=False)


@tool
def search_simulated_payments(
    query: str = "",
    columns: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """Search simulated payments by literal text.

    Approved columns are payment_reference, payee and description. Optional
    filters are status and currency. Returns a JSON envelope from the local
    mock store; empty query with no filters returns no records.
    """
    return json.dumps(
        search_payments(
            query,
            columns=columns,
            filters=filters,
            limit=limit,
            offset=offset,
        ),
        ensure_ascii=False,
    )


@tool
def list_simulated_payments(
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """List simulated payments with optional status/currency filters.

    Results are ordered by payment ID with bounded limit (1-100) and offset.
    Returns a JSON envelope from the local mock store.
    """
    return json.dumps(
        list_payments(filters=filters, limit=limit, offset=offset),
        ensure_ascii=False,
    )


@tool
def update_simulated_payment_status(
    payment_id: str,
    new_status: str,
    note: str | None = None,
) -> str:
    """Update a simulated payment status with enforced transitions.

    No gateway is contacted and no money moves. Allowed transitions are
    pending -> processing/failed/cancelled and processing -> completed/failed/
    cancelled; completed, failed and cancelled are terminal. Returns a JSON
    envelope.
    """
    return json.dumps(
        update_payment_status(payment_id, new_status, note=note),
        ensure_ascii=False,
    )
