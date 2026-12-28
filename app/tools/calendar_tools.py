"""Local planning-calendar tools backed by the separate mock SQLite store.

Events live in ``mock_calendar_events`` and never sync with external calendar
services. Date/times use the fixed naive format ``YYYY-MM-DDTHH:MM:SS`` and
are compared lexicographically, so callers should treat them as one consistent
timezone (UTC is recommended). Scheduling conflicts are detected between
overlapping ``scheduled`` events; adjacent events are allowed.

Layers:
- Core Python functions: :func:`create_event`, :func:`get_event`,
  :func:`search_events`, :func:`list_events`, :func:`update_event`,
  :func:`cancel_event`.
- Optional LangChain wrappers returning JSON envelopes:
  :func:`create_planning_event`, :func:`get_calendar_event`,
  :func:`search_calendar_events`, :func:`list_calendar_events`,
  :func:`update_calendar_event`, :func:`cancel_calendar_event`.

These tools are standalone and are not added to ``app.tools.TOOLS`` or wired
into the graph/API.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timedelta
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
    validate_date,
    validate_datetime,
    validate_enum,
    validate_pagination,
    validate_query,
    validate_record_id,
    validate_text,
)

EVENT_TYPES = (
    "production",
    "dispatch",
    "maintenance",
    "quality_check",
    "meeting",
    "other",
)
EVENT_STATUSES = ("scheduled", "completed", "cancelled")
SEARCHABLE_COLUMNS = ("title", "location", "notes", "event_type")
FILTERABLE_COLUMNS = ("event_type", "status", "date", "from_date", "to_date")
PUBLIC_COLUMNS = (
    "event_id",
    "title",
    "event_type",
    "start_at",
    "end_at",
    "location",
    "notes",
    "status",
    "created_at",
    "updated_at",
    "cancelled_at",
    "cancellation_reason",
)

MAX_TITLE_LENGTH = 200
MAX_LOCATION_LENGTH = 200
MAX_NOTES_LENGTH = 1000
MAX_REASON_LENGTH = 500

_UNSET = object()

_SELECT_SQL = (
    f"SELECT {', '.join(quote_identifier(column) for column in PUBLIC_COLUMNS)} "
    "FROM mock_calendar_events"
)


def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
    return {column: row[column] for column in PUBLIC_COLUMNS}


def _validate_optional_text(
    value: Any,
    *,
    code: str,
    label: str,
    max_len: int,
    allow_newlines: bool = False,
) -> str | None:
    if value is None:
        return None
    return validate_text(
        value,
        code=code,
        label=label,
        max_len=max_len,
        allow_newlines=allow_newlines,
    )


def _validate_time_range(start_at: Any, end_at: Any) -> tuple[str, str]:
    normalized_start = validate_datetime(
        start_at, code="invalid_start_at", label="Start time"
    )
    normalized_end = validate_datetime(
        end_at, code="invalid_end_at", label="End time"
    )
    if normalized_end <= normalized_start:
        raise ToolValidationError(
            "invalid_time_range", "End time must be after start time."
        )
    return normalized_start, normalized_end


def _resolve_columns(columns: Any) -> list[str]:
    if columns is None:
        return list(SEARCHABLE_COLUMNS)
    if isinstance(columns, (str, bytes)) or not isinstance(columns, (list, tuple)):
        raise ToolValidationError(
            "invalid_column", "Search columns must be a list of approved event columns."
        )
    if not columns:
        raise ToolValidationError(
            "invalid_column", "At least one approved search column must be provided."
        )
    resolved: list[str] = []
    for column in columns:
        if not isinstance(column, str) or column not in SEARCHABLE_COLUMNS:
            raise ToolValidationError(
                "invalid_column", "One or more search columns are not approved for events."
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
                "One or more filter columns are not approved for events.",
            )
    resolved: dict[str, str] = {}
    if "event_type" in filters:
        resolved["event_type"] = validate_enum(
            filters["event_type"],
            EVENT_TYPES,
            code="invalid_filter_value",
            label="Filter 'event_type'",
        )
    if "status" in filters:
        resolved["status"] = validate_enum(
            filters["status"],
            EVENT_STATUSES,
            code="invalid_filter_value",
            label="Filter 'status'",
        )
    for date_key in ("date", "from_date", "to_date"):
        if date_key in filters:
            resolved[date_key] = validate_date(
                filters[date_key],
                code="invalid_filter_value",
                label=f"Filter '{date_key}'",
            )
    if (
        "from_date" in resolved
        and "to_date" in resolved
        and resolved["from_date"] > resolved["to_date"]
    ):
        raise ToolValidationError(
            "invalid_filter_value",
            "Filter 'from_date' must not be after 'to_date'.",
        )
    return resolved


def _day_start(date_value: str) -> str:
    """Validate and normalize a date string to ``YYYY-MM-DDTHH:MM:SS`` format.

    Raises ``ToolValidationError`` if the date is not a valid ``YYYY-MM-DD``
    date (e.g. month outside 1-12, day outside 1-31, empty string, or wrong
    format).
    """
    if not isinstance(date_value, str) or not date_value.strip():
        raise ToolValidationError(
            "invalid_date", "Date must be a non-empty string in YYYY-MM-DD format."
        )
    value = date_value.strip()
    try:
        day = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise ToolValidationError(
            "invalid_date", f"Date '{value}' is not a valid YYYY-MM-DD date."
        )
    # Reject year 0 or negative years.
    if day.year <= 0:
        raise ToolValidationError(
            "invalid_date", f"Date year must be positive, got {day.year}."
        )
    return f"{value}T00:00:00"


def _next_day_start(date_value: str) -> str:
    """Return the start-of-day timestamp for the day after *date_value*.

    Validates *date_value* as a correct ``YYYY-MM-DD`` date first.

    Raises ``ToolValidationError`` if the date is not a valid ``YYYY-MM-DD``
    date (e.g. month outside 1-12, day outside 1-31, empty string, or wrong
    format).
    """
    if not isinstance(date_value, str) or not date_value.strip():
        raise ToolValidationError(
            "invalid_date", "Date must be a non-empty string in YYYY-MM-DD format."
        )
    value = date_value.strip()
    try:
        day = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise ToolValidationError(
            "invalid_date", f"Date '{value}' is not a valid YYYY-MM-DD date."
        )
    # Reject year 0 or negative years.
    if day.year <= 0:
        raise ToolValidationError(
            "invalid_date", f"Date year must be positive, got {day.year}."
        )
    return (day + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00")


def _find_conflicts(
    connection: sqlite3.Connection,
    start_at: str,
    end_at: str,
    *,
    exclude_event_id: str | None = None,
) -> list[str]:
    sql = (
        "SELECT event_id FROM mock_calendar_events "
        "WHERE status = 'scheduled' AND start_at < ? AND end_at > ?"
    )
    params: list[Any] = [end_at, start_at]
    if exclude_event_id is not None:
        sql += " AND event_id != ?"
        params.append(exclude_event_id)
    sql += " ORDER BY start_at ASC, event_id ASC"
    return [row["event_id"] for row in connection.execute(sql, params).fetchall()]


def _query_events(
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
                            "mock_backend": "local_sqlite",
                            "external_sync": False,
                        }
                    )
                if normalized_query:
                    where_clauses.append(text_match_clause(tuple(resolved_columns)))
                    params.extend([normalized_query] * len(resolved_columns))

            if "event_type" in resolved_filters:
                where_clauses.append("event_type = ?")
                params.append(resolved_filters["event_type"])
            if "status" in resolved_filters:
                where_clauses.append("status = ?")
                params.append(resolved_filters["status"])
            if "date" in resolved_filters:
                where_clauses.append("start_at < ? AND end_at > ?")
                params.extend(
                    [
                        _next_day_start(resolved_filters["date"]),
                        _day_start(resolved_filters["date"]),
                    ]
                )
            if "from_date" in resolved_filters:
                where_clauses.append("start_at >= ?")
                params.append(_day_start(resolved_filters["from_date"]))
            if "to_date" in resolved_filters:
                where_clauses.append("start_at < ?")
                params.append(_next_day_start(resolved_filters["to_date"]))

            select_sql = _SELECT_SQL
            if where_clauses:
                select_sql += " WHERE " + " AND ".join(where_clauses)
            select_sql += " ORDER BY start_at ASC, event_id ASC LIMIT ? OFFSET ?"
            params.extend([limit + 1, offset])
            rows = connection.execute(select_sql, params).fetchall()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    has_more = len(rows) > limit
    records = [_row_to_event(row) for row in rows[:limit]]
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
            "mock_backend": "local_sqlite",
            "external_sync": False,
        }
    )


def create_event(
    title: str,
    event_type: str,
    start_at: str,
    end_at: str,
    *,
    location: str | None = None,
    notes: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a local scheduled planning event.

    Date/times must be ``YYYY-MM-DDTHH:MM:SS`` with ``start_at < end_at``.
    Creation is rejected if the interval overlaps another scheduled event.
    """
    try:
        normalized_title = validate_text(
            title, code="invalid_title", label="Event title", max_len=MAX_TITLE_LENGTH
        )
        normalized_type = validate_enum(
            event_type, EVENT_TYPES, code="invalid_event_type", label="Event type"
        )
        normalized_start, normalized_end = _validate_time_range(start_at, end_at)
        normalized_location = _validate_optional_text(
            location,
            code="invalid_location",
            label="Location",
            max_len=MAX_LOCATION_LENGTH,
        )
        normalized_notes = _validate_optional_text(
            notes,
            code="invalid_notes",
            label="Notes",
            max_len=MAX_NOTES_LENGTH,
            allow_newlines=True,
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path, write=True) as connection:
            conflicts = _find_conflicts(connection, normalized_start, normalized_end)
            if conflicts:
                raise ToolValidationError(
                    "scheduling_conflict",
                    "The event overlaps with an existing scheduled event.",
                )
            event_id = next_sequential_id(
                connection,
                table="mock_calendar_events",
                column="event_id",
                prefix="EVT-",
            )
            timestamp = now_iso()
            connection.execute(
                """
                INSERT INTO mock_calendar_events (
                    event_id, title, event_type, start_at, end_at, location,
                    notes, status, created_at, updated_at, cancelled_at,
                    cancellation_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'scheduled', ?, ?, NULL, NULL)
                """,
                (
                    event_id,
                    normalized_title,
                    normalized_type,
                    normalized_start,
                    normalized_end,
                    normalized_location,
                    normalized_notes,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (event_id,)
            ).fetchone()
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    assert row is not None
    return success(
        {
            "event": _row_to_event(row),
            "mock_backend": "local_sqlite",
            "external_sync": False,
        }
    )


def get_event(
    event_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve one local planning event by event ID."""
    try:
        normalized_id = validate_record_id(
            event_id, code="invalid_event_id", label="Event ID"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (normalized_id,)
            ).fetchone()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    if row is None:
        return not_found("event_not_found", "No event was found with that ID.")
    return success(
        {
            "event": _row_to_event(row),
            "mock_backend": "local_sqlite",
            "external_sync": False,
        }
    )


def search_events(
    query: str = "",
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search local events by literal text and optional filters.

    Searchable columns: title, location, notes, event_type. Filters:
    event_type, status, date (events overlapping that calendar day),
    from_date and to_date (inclusive start-date range). An empty query without
    filters returns no records; filters can be used alone.
    """
    return _query_events(
        query,
        columns,
        filters,
        limit,
        offset,
        list_all=False,
        db_path=db_path,
    )


def list_events(
    *,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """List local events ordered by start time then event ID."""
    return _query_events(
        "",
        None,
        filters,
        limit,
        offset,
        list_all=True,
        db_path=db_path,
    )


def update_event(
    event_id: str,
    *,
    title: Any = _UNSET,
    event_type: Any = _UNSET,
    start_at: Any = _UNSET,
    end_at: Any = _UNSET,
    location: Any = _UNSET,
    notes: Any = _UNSET,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update a scheduled event's details.

    Only ``scheduled`` events can be updated. Omitted fields stay unchanged;
    passing ``location=None`` or ``notes=None`` clears those optional fields.
    Rescheduling is rejected if the new interval conflicts with another
    scheduled event.
    """
    try:
        normalized_id = validate_record_id(
            event_id, code="invalid_event_id", label="Event ID"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    changes: dict[str, Any] = {}
    try:
        if title is not _UNSET:
            changes["title"] = validate_text(
                title,
                code="invalid_title",
                label="Event title",
                max_len=MAX_TITLE_LENGTH,
            )
        if event_type is not _UNSET:
            changes["event_type"] = validate_enum(
                event_type, EVENT_TYPES, code="invalid_event_type", label="Event type"
            )
        if start_at is not _UNSET:
            changes["start_at"] = validate_datetime(
                start_at, code="invalid_start_at", label="Start time"
            )
        if end_at is not _UNSET:
            changes["end_at"] = validate_datetime(
                end_at, code="invalid_end_at", label="End time"
            )
        if location is not _UNSET:
            changes["location"] = _validate_optional_text(
                location,
                code="invalid_location",
                label="Location",
                max_len=MAX_LOCATION_LENGTH,
            )
        if notes is not _UNSET:
            changes["notes"] = _validate_optional_text(
                notes,
                code="invalid_notes",
                label="Notes",
                max_len=MAX_NOTES_LENGTH,
                allow_newlines=True,
            )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    if not changes:
        return invalid_input(
            "invalid_update", "Provide at least one event field to update."
        )

    try:
        with open_tool_store(db_path, write=True) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (normalized_id,)
            ).fetchone()
            if row is None:
                raise ToolNotFoundError(
                    "event_not_found", "No event was found with that ID."
                )
            if row["status"] != "scheduled":
                raise ToolValidationError(
                    "invalid_event_state",
                    "Only scheduled events can be updated.",
                )

            final_start = changes.get("start_at", row["start_at"])
            final_end = changes.get("end_at", row["end_at"])
            if final_end <= final_start:
                raise ToolValidationError(
                    "invalid_time_range", "End time must be after start time."
                )

            if "start_at" in changes or "end_at" in changes:
                conflicts = _find_conflicts(
                    connection,
                    final_start,
                    final_end,
                    exclude_event_id=normalized_id,
                )
                if conflicts:
                    raise ToolValidationError(
                        "scheduling_conflict",
                        "The updated event would overlap with another scheduled event.",
                    )

            assignments = [f"{quote_identifier(column)} = ?" for column in changes]
            assignments.append("updated_at = ?")
            params = list(changes.values())
            params.append(now_iso())
            params.append(normalized_id)
            connection.execute(
                f"UPDATE mock_calendar_events SET {', '.join(assignments)} "
                "WHERE event_id = ?",
                params,
            )
            updated = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (normalized_id,)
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
            "event": _row_to_event(updated),
            "mock_backend": "local_sqlite",
            "external_sync": False,
        }
    )


def cancel_event(
    event_id: str,
    *,
    reason: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Cancel a scheduled event. Already-cancelled or completed events reject."""
    try:
        normalized_id = validate_record_id(
            event_id, code="invalid_event_id", label="Event ID"
        )
        normalized_reason = _validate_optional_text(
            reason,
            code="invalid_reason",
            label="Cancellation reason",
            max_len=MAX_REASON_LENGTH,
            allow_newlines=True,
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path, write=True) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (normalized_id,)
            ).fetchone()
            if row is None:
                raise ToolNotFoundError(
                    "event_not_found", "No event was found with that ID."
                )
            if row["status"] == "cancelled":
                raise ToolValidationError(
                    "event_already_cancelled", "This event is already cancelled."
                )
            if row["status"] == "completed":
                raise ToolValidationError(
                    "event_completed", "Completed events cannot be cancelled."
                )
            timestamp = now_iso()
            connection.execute(
                """
                UPDATE mock_calendar_events
                SET status = 'cancelled', cancelled_at = ?,
                    cancellation_reason = ?, updated_at = ?
                WHERE event_id = ?
                """,
                (timestamp, normalized_reason, timestamp, normalized_id),
            )
            updated = connection.execute(
                f"{_SELECT_SQL} WHERE event_id = ?", (normalized_id,)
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
            "event": _row_to_event(updated),
            "mock_backend": "local_sqlite",
            "external_sync": False,
        }
    )


@tool
def create_planning_event(
    title: str,
    event_type: str,
    start_at: str,
    end_at: str,
    location: str | None = None,
    notes: str | None = None,
) -> str:
    """Create a local planning calendar event and detect scheduling conflicts.

    event_type is one of production, dispatch, maintenance, quality_check,
    meeting or other. start_at/end_at use YYYY-MM-DDTHH:MM:SS. Does not connect
    to external calendars. Returns a JSON envelope.
    """
    return json.dumps(
        create_event(
            title,
            event_type,
            start_at,
            end_at,
            location=location,
            notes=notes,
        ),
        ensure_ascii=False,
    )


@tool
def get_calendar_event(event_id: str) -> str:
    """Retrieve one local planning event by ID as a JSON envelope."""
    return json.dumps(get_event(event_id), ensure_ascii=False)


@tool
def search_calendar_events(
    query: str = "",
    columns: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """Search local planning events by literal text and optional filters.

    Approved columns are title, location, notes and event_type. Filters are
    event_type, status, date (YYYY-MM-DD), from_date and to_date. Empty query
    with no filters returns no records. Returns a JSON envelope.
    """
    return json.dumps(
        search_events(
            query,
            columns=columns,
            filters=filters,
            limit=limit,
            offset=offset,
        ),
        ensure_ascii=False,
    )


@tool
def list_calendar_events(
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """List local planning events with optional type/status/date filters.

    Events are ordered by start time then event ID with bounded limit and
    offset. Returns a JSON envelope; no external calendar is contacted.
    """
    return json.dumps(
        list_events(filters=filters, limit=limit, offset=offset),
        ensure_ascii=False,
    )


@tool
def update_calendar_event(
    event_id: str,
    title: str | None = None,
    event_type: str | None = None,
    start_at: str | None = None,
    end_at: str | None = None,
    location: str | None = None,
    notes: str | None = None,
) -> str:
    """Update non-null fields of a scheduled local planning event.

    Omitted or null fields are left unchanged. Rejects cancelled or completed
    events, invalid date/time ranges and scheduling conflicts. Returns a JSON
    envelope.
    """
    candidate_changes = {
        "title": title,
        "event_type": event_type,
        "start_at": start_at,
        "end_at": end_at,
        "location": location,
        "notes": notes,
    }
    changes = {
        key: value for key, value in candidate_changes.items() if value is not None
    }
    return json.dumps(
        update_event(event_id, **changes), ensure_ascii=False
    )


@tool
def cancel_calendar_event(event_id: str, reason: str | None = None) -> str:
    """Cancel a scheduled local planning event with an optional reason.

    Already-cancelled and completed events are rejected. Returns a JSON
    envelope; the cancellation is local only.
    """
    return json.dumps(
        cancel_event(event_id, reason=reason), ensure_ascii=False
    )
