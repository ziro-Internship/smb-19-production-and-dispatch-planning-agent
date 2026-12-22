"""Read-only database lookup and search tools for the SMB-19 schema.

This module contains two layers:

1. **Core Python functions** (independently testable, without invoking LangChain):
   - :func:`lookup_record_by_pk` — fetch one row by its schema primary key.
   - :func:`search_records` — case-insensitive literal substring search over
     approved columns, with optional exact-match filters and pagination.

2. **Optional LangChain wrappers**:
   - :func:`lookup_manufacturing_record`
   - :func:`search_manufacturing_records`

   These wrap the core functions with ``@tool``, return JSON envelopes and use
   only the configured database path (``SMB19_DB_PATH`` or
   ``data/smb19.db``). A caller cannot pass an arbitrary ``db_path``.

The existing template tools in :mod:`app.tools.example_tool`
(``lookup_record``, ``send_message``) are separate demo placeholders and are
not used here. These database tools are standalone foundations: they are not
wired into ``app.tools.TOOLS``, ``app/graph.py`` or ``app/api.py`` yet.

Both core functions return the same predictable envelope::

    {
        "ok": bool,
        "status": "ok" | "not_found" | "invalid_input" | "database_error",
        "data": dict | None,
        "error": None | {"code": str, "message": str},
    }

Safety properties:
- Only the 20 tables and columns explicitly listed in :data:`app.database.TABLE_SCHEMA`
  are ever used; identifiers come from that trusted schema, never directly from
  caller input.
- Values are always bound through SQLite parameters.
- Connections are read-only (``mode=ro`` + ``PRAGMA query_only = ON``).
- Error messages never include SQL text, database paths, credentials or raw
  exception details.
- The database is never created automatically; run ``python scripts/init_db.py``.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.database import (
    TABLE_SCHEMA,
    DatabaseNotFoundError,
    TableSpec,
    connect_readonly,
    quote_identifier,
    resolve_db_path,
    table_exists,
)

DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_OFFSET = 1_000_000
MAX_QUERY_LENGTH = 200
MAX_VALUE_LENGTH = 200

_DB_NOT_INITIALIZED_MESSAGE = (
    "The local SMB-19 database is not available. "
    "Initialize it from the repository root with: python scripts/init_db.py"
)
_TABLE_MISSING_MESSAGE = (
    "The requested table is missing from the local SMB-19 database. "
    "Rebuild it with: python scripts/init_db.py --force"
)
_QUERY_FAILED_MESSAGE = "The database query could not be completed."
_DB_OPEN_FAILED_MESSAGE = "The local SMB-19 database could not be opened."


def _result(
    *,
    ok: bool,
    status: str,
    data: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    error = None
    if error_code is not None:
        error = {"code": error_code, "message": error_message or "Request failed."}
    return {"ok": ok, "status": status, "data": data, "error": error}


def _ok(data: dict[str, Any]) -> dict[str, Any]:
    return _result(ok=True, status="ok", data=data)


def _invalid(code: str, message: str) -> dict[str, Any]:
    return _result(ok=False, status="invalid_input", error_code=code, error_message=message)


def _database_error(code: str, message: str) -> dict[str, Any]:
    return _result(ok=False, status="database_error", error_code=code, error_message=message)


def _get_table_spec(table: Any) -> TableSpec | None:
    """Return the trusted schema spec for an allowlisted table name."""
    if not isinstance(table, str):
        return None
    return TABLE_SCHEMA.get(table)


def _invalid_table_result() -> dict[str, Any]:
    return _invalid(
        "invalid_table",
        "Unknown table. Use one of the documented SMB-19 manufacturing tables.",
    )


def _check_text_value(value: Any, *, max_length: int = MAX_VALUE_LENGTH) -> bool:
    """Validate a caller-supplied text value without echoing it anywhere."""
    return (
        isinstance(value, str)
        and len(value) <= max_length
        and "\x00" not in value
    )


def _open_checked_connection(
    table: str, db_path: str | Path | None
) -> tuple[sqlite3.Connection | None, dict[str, Any] | None]:
    """Open the read-only DB and confirm the allowlisted table exists.

    Returns ``(connection, None)`` on success or ``(None, error_envelope)``.
    """
    try:
        path = resolve_db_path(db_path)
    except ValueError:
        return None, _database_error(
            "invalid_database_path",
            "The configured SMB-19 database path is invalid.",
        )

    try:
        connection = connect_readonly(path)
    except DatabaseNotFoundError:
        return None, _database_error("database_not_found", _DB_NOT_INITIALIZED_MESSAGE)
    except (sqlite3.Error, OSError):
        return None, _database_error("query_failed", _DB_OPEN_FAILED_MESSAGE)

    try:
        exists = table_exists(connection, table)
    except sqlite3.Error:
        connection.close()
        return None, _database_error("query_failed", _QUERY_FAILED_MESSAGE)

    if not exists:
        connection.close()
        return None, _database_error("table_missing", _TABLE_MISSING_MESSAGE)

    return connection, None


def _row_to_dict(spec: TableSpec, row: sqlite3.Row) -> dict[str, Any]:
    """Build a row dict in explicit schema column order."""
    return {name: row[index] for index, name in enumerate(spec.column_names)}


def lookup_record_by_pk(
    table: str,
    record_id: str,
    *,
    pk_column: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Look up a single manufacturing record by its primary key.

    Args:
        table: Allowlisted table name from the 20-table SMB-19 schema.
        record_id: Primary-key value to look up (bound as a SQL parameter).
        pk_column: Optional expected primary-key column. If supplied it must
            exactly match the table's schema primary key.
        db_path: Optional local SQLite path. Defaults to ``SMB19_DB_PATH`` or
            ``data/smb19.db``. The database is never created here.

    Returns:
        Structured envelope with ``status`` one of ``ok``, ``not_found``,
        ``invalid_input`` or ``database_error``. On success, ``data`` is::

            {
                "table": str,
                "primary_key": str,
                "record": {column: value, ...},  # explicit schema order
            }
    """
    spec = _get_table_spec(table)
    if spec is None:
        return _invalid_table_result()

    if pk_column is not None:
        if not isinstance(pk_column, str) or pk_column != spec.primary_key:
            return _invalid(
                "invalid_primary_key",
                "The primary-key column is not valid for the requested table.",
            )

    if (
        not _check_text_value(record_id)
        or not record_id.strip()
    ):
        return _invalid(
            "invalid_value",
            "The primary-key value must be a non-empty text value.",
        )

    connection, error = _open_checked_connection(table, db_path)
    if error is not None:
        return error
    assert connection is not None

    columns_sql = ", ".join(quote_identifier(name) for name in spec.column_names)
    pk_sql = quote_identifier(spec.primary_key)
    sql = (
        f"SELECT {columns_sql} FROM {quote_identifier(table)} "
        f"WHERE {pk_sql} = ? LIMIT 1"
    )
    try:
        row = connection.execute(sql, (record_id,)).fetchone()
    except sqlite3.Error:
        return _database_error("query_failed", _QUERY_FAILED_MESSAGE)
    finally:
        connection.close()

    if row is None:
        return _result(
            ok=False,
            status="not_found",
            error_code="not_found",
            error_message=(
                f"No record was found in '{table}' for {spec.primary_key}."
            ),
        )

    return _ok(
        {
            "table": table,
            "primary_key": spec.primary_key,
            "record": _row_to_dict(spec, row),
        }
    )


def _resolve_search_columns(
    spec: TableSpec, columns: Any
) -> tuple[list[str] | None, dict[str, Any] | None]:
    if columns is None:
        return list(spec.searchable), None
    if isinstance(columns, (str, bytes)) or not isinstance(columns, (list, tuple)):
        return None, _invalid(
            "invalid_column",
            "Search columns must be a list of approved column names for this table.",
        )
    if not columns:
        return None, _invalid(
            "invalid_column",
            "At least one approved search column must be provided.",
        )
    resolved: list[str] = []
    for column in columns:
        if not isinstance(column, str) or column not in spec.searchable:
            return None, _invalid(
                "invalid_column",
                "One or more search columns are not approved for this table.",
            )
        if column in resolved:
            return None, _invalid(
                "invalid_column",
                "Search columns must not contain duplicates.",
            )
        resolved.append(column)
    return resolved, None


def _resolve_filters(
    spec: TableSpec, filters: Any
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if filters is None:
        return {}, None
    if not isinstance(filters, Mapping):
        return None, _invalid(
            "invalid_filter_value",
            "Filters must be an object of approved column names to scalar values.",
        )

    for key in filters:
        if not isinstance(key, str) or key not in spec.filterable:
            return None, _invalid(
                "invalid_filter_column",
                "One or more filter columns are not approved for this table.",
            )

    # Iterate in schema allowlist order for deterministic output and SQL.
    normalized: dict[str, Any] = {}
    for column_name in spec.filterable:
        if column_name not in filters:
            continue
        column = spec.column(column_name)
        if column is None:  # pragma: no cover - guarded by metadata validation
            return None, _invalid(
                "invalid_filter_column",
                "One or more filter columns are not approved for this table.",
            )
        value = filters[column_name]
        if column.type == "TEXT":
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > MAX_VALUE_LENGTH
                or "\x00" in value
            ):
                return None, _invalid(
                    "invalid_filter_value",
                    f"Filter '{column_name}' requires a non-empty text value.",
                )
            if column.enum and value not in column.enum:
                return None, _invalid(
                    "invalid_filter_value",
                    f"Filter '{column_name}' must be one of the allowed schema values.",
                )
            normalized[column_name] = value
        elif column.type == "INTEGER":
            if isinstance(value, bool) or not isinstance(value, int):
                return None, _invalid(
                    "invalid_filter_value",
                    f"Filter '{column_name}' requires an integer value.",
                )
            normalized[column_name] = value
        elif column.type == "REAL":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return None, _invalid(
                    "invalid_filter_value",
                    f"Filter '{column_name}' requires a finite numeric value.",
                )
            normalized[column_name] = float(value)
        else:  # pragma: no cover - schema metadata only has TEXT/INTEGER/REAL
            return None, _invalid(
                "invalid_filter_value",
                "Unsupported filter value type.",
            )
    return normalized, None


def search_records(
    table: str,
    query: str = "",
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search manufacturing records with a literal, case-insensitive substring.

    Args:
        table: Allowlisted table name from the 20-table SMB-19 schema.
        query: Text to find as a literal substring across ``columns``. Matching
            is case-insensitive for ASCII text (SQLite ``LOWER``). An empty or
            whitespace-only query with no filters returns ``ok`` with no
            records; combined with filters it performs a filter-only search.
        columns: Optional subset of the table's approved searchable columns.
            Defaults to all approved searchable columns for the table.
        filters: Optional mapping of approved filterable columns to scalar
            values. Filters are combined with AND using exact equality.
        limit: Maximum records to return (1-100, default 20).
        offset: Number of matching rows to skip (0-1000000, default 0).
        db_path: Optional local SQLite path. Defaults to ``SMB19_DB_PATH`` or
            ``data/smb19.db``. The database is never created here.

    Returns:
        Structured envelope. On success, ``data`` is::

            {
                "table": str,
                "records": [{column: value, ...}, ...],  # schema column order
                "count": int,
                "limit": int,
                "offset": int,
                "has_more": bool,
                "query": str,
                "search_columns": [str, ...],
                "filters": {column: value, ...},
            }
    """
    spec = _get_table_spec(table)
    if spec is None:
        return _invalid_table_result()

    if not isinstance(query, str):
        return _invalid("invalid_query", "Search query must be a text value.")
    normalized_query = query.strip()
    if (
        len(normalized_query) > MAX_QUERY_LENGTH
        or "\x00" in normalized_query
    ):
        return _invalid(
            "invalid_query",
            f"Search query must be at most {MAX_QUERY_LENGTH} characters and contain no null bytes.",
        )

    resolved_columns, error = _resolve_search_columns(spec, columns)
    if error is not None:
        return error
    assert resolved_columns is not None

    resolved_filters, error = _resolve_filters(spec, filters)
    if error is not None:
        return error
    assert resolved_filters is not None

    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIMIT):
        return _invalid(
            "invalid_limit",
            f"Limit must be an integer between 1 and {MAX_LIMIT}.",
        )
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or not (0 <= offset <= MAX_OFFSET)
    ):
        return _invalid(
            "invalid_offset",
            f"Offset must be an integer between 0 and {MAX_OFFSET}.",
        )

    connection, error = _open_checked_connection(table, db_path)
    if error is not None:
        return error
    assert connection is not None

    try:
        if not normalized_query and not resolved_filters:
            return _ok(
                {
                    "table": table,
                    "records": [],
                    "count": 0,
                    "limit": limit,
                    "offset": offset,
                    "has_more": False,
                    "query": normalized_query,
                    "search_columns": resolved_columns,
                    "filters": resolved_filters,
                }
            )

        columns_sql = ", ".join(quote_identifier(name) for name in spec.column_names)
        select_sql = f"SELECT {columns_sql} FROM {quote_identifier(table)}"

        where_clauses: list[str] = []
        params: list[Any] = []

        if normalized_query:
            text_conditions = [
                f"instr(LOWER(CAST({quote_identifier(name)} AS TEXT)), LOWER(?)) > 0"
                for name in resolved_columns
            ]
            where_clauses.append("(" + " OR ".join(text_conditions) + ")")
            params.extend([normalized_query] * len(resolved_columns))

        for name, value in resolved_filters.items():
            where_clauses.append(f"{quote_identifier(name)} = ?")
            params.append(value)

        if where_clauses:
            select_sql += " WHERE " + " AND ".join(where_clauses)

        # Deterministic pagination order. Primary keys are validated TEXT.
        select_sql += f" ORDER BY {quote_identifier(spec.primary_key)} ASC LIMIT ? OFFSET ?"
        params.extend([limit + 1, offset])

        rows = connection.execute(select_sql, params).fetchall()
    except sqlite3.Error:
        return _database_error("query_failed", _QUERY_FAILED_MESSAGE)
    finally:
        connection.close()

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    records = [_row_to_dict(spec, row) for row in page_rows]

    return _ok(
        {
            "table": table,
            "records": records,
            "count": len(records),
            "limit": limit,
            "offset": offset,
            "has_more": has_more,
            "query": normalized_query,
            "search_columns": resolved_columns,
            "filters": resolved_filters,
        }
    )


@tool
def lookup_manufacturing_record(
    table: str,
    record_id: str,
    pk_column: str | None = None,
) -> str:
    """Look up one manufacturing record by table name and primary-key value.

    Use an allowlisted SMB-19 table (for example customers, customer_orders,
    products, raw_materials, machines, production_plans, dispatch_plans) and
    its primary-key ID (for example CUST-001 or ORD-2026-004). Returns a JSON
    envelope with ok, status, data and error fields. Read-only; uses the
    configured local SQLite database (run scripts/init_db.py if missing).
    """
    result = lookup_record_by_pk(table, record_id, pk_column=pk_column)
    return json.dumps(result, ensure_ascii=False)


@tool
def search_manufacturing_records(
    table: str,
    query: str = "",
    columns: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """Search manufacturing records by text and optional exact-match filters.

    Provide an allowlisted SMB-19 table, a literal text query, and optionally
    approved search columns, filters, a limit (1-100) and an offset. Matching
    is case-insensitive substring matching. Returns a JSON envelope with
    records, count, pagination info and error details. Read-only; uses the
    configured local SQLite database (run scripts/init_db.py if missing).
    """
    result = search_records(
        table,
        query,
        columns=columns,
        filters=filters,
        limit=limit,
        offset=offset,
    )
    return json.dumps(result, ensure_ascii=False)
