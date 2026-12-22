"""Safe local document-metadata tools backed by the mock SQLite store.

This module registers and queries document *metadata only*. It never creates
or modifies files, never reads file contents into responses, and never claims
a document file exists unless a safe local check confirmed it.

File references, when supplied, are relative paths resolved under a configurable
documents directory (``documents_dir``, ``SMB19_DOCUMENTS_DIR`` or default
``data/documents``). Absolute paths, drive paths, traversal, control characters
and symlink escapes outside that directory are rejected. A valid relative
reference that does not currently exist is stored as unverified rather than
being invented or reported as present.

Layers:
- Core Python functions: :func:`register_document`, :func:`get_document`,
  :func:`search_documents`, :func:`list_documents`.
- Optional LangChain wrappers returning JSON envelopes:
  :func:`register_manufacturing_document`, :func:`get_manufacturing_document`,
  :func:`search_manufacturing_documents`, :func:`list_manufacturing_documents`.

These tools are standalone and are not added to ``app.tools.TOOLS`` or wired
into the graph/API.
"""
from __future__ import annotations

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
    INVALID_DOCUMENTS_DIR_MESSAGE,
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
    resolve_documents_dir,
    success,
    text_match_clause,
    validate_enum,
    validate_pagination,
    validate_query,
    validate_record_id,
    validate_reference,
    validate_text,
)

DOCUMENT_TYPES = (
    "purchase_order",
    "invoice",
    "production_report",
    "dispatch_note",
    "quality_report",
    "inventory_report",
    "other",
)
CATEGORIES = ("commercial", "production", "logistics", "quality", "inventory", "other")
SEARCHABLE_COLUMNS = ("title", "reference")
FILTERABLE_COLUMNS = ("category", "document_type", "title", "reference")
PUBLIC_COLUMNS = (
    "document_id",
    "title",
    "document_type",
    "category",
    "reference",
    "file_path",
    "file_verified",
    "file_size_bytes",
    "file_verified_at",
    "created_at",
    "updated_at",
)

MAX_TITLE_LENGTH = 200
MAX_FILE_PATH_LENGTH = 255
MAX_REFERENCE_LENGTH = 64

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_FORBIDDEN_PATH_CHARACTERS = set('<>:"|?*')

_SELECT_SQL = (
    f"SELECT {', '.join(quote_identifier(column) for column in PUBLIC_COLUMNS)} "
    "FROM mock_documents"
)


def _row_to_document(row: sqlite3.Row) -> dict[str, Any]:
    record = {column: row[column] for column in PUBLIC_COLUMNS}
    record["file_verified"] = bool(record["file_verified"])
    if record["file_path"] is None:
        record["file_status"] = "not_provided"
    elif record["file_verified"]:
        record["file_status"] = "verified"
    else:
        record["file_status"] = "unverified_not_found"
    return record


def _normalize_relative_file_path(file_path: Any) -> str:
    """Validate a relative POSIX-style file reference without touching disk."""
    if not isinstance(file_path, str):
        raise ToolValidationError(
            "invalid_file_path", "File path must be a relative text reference."
        )
    value = file_path.strip()
    if not value:
        raise ToolValidationError("invalid_file_path", "File path must not be empty.")
    if value != file_path:
        raise ToolValidationError(
            "invalid_file_path", "File path must not start or end with whitespace."
        )
    if len(value) > MAX_FILE_PATH_LENGTH:
        raise ToolValidationError(
            "invalid_file_path",
            f"File path must be at most {MAX_FILE_PATH_LENGTH} characters long.",
        )
    if any(
        ord(character) < 32
        or ord(character) == 127
        or character in _FORBIDDEN_PATH_CHARACTERS
        for character in value
    ):
        raise ToolValidationError(
            "invalid_file_path", "File path contains unsupported characters."
        )

    normalized = value.replace("\\", "/")
    if (
        normalized.startswith("/")
        or _DRIVE_PREFIX_RE.match(normalized)
        or "://" in normalized
    ):
        raise ToolValidationError(
            "invalid_file_path", "File path must be relative to the documents directory."
        )

    parts = normalized.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ToolValidationError(
                "invalid_file_path",
                "File path must not contain empty, '.' or '..' segments.",
            )
        if part.endswith(".") or part.endswith(" "):
            raise ToolValidationError(
                "invalid_file_path",
                "File path segments must not end with a dot or space.",
            )
    return "/".join(parts)


def _verify_file_reference(
    base_dir: Path, relative_path: str
) -> tuple[bool, int | None, str | None]:
    """Safely check a relative reference under ``base_dir``.

    Returns ``(verified, size_bytes, verified_at)``. Only metadata is read; the
    file is never opened for reading and no directories/files are created.
    """
    try:
        resolved_base = base_dir.resolve()
        if resolved_base.exists() and not resolved_base.is_dir():
            raise ToolValidationError(
                "invalid_documents_dir",
                "The configured documents directory is not a directory.",
            )
        candidate = (resolved_base / relative_path).resolve()
        candidate.relative_to(resolved_base)
    except ToolValidationError:
        raise
    except (ValueError, OSError, RuntimeError):
        raise ToolValidationError(
            "invalid_file_path",
            "File path must stay within the documents directory.",
        ) from None

    try:
        if not candidate.exists():
            return False, None, None
        if not candidate.is_file():
            raise ToolValidationError(
                "invalid_file_path", "File path must reference a regular file."
            )
        size = candidate.stat().st_size
    except ToolValidationError:
        raise
    except OSError:
        raise ToolValidationError(
            "invalid_file_path", "The file reference could not be verified safely."
        ) from None
    return True, int(size), now_iso()


def _resolve_columns(columns: Any) -> list[str]:
    if columns is None:
        return list(SEARCHABLE_COLUMNS)
    if isinstance(columns, (str, bytes)) or not isinstance(columns, (list, tuple)):
        raise ToolValidationError(
            "invalid_column", "Search columns must be a list of approved document columns."
        )
    if not columns:
        raise ToolValidationError(
            "invalid_column", "At least one approved search column must be provided."
        )
    resolved: list[str] = []
    for column in columns:
        if not isinstance(column, str) or column not in SEARCHABLE_COLUMNS:
            raise ToolValidationError(
                "invalid_column", "One or more search columns are not approved for documents."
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
                "One or more filter columns are not approved for documents.",
            )
    resolved: dict[str, str] = {}
    if "category" in filters:
        resolved["category"] = validate_enum(
            filters["category"],
            CATEGORIES,
            code="invalid_filter_value",
            label="Filter 'category'",
        )
    if "document_type" in filters:
        resolved["document_type"] = validate_enum(
            filters["document_type"],
            DOCUMENT_TYPES,
            code="invalid_filter_value",
            label="Filter 'document_type'",
        )
    if "title" in filters:
        resolved["title"] = validate_text(
            filters["title"],
            code="invalid_filter_value",
            label="Filter 'title'",
            max_len=MAX_TITLE_LENGTH,
        )
    if "reference" in filters:
        resolved["reference"] = validate_reference(
            filters["reference"],
            code="invalid_filter_value",
            label="Filter 'reference'",
        )
    return resolved


def _query_documents(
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
                            "metadata_only": True,
                            "contents_included": False,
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
            select_sql += " ORDER BY document_id ASC LIMIT ? OFFSET ?"
            params.extend([limit + 1, offset])
            rows = connection.execute(select_sql, params).fetchall()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    has_more = len(rows) > limit
    records = [_row_to_document(row) for row in rows[:limit]]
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
            "metadata_only": True,
            "contents_included": False,
        }
    )


def register_document(
    title: str,
    document_type: str,
    category: str,
    reference: str,
    *,
    file_path: str | None = None,
    documents_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Register local document metadata and safely verify an optional file.

    ``file_path`` is an optional relative path under the configured documents
    directory. A valid existing regular file is recorded as verified with its
    size; a valid missing path is stored as unverified. Unsafe references
    (absolute, traversal, control characters, symlink escapes) are rejected.
    File contents are never read or returned, and references are unique
    case-insensitively.
    """
    try:
        normalized_title = validate_text(
            title,
            code="invalid_title",
            label="Document title",
            max_len=MAX_TITLE_LENGTH,
        )
        normalized_type = validate_enum(
            document_type,
            DOCUMENT_TYPES,
            code="invalid_document_type",
            label="Document type",
        )
        normalized_category = validate_enum(
            category, CATEGORIES, code="invalid_category", label="Document category"
        )
        normalized_reference = validate_reference(
            reference, code="invalid_reference", label="Document reference"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    normalized_file_path: str | None = None
    file_verified = False
    file_size_bytes: int | None = None
    file_verified_at: str | None = None

    if file_path is not None:
        try:
            normalized_file_path = _normalize_relative_file_path(file_path)
        except ToolValidationError as exc:
            return invalid_input(exc.code, exc.message)
        try:
            documents_base = resolve_documents_dir(documents_dir)
        except ValueError:
            return database_error("invalid_documents_dir", INVALID_DOCUMENTS_DIR_MESSAGE)
        try:
            (
                file_verified,
                file_size_bytes,
                file_verified_at,
            ) = _verify_file_reference(documents_base, normalized_file_path)
        except ToolValidationError as exc:
            if exc.code == "invalid_documents_dir":
                return database_error(
                    "invalid_documents_dir", INVALID_DOCUMENTS_DIR_MESSAGE
                )
            return invalid_input(exc.code, exc.message)
        except OSError:
            return database_error("invalid_documents_dir", INVALID_DOCUMENTS_DIR_MESSAGE)

    try:
        with open_tool_store(db_path, write=True) as connection:
            existing = connection.execute(
                "SELECT document_id FROM mock_documents "
                "WHERE reference = ? COLLATE NOCASE LIMIT 1",
                (normalized_reference,),
            ).fetchone()
            if existing is not None:
                raise ToolValidationError(
                    "duplicate_document_reference",
                    "A document with this reference is already registered.",
                )
            document_id = next_sequential_id(
                connection,
                table="mock_documents",
                column="document_id",
                prefix="DOC-",
            )
            timestamp = now_iso()
            connection.execute(
                """
                INSERT INTO mock_documents (
                    document_id, title, document_type, category, reference,
                    file_path, file_verified, file_size_bytes, file_verified_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    normalized_title,
                    normalized_type,
                    normalized_category,
                    normalized_reference,
                    normalized_file_path,
                    1 if file_verified else 0,
                    file_size_bytes,
                    file_verified_at,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                f"{_SELECT_SQL} WHERE document_id = ?", (document_id,)
            ).fetchone()
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)
    except sqlite3.IntegrityError:
        return invalid_input(
            "duplicate_document_reference",
            "A document with this reference is already registered.",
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
            "document": _row_to_document(row),
            "mock_backend": "local_sqlite",
            "metadata_only": True,
            "contents_included": False,
        }
    )


def get_document(
    document_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve one document metadata record by document ID."""
    try:
        normalized_id = validate_record_id(
            document_id, code="invalid_document_id", label="Document ID"
        )
    except ToolValidationError as exc:
        return invalid_input(exc.code, exc.message)

    try:
        with open_tool_store(db_path) as connection:
            row = connection.execute(
                f"{_SELECT_SQL} WHERE document_id = ?", (normalized_id,)
            ).fetchone()
    except sqlite3.Error:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except OSError:
        return database_error("storage_error", STORAGE_ERROR_MESSAGE)
    except ValueError:
        return database_error("invalid_store_path", INVALID_STORE_PATH_MESSAGE)

    if row is None:
        return not_found("document_not_found", "No document was found with that ID.")
    return success(
        {
            "document": _row_to_document(row),
            "mock_backend": "local_sqlite",
            "metadata_only": True,
            "contents_included": False,
        }
    )


def search_documents(
    query: str = "",
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search document metadata by literal text and exact-match filters.

    Searchable columns are title and reference. Filters are category,
    document_type, title and reference. An empty query without filters returns
    no records; filters may be used alone.
    """
    return _query_documents(
        query,
        columns,
        filters,
        limit,
        offset,
        list_all=False,
        db_path=db_path,
    )


def list_documents(
    *,
    filters: Mapping[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """List document metadata in document-ID order with optional filters."""
    return _query_documents(
        "",
        None,
        filters,
        limit,
        offset,
        list_all=True,
        db_path=db_path,
    )


@tool
def register_manufacturing_document(
    title: str,
    document_type: str,
    category: str,
    reference: str,
    file_path: str | None = None,
) -> str:
    """Register local metadata for a manufacturing document.

    document_type is one of purchase_order, invoice, production_report,
    dispatch_note, quality_report, inventory_report or other; category is one
    of commercial, production, logistics, quality, inventory or other. Optional
    file_path must be relative to the configured documents directory
    (SMB19_DOCUMENTS_DIR or data/documents); absolute paths and traversal are
    rejected. A missing file is stored as unverified, never invented. Contents
    are never read. Returns a JSON envelope.
    """
    return json.dumps(
        register_document(
            title, document_type, category, reference, file_path=file_path
        ),
        ensure_ascii=False,
    )


@tool
def get_manufacturing_document(document_id: str) -> str:
    """Retrieve one document metadata record by ID as a JSON envelope.

    Metadata only: file contents are never included.
    """
    return json.dumps(get_document(document_id), ensure_ascii=False)


@tool
def search_manufacturing_documents(
    query: str = "",
    columns: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """Search document metadata by literal text and exact-match filters.

    Approved columns are title and reference. Filters are category,
    document_type, title and reference. Empty query with no filters returns no
    records. Returns a JSON envelope; file contents are not included.
    """
    return json.dumps(
        search_documents(
            query,
            columns=columns,
            filters=filters,
            limit=limit,
            offset=offset,
        ),
        ensure_ascii=False,
    )


@tool
def list_manufacturing_documents(
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    """List document metadata with optional category/type/title/reference filters.

    Results are ordered by document ID with bounded limit (1-100) and offset.
    Returns a JSON envelope; file contents are not included.
    """
    return json.dumps(
        list_documents(filters=filters, limit=limit, offset=offset),
        ensure_ascii=False,
    )
