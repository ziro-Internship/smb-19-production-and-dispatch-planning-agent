"""Safe local document ingestion for Day 10 RAG.

Supported local formats: UTF-8/UTF-16/printable text (``.txt``), Markdown
(``.md``/``.markdown``), CSV (converted to readable ``column: value`` lines)
and basic PDFs (optional ``pypdf`` when installed, otherwise a conservative
standard-library text-stream extractor). Unsupported, empty, binary, encrypted
or unreadable documents are reported safely without crashing batch ingestion.

Each document is identified by a safe relative source name and a content hash:
- identical re-ingestion returns ``unchanged`` without adding duplicate chunks;
- changed content replaces the previous chunks/chunks index transactionally;
- document text is redacted for credential-like strings and never executed.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.rag.store import (
    DocumentStore,
    resolve_documents_dir,
    sha256_bytes,
    sha256_text,
)
from app.rag.text import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_DOCUMENT_BYTES,
    DocumentExtractionError,
    chunk_text,
    detect_format,
    extract_document_text,
    validate_chunk_settings,
)

MAX_SOURCE_NAME_LENGTH = 255
MAX_FILES_PER_DIRECTORY = 500
_SKIPPED_DIRECTORIES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _error_result(
    source: str, fmt: str | None, code: str, message: str
) -> dict[str, Any]:
    return {
        "status": "error",
        "source": source,
        "format": fmt,
        "doc_id": None,
        "chunk_count": 0,
        "content_hash": None,
        "error": {"code": code, "message": message},
    }


def _skipped_result(
    source: str, fmt: str | None, code: str, message: str
) -> dict[str, Any]:
    result = _error_result(source, fmt, code, message)
    result["status"] = "skipped"
    return result


def normalize_source_name(value: Any) -> str | None:
    """Validate a relative POSIX-style document source name safely."""
    if not isinstance(value, str):
        return None
    text = value.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if not text or len(text) > MAX_SOURCE_NAME_LENGTH:
        return None
    if text.startswith("/") or _DRIVE_RE.match(text):
        return None
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        return None
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _relative_within_root(path: Path, root: Path) -> str | None:
    """Return a safe POSIX relative name if ``path`` stays inside ``root``.

    ``strict=False`` resolves symlinks on existing path segments while still
    producing a name for missing files so callers can report ``file_not_found``
    instead of leaking an absolute path or mislabelling it as unsafe.
    """
    try:
        resolved = path.resolve(strict=False)
        root_resolved = root.resolve(strict=False)
        return resolved.relative_to(root_resolved).as_posix()
    except (OSError, ValueError, RuntimeError):
        return None


def _safe_source_for_path(
    path: Path,
    *,
    source_name: str | None,
    root: Path | None,
    relative_source: str | None = None,
) -> str | None:
    if relative_source is not None:
        return normalize_source_name(relative_source)
    if root is not None:
        return _relative_within_root(path, root)
    if source_name is not None:
        return normalize_source_name(source_name)
    return normalize_source_name(path.name)


def ingest_document(
    path: str | Path,
    *,
    source_name: str | None = None,
    documents_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_bytes: int = MAX_DOCUMENT_BYTES,
    store: DocumentStore | None = None,
) -> dict[str, Any]:
    """Safely ingest one local document into the SQLite FTS5 index.

    Returns a JSON-friendly result mapping. Invalid/missing/unreadable files
    return ``status`` ``"error"`` (or ``"skipped"`` for unsupported formats)
    with a safe error code/message instead of raising. Caller configuration
    errors (invalid chunk settings / invalid explicit path arguments) raise
    ``ValueError``.
    """
    validate_chunk_settings(chunk_size, chunk_overlap)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    path_obj = Path(path)
    root = resolve_documents_dir(documents_dir) if documents_dir is not None else None
    source = _safe_source_for_path(path_obj, source_name=source_name, root=root)
    fmt = detect_format(path_obj.name)
    if source is None:
        return _error_result(
            "invalid_source",
            fmt,
            "invalid_source_name",
            "The document source name is not a safe relative reference.",
        )
    if not path_obj.exists():
        return _error_result(
            source, fmt, "file_not_found", "The document file does not exist."
        )
    if not path_obj.is_file():
        return _error_result(
            source, fmt, "not_a_file", "The document path is not a regular file."
        )
    if fmt is None:
        return _skipped_result(
            source,
            None,
            "unsupported_format",
            "The document format is not supported for local indexing.",
        )
    try:
        stat = path_obj.stat()
    except OSError:
        return _error_result(
            source, fmt, "unreadable_document", "The document file could not be read."
        )
    if stat.st_size > max_bytes:
        return _error_result(
            source,
            fmt,
            "file_too_large",
            "The document exceeds the safe indexing size limit.",
        )
    try:
        raw = path_obj.read_bytes()
    except OSError:
        return _error_result(
            source, fmt, "unreadable_document", "The document file could not be read."
        )
    if len(raw) > max_bytes:
        return _error_result(
            source,
            fmt,
            "file_too_large",
            "The document exceeds the safe indexing size limit.",
        )

    try:
        text = extract_document_text(raw, fmt)
        chunks = chunk_text(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    except DocumentExtractionError as exc:
        return _error_result(source, fmt, exc.code, exc.message)
    except Exception:
        return _error_result(
            source,
            fmt,
            "invalid_document",
            "The document could not be extracted safely.",
        )
    if not chunks:
        return _error_result(source, fmt, "empty_document", "The document is empty.")

    active_store = store if store is not None else DocumentStore(db_path=db_path)
    content_hash = sha256_text(text)
    try:
        result = active_store.upsert_document(
            source=source,
            content_hash=content_hash,
            fmt=fmt,
            chunks=chunks,
            size_bytes=len(raw),
            modified_time=float(stat.st_mtime),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception:
        return _error_result(
            source,
            fmt,
            "store_error",
            "The document index could not be updated safely.",
        )
    result.setdefault("format", fmt)
    result.setdefault("size_bytes", len(raw))
    result.setdefault("raw_hash", sha256_bytes(raw))
    return result


def _iter_directory_files(root: Path) -> list[tuple[Path, str]] | None:
    if not root.exists() or not root.is_dir():
        return None
    collected: list[tuple[Path, str]] = []
    for current, directories, filenames in os.walk(root, followlinks=False):
        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in _SKIPPED_DIRECTORIES
            and not directory.startswith(".")
            and not (Path(current) / directory).is_symlink()
        )
        current_path = Path(current)
        for filename in sorted(filenames):
            file_path = current_path / filename
            try:
                relative = file_path.relative_to(root).as_posix()
            except ValueError:
                continue
            collected.append((file_path, relative))
    collected.sort(key=lambda item: item[1])
    return collected


def ingest_directory(
    documents_dir: str | Path | None = None,
    *,
    db_path: str | Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_bytes: int = MAX_DOCUMENT_BYTES,
    max_files: int = MAX_FILES_PER_DIRECTORY,
    store: DocumentStore | None = None,
) -> dict[str, Any]:
    """Safely ingest every file under a documents directory.

    Files are scanned in deterministic sorted order; symlinked directories are
    skipped. Unsupported/invalid files produce per-document error records and
    never abort processing. Duplicate unchanged documents are no-ops and
    changed documents are updated transactionally.
    """
    validate_chunk_settings(chunk_size, chunk_overlap)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0:
        raise ValueError("max_files must be a positive integer.")

    root = resolve_documents_dir(documents_dir)
    summary: dict[str, Any] = {
        "status": "ok",
        "documents_dir_found": False,
        "documents": [],
        "errors": [],
        "ingested": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "failed": 0,
        "total_chunks": 0,
    }
    if not root.exists():
        summary["status"] = "not_found"
        return summary
    if not root.is_dir():
        summary["status"] = "error"
        summary["error"] = {
            "code": "invalid_documents_dir",
            "message": "The configured documents path is not a directory.",
        }
        return summary
    summary["documents_dir_found"] = True

    entries = _iter_directory_files(root) or []
    if not entries:
        return summary

    active_store = store if store is not None else DocumentStore(db_path=db_path)
    results: list[dict[str, Any]] = []
    for index, (file_path, relative) in enumerate(entries):
        if index >= max_files:
            result = _skipped_result(
                relative,
                detect_format(relative),
                "too_many_files",
                "The directory exceeds the safe document-count limit.",
            )
        elif file_path.is_symlink():
            result = _skipped_result(
                relative,
                detect_format(relative),
                "symlink_not_allowed",
                "Symbolic-link document files are not indexed.",
            )
        else:
            fmt = detect_format(relative)
            if fmt is None:
                result = _skipped_result(
                    relative,
                    None,
                    "unsupported_format",
                    "The document format is not supported for local indexing.",
                )
            else:
                result = ingest_document(
                    file_path,
                    source_name=relative,
                    documents_dir=root,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    max_bytes=max_bytes,
                    store=active_store,
                )
                if result.get("source") is None:
                    result["source"] = relative
        results.append(result)
        status = result.get("status")
        if status == "indexed":
            summary["ingested"] += 1
        elif status == "updated":
            summary["updated"] += 1
        elif status == "unchanged":
            summary["unchanged"] += 1
        elif status == "skipped":
            summary["skipped"] += 1
        else:
            summary["failed"] += 1
        if status in ("indexed", "updated", "unchanged"):
            summary["total_chunks"] += int(result.get("chunk_count") or 0)
        error = result.get("error")
        if isinstance(error, Mapping):
            summary["errors"].append(
                {
                    "source": result.get("source"),
                    "code": error.get("code"),
                    "message": error.get("message"),
                }
            )
    summary["documents"] = results
    return summary


# Friendly alias for callers that think in terms of "ingest all documents".
ingest_documents = ingest_directory


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "MAX_DOCUMENT_BYTES",
    "MAX_SOURCE_NAME_LENGTH",
    "MAX_FILES_PER_DIRECTORY",
    "DocumentExtractionError",
    "normalize_source_name",
    "ingest_document",
    "ingest_directory",
    "ingest_documents",
]
