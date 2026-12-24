"""SQLite FTS5-backed local document store for Day 10 RAG.

The store keeps document/chunk metadata in ordinary SQLite tables and a
keyword-search index in an FTS5 virtual table. It does **not** use embeddings
or a semantic vector index. If FTS5 is unavailable on a host, retrieval falls
back to escaped SQL ``LIKE`` keyword matching and reports the fallback method.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_RAG_DB_PATH = DEFAULT_DATA_DIR / "rag_index.db"
RAG_DB_PATH_ENV_VAR = "SMB19_RAG_DB_PATH"
DOCUMENTS_DIR_ENV_VAR = "SMB19_DOCUMENTS_DIR"
DEFAULT_DOCUMENTS_DIR = DEFAULT_DATA_DIR / "documents"

_SAFE_TERM_RE = re.compile(r"^[\w]+$", re.UNICODE)


def resolve_rag_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the local RAG index path.

    Precedence: explicit path, ``SMB19_RAG_DB_PATH``, then
    ``data/rag_index.db``. The default file is gitignored via ``*.db``.
    """
    if db_path is not None:
        if isinstance(db_path, str) and not db_path.strip():
            raise ValueError("db_path must not be empty")
        if not isinstance(db_path, (str, Path)):
            raise ValueError("db_path must be a path or string")
        return Path(db_path).expanduser()
    env_value = os.getenv(RAG_DB_PATH_ENV_VAR, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return DEFAULT_RAG_DB_PATH


def resolve_documents_dir(documents_dir: str | Path | None = None) -> Path:
    """Resolve the local documents directory.

    Uses the same ``SMB19_DOCUMENTS_DIR`` variable and ``data/documents``
    default as the Day 7 document-metadata tools.
    """
    if documents_dir is not None:
        if isinstance(documents_dir, str) and not documents_dir.strip():
            raise ValueError("documents_dir must not be empty")
        if not isinstance(documents_dir, (str, Path)):
            raise ValueError("documents_dir must be a path or string")
        return Path(documents_dir).expanduser()
    env_value = os.getenv(DOCUMENTS_DIR_ENV_VAR, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return DEFAULT_DOCUMENTS_DIR


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    modified_time REAL,
    indexed_at TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    chunk_size INTEGER NOT NULL,
    chunk_overlap INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES rag_documents(doc_id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    line_start INTEGER,
    line_end INTEGER,
    char_start INTEGER,
    char_end INTEGER,
    page INTEGER,
    UNIQUE(doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(doc_id);
"""

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
    content,
    source UNINDEXED,
    doc_id UNINDEXED,
    chunk_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


class DocumentStore:
    """Local SQLite document/chunk store with an FTS5 keyword index."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path: Path = resolve_rag_db_path(db_path)

    # ------------------------------------------------------------------
    # Connections and schema
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if self.db_path.parent and not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        self._ensure_schema(connection)
        return connection

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        connection.executescript(_BASE_SCHEMA)
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5("
                "content, source UNINDEXED, doc_id UNINDEXED, chunk_id UNINDEXED, "
                "tokenize = 'unicode61 remove_diacritics 2')"
            )
        except sqlite3.OperationalError:
            # FTS5 is unavailable: searches use a safe keyword LIKE fallback.
            pass

    @staticmethod
    def _fts_available(connection: sqlite3.Connection) -> bool:
        try:
            row = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name = 'rag_chunks_fts'"
            ).fetchone()
        except sqlite3.Error:
            return False
        return row is not None

    # ------------------------------------------------------------------
    # Ingestion/update/delete
    # ------------------------------------------------------------------

    def upsert_document(
        self,
        *,
        source: str,
        content_hash: str,
        fmt: str,
        chunks: Sequence[Mapping[str, Any]],
        size_bytes: int,
        modified_time: float | None,
        chunk_size: int,
        chunk_overlap: int,
    ) -> dict[str, Any]:
        """Insert or replace a document's chunks transactionally.

        Returns a result with ``status`` equal to ``"indexed"``,
        ``"updated"`` or ``"unchanged"``. Re-ingesting identical content is a
        no-op (no duplicate chunks); changed content replaces old chunks so no
        stale chunks remain searchable.
        """
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT doc_id, content_hash, chunk_count FROM rag_documents WHERE source = ?",
                (source,),
            ).fetchone()
            now = utc_now_iso()

            if existing is not None:
                doc_id = int(existing["doc_id"])
                if (
                    existing["content_hash"] == content_hash
                    and int(existing["chunk_count"]) == len(chunks)
                ):
                    connection.commit()
                    return {
                        "status": "unchanged",
                        "doc_id": doc_id,
                        "source": source,
                        "chunk_count": len(chunks),
                        "content_hash": content_hash,
                        "error": None,
                    }
                old_chunk_ids = [
                    int(row["chunk_id"])
                    for row in connection.execute(
                        "SELECT chunk_id FROM rag_chunks WHERE doc_id = ?", (doc_id,)
                    ).fetchall()
                ]
                if self._fts_available(connection):
                    for chunk_id in old_chunk_ids:
                        connection.execute(
                            "DELETE FROM rag_chunks_fts WHERE rowid = ?", (chunk_id,)
                        )
                connection.execute("DELETE FROM rag_chunks WHERE doc_id = ?", (doc_id,))
                connection.execute(
                    "UPDATE rag_documents SET content_hash = ?, format = ?, size_bytes = ?, "
                    "modified_time = ?, indexed_at = ?, chunk_count = ?, chunk_size = ?, "
                    "chunk_overlap = ? WHERE doc_id = ?",
                    (
                        content_hash,
                        fmt,
                        size_bytes,
                        modified_time,
                        now,
                        len(chunks),
                        chunk_size,
                        chunk_overlap,
                        doc_id,
                    ),
                )
                status = "updated"
            else:
                cursor = connection.execute(
                    "INSERT INTO rag_documents (source, content_hash, format, size_bytes, "
                    "modified_time, indexed_at, chunk_count, chunk_size, chunk_overlap) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        source,
                        content_hash,
                        fmt,
                        size_bytes,
                        modified_time,
                        now,
                        len(chunks),
                        chunk_size,
                        chunk_overlap,
                    ),
                )
                doc_id = int(cursor.lastrowid)
                status = "indexed"

            fts_available = self._fts_available(connection)
            for chunk in chunks:
                content = str(chunk["content"])
                cursor = connection.execute(
                    "INSERT INTO rag_chunks (doc_id, source, chunk_index, content, "
                    "content_hash, line_start, line_end, char_start, char_end, page) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        source,
                        int(chunk["chunk_index"]),
                        content,
                        sha256_text(content),
                        chunk.get("line_start"),
                        chunk.get("line_end"),
                        chunk.get("char_start"),
                        chunk.get("char_end"),
                        chunk.get("page"),
                    ),
                )
                chunk_id = int(cursor.lastrowid)
                if fts_available:
                    connection.execute(
                        "INSERT INTO rag_chunks_fts (rowid, content, source, doc_id, chunk_id) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (chunk_id, f"{source}\n{content}", source, doc_id, chunk_id),
                    )
            connection.commit()
            return {
                "status": status,
                "doc_id": doc_id,
                "source": source,
                "chunk_count": len(chunks),
                "content_hash": content_hash,
                "error": None,
            }
        except Exception:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()

    def delete_document(self, source: str) -> bool:
        """Delete one document and all its chunks; return True if it existed."""
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT doc_id FROM rag_documents WHERE source = ?", (source,)
            ).fetchone()
            if row is None:
                connection.commit()
                return False
            doc_id = int(row["doc_id"])
            chunk_ids = [
                int(item["chunk_id"])
                for item in connection.execute(
                    "SELECT chunk_id FROM rag_chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            if self._fts_available(connection):
                for chunk_id in chunk_ids:
                    connection.execute(
                        "DELETE FROM rag_chunks_fts WHERE rowid = ?", (chunk_id,)
                    )
            connection.execute("DELETE FROM rag_chunks WHERE doc_id = ?", (doc_id,))
            connection.execute("DELETE FROM rag_documents WHERE doc_id = ?", (doc_id,))
            connection.commit()
            return True
        except Exception:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        connection = self._connect()
        try:
            document_count = int(
                connection.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
            )
            chunk_count = int(
                connection.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
            )
            return {
                "document_count": document_count,
                "chunk_count": chunk_count,
                "fts5_available": self._fts_available(connection),
            }
        finally:
            connection.close()

    def list_documents(self) -> list[dict[str, Any]]:
        """List indexed document metadata without returning absolute paths."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT doc_id, source, content_hash, format, size_bytes, modified_time, "
                "indexed_at, chunk_count, chunk_size, chunk_overlap "
                "FROM rag_documents ORDER BY source ASC"
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def search_raw(self, terms: Sequence[str], *, limit: int = 20) -> tuple[list[dict[str, Any]], str]:
        """Return raw keyword matches and the method used.

        ``terms`` must be normalized single-token strings. FTS5 is preferred;
        a safe escaped ``LIKE`` keyword fallback is used if FTS5 is absent.
        """
        safe_terms = [
            term.lower()
            for term in terms
            if isinstance(term, str) and _SAFE_TERM_RE.fullmatch(term)
        ]
        if not safe_terms or limit <= 0:
            return [], "sqlite_fts5_keyword"
        unique_terms = list(dict.fromkeys(safe_terms))

        connection = self._connect()
        try:
            if self._fts_available(connection):
                fts_query = " OR ".join(f'"{term}"' for term in unique_terms)
                try:
                    rows = connection.execute(
                        "SELECT c.chunk_id, c.doc_id, c.source, c.chunk_index, c.content, "
                        "c.line_start, c.line_end, c.char_start, c.char_end, c.page, "
                        "d.format, d.indexed_at, bm25(rag_chunks_fts) AS rank "
                        "FROM rag_chunks_fts "
                        "JOIN rag_chunks c ON c.chunk_id = rag_chunks_fts.rowid "
                        "JOIN rag_documents d ON d.doc_id = c.doc_id "
                        "WHERE rag_chunks_fts MATCH ? "
                        "ORDER BY rank ASC, c.chunk_id ASC LIMIT ?",
                        (fts_query, limit),
                    ).fetchall()
                    return [dict(row) for row in rows], "sqlite_fts5_keyword"
                except sqlite3.OperationalError:
                    pass

            clauses: list[str] = []
            params: list[Any] = []
            for term in unique_terms:
                escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                pattern = f"%{escaped}%"
                clauses.append("(lower(c.content) LIKE ? ESCAPE '\\' OR lower(c.source) LIKE ? ESCAPE '\\')")
                params.extend([pattern, pattern])
            params.append(limit)
            rows = connection.execute(
                "SELECT c.chunk_id, c.doc_id, c.source, c.chunk_index, c.content, "
                "c.line_start, c.line_end, c.char_start, c.char_end, c.page, "
                "d.format, d.indexed_at, NULL AS rank "
                "FROM rag_chunks c JOIN rag_documents d ON d.doc_id = c.doc_id "
                f"WHERE {' OR '.join(clauses)} ORDER BY c.chunk_id ASC LIMIT ?",
                params,
            ).fetchall()
            return [dict(row) for row in rows], "sqlite_keyword_fallback"
        finally:
            connection.close()


__all__ = [
    "ROOT",
    "DEFAULT_DATA_DIR",
    "DEFAULT_RAG_DB_PATH",
    "RAG_DB_PATH_ENV_VAR",
    "DOCUMENTS_DIR_ENV_VAR",
    "DEFAULT_DOCUMENTS_DIR",
    "resolve_rag_db_path",
    "resolve_documents_dir",
    "utc_now_iso",
    "sha256_text",
    "sha256_bytes",
    "DocumentStore",
]
