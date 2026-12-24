"""Day 10 local RAG package: ingestion, SQLite FTS5 keyword retrieval and helpers.

Retrieval is keyword/FTS5 based, not embedding/semantic search. See
:mod:`app.rag.ingestion`, :mod:`app.rag.store` and :mod:`app.rag.retrieval`.
"""
from app.rag.ingestion import (
    ingest_directory,
    ingest_document,
    ingest_documents,
    normalize_source_name,
)
from app.rag.retrieval import (
    DEFAULT_TOP_K,
    RETRIEVAL_METHOD_FALLBACK,
    RETRIEVAL_METHOD_FTS5,
    empty_retrieval_context,
    format_retrieval_context_for_agent,
    normalize_query_terms,
    resolve_rag_auto_index,
    resolve_rag_top_k,
    retrieve_chunks,
    retrieve_documents,
    search_documents_rag,
    should_retrieve_documents,
)
from app.rag.store import (
    DEFAULT_DOCUMENTS_DIR,
    DEFAULT_RAG_DB_PATH,
    DOCUMENTS_DIR_ENV_VAR,
    RAG_DB_PATH_ENV_VAR,
    DocumentStore,
    resolve_documents_dir,
    resolve_rag_db_path,
)
from app.rag.text import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_DOCUMENT_BYTES,
    DocumentExtractionError,
    chunk_text,
    detect_format,
    extract_document_text,
    normalize_document_text,
    redact_sensitive_text,
)

__all__ = [
    "ingest_document",
    "ingest_directory",
    "ingest_documents",
    "normalize_source_name",
    "DocumentStore",
    "resolve_rag_db_path",
    "resolve_documents_dir",
    "DEFAULT_RAG_DB_PATH",
    "DEFAULT_DOCUMENTS_DIR",
    "RAG_DB_PATH_ENV_VAR",
    "DOCUMENTS_DIR_ENV_VAR",
    "DocumentExtractionError",
    "chunk_text",
    "detect_format",
    "extract_document_text",
    "normalize_document_text",
    "redact_sensitive_text",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "MAX_DOCUMENT_BYTES",
    "retrieve_documents",
    "retrieve_chunks",
    "search_documents_rag",
    "should_retrieve_documents",
    "empty_retrieval_context",
    "format_retrieval_context_for_agent",
    "normalize_query_terms",
    "resolve_rag_top_k",
    "resolve_rag_auto_index",
    "DEFAULT_TOP_K",
    "RETRIEVAL_METHOD_FTS5",
    "RETRIEVAL_METHOD_FALLBACK",
]
