"""Safe text extraction, redaction and chunking helpers for local RAG.

Only standard-library parsing is used. Document contents are treated strictly
as untrusted data: they are decoded as text, never evaluated/executed, and any
credential-like strings are redacted before storage, retrieval or rendering.
"""
from __future__ import annotations

import csv
import io
import re
import zlib
from collections.abc import Mapping
from typing import Any

FORMAT_BY_SUFFIX: dict[str, str] = {
    ".txt": "txt",
    ".text": "txt",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
    ".pdf": "pdf",
}
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(FORMAT_BY_SUFFIX)
SUPPORTED_FORMATS: tuple[str, ...] = ("txt", "md", "csv", "pdf")

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 4000
MAX_CHUNK_OVERLAP = 1000
MAX_DOCUMENT_BYTES = 2_000_000
MAX_CSV_ROWS = 5000
MAX_PDF_STREAMS = 500

REDACTED = "[REDACTED]"

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_BEARER_RE = re.compile(
    r"(?i)\b(authorization\s*[:=]\s*bearer\s+)[^\s\"',;]+"
)
_KEYWORD_SECRET_RE = re.compile(
    r"(?i)\b("
    r"password|passwd|pwd|passcode|secret|client[_-]?secret|api[_-]?key|apikey|"
    r"access[_-]?token|auth[_-]?token|refresh[_-]?token|token|credential|credentials|"
    r"private[_-]?key|connection\s+string"
    r")\b(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_TABLE_SECRET_RE = re.compile(
    r"(?i)(\|\s*(?:password|passwd|secret|api[_-]?key|token|credential)s?\s*\|\s*)"
    r"([^|\n]+)"
)
_URL_CREDENTIALS_RE = re.compile(
    r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s:/@]+:)[^\s/@]+@"
)
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")


class DocumentExtractionError(ValueError):
    """Safe, user-facing error raised when a document cannot be extracted."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def detect_format(path: Any) -> str | None:
    """Return the supported document format for a path suffix, if any."""
    name = str(path)
    lowered = name.lower()
    for suffix, fmt in FORMAT_BY_SUFFIX.items():
        if lowered.endswith(suffix):
            return fmt
    return None


def _decode_text_bytes(raw: bytes) -> str:
    if not raw:
        return ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            raise DocumentExtractionError(
                "invalid_encoding", "The document could not be decoded as text."
            ) from None
    if b"\x00" in raw:
        raise DocumentExtractionError(
            "invalid_document", "The document appears to be binary rather than text."
        )
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            candidate = raw.decode("cp1252")
        except UnicodeDecodeError:
            raise DocumentExtractionError(
                "invalid_encoding", "The document could not be decoded as text."
            ) from None
        printable = sum(
            1 for character in candidate if character.isprintable() or character in "\n\r\t"
        )
        if candidate and printable / len(candidate) < 0.9:
            raise DocumentExtractionError(
                "invalid_encoding", "The document could not be decoded as text."
            )
        return candidate


def _decode_pdf_literal(raw: bytes) -> str:
    output: list[str] = []
    index = 0
    length = len(raw)
    while index < length:
        byte = raw[index]
        if byte == 0x5C:  # backslash
            index += 1
            if index >= length:
                break
            escaped = raw[index]
            mapping = {
                ord("n"): "\n",
                ord("r"): "\r",
                ord("t"): "\t",
                ord("b"): "\b",
                ord("f"): "\f",
                ord("("): "(",
                ord(")"): ")",
                ord("\\"): "\\",
            }
            if escaped in mapping:
                output.append(mapping[escaped])
                index += 1
                continue
            if 48 <= escaped <= 55:  # octal escape
                octal = bytes([escaped])
                index += 1
                for _ in range(2):
                    if index < length and 48 <= raw[index] <= 55:
                        octal += bytes([raw[index]])
                        index += 1
                    else:
                        break
                try:
                    output.append(chr(int(octal.decode("ascii"), 8)))
                except ValueError:
                    pass
                continue
            if escaped in (10, 13):  # line continuation
                index += 1
                if escaped == 13 and index < length and raw[index] == 10:
                    index += 1
                continue
            output.append(chr(escaped))
            index += 1
            continue
        output.append(chr(byte))
        index += 1
    return "".join(output)


def _pdf_literal_strings(data: bytes) -> list[str]:
    strings: list[str] = []
    length = len(data)
    index = 0
    while index < length:
        if data[index] != 0x28:  # (
            index += 1
            continue
        depth = 1
        index += 1
        start = index
        while index < length and depth > 0:
            byte = data[index]
            if byte == 0x5C:  # escaped byte
                index += 2
                continue
            if byte == 0x28:
                depth += 1
            elif byte == 0x29:
                depth -= 1
                if depth == 0:
                    raw = data[start:index]
                    text = _decode_pdf_literal(raw)
                    if text.strip():
                        strings.append(text)
                    index += 1
                    break
            index += 1
    return strings


def _extract_pdf_with_pypdf(raw: bytes) -> list[str] | None:
    """Use pypdf when it is installed; return None when unavailable."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        reader = PdfReader(io.BytesIO(raw))
        if getattr(reader, "is_encrypted", False):
            raise DocumentExtractionError(
                "encrypted_pdf", "Encrypted PDF documents are not indexed."
            )
        pages: list[str] = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                pages.append(text)
        return pages
    except DocumentExtractionError:
        raise
    except Exception:
        raise DocumentExtractionError(
            "invalid_pdf", "The PDF document could not be read safely."
        ) from None


def _extract_pdf_fallback(raw: bytes) -> list[str]:
    """Best-effort text extraction for simple uncompressed/Flate PDF streams.

    This intentionally never claims page numbers: it extracts text from content
    streams without reliable page mapping. Scanned/image/encrypted PDFs yield a
    clear unsupported error instead of invented content.
    """
    if b"%PDF-" not in raw[:1024]:
        raise DocumentExtractionError("invalid_pdf", "The file is not a valid PDF document.")
    if b"/Encrypt" in raw:
        raise DocumentExtractionError("encrypted_pdf", "Encrypted PDF documents are not indexed.")
    stream_re = re.compile(rb"stream(?:\r\n|\n|\r)(.*?)(?:\r\n|\n|\r)?endstream", re.DOTALL)
    texts: list[str] = []
    for count, match in enumerate(stream_re.finditer(raw)):
        if count >= MAX_PDF_STREAMS:
            break
        prefix = raw[max(0, match.start() - 400):match.start()]
        stream = match.group(1)
        if b"/FlateDecode" in prefix:
            try:
                decompressed = zlib.decompress(stream)
            except Exception:
                continue
            if len(decompressed) > MAX_DOCUMENT_BYTES:
                continue
            stream = decompressed
        elif b"/Filter" in prefix:
            continue
        strings = _pdf_literal_strings(stream)
        if strings:
            texts.append(" ".join(strings))
    if not texts:
        raise DocumentExtractionError(
            "unsupported_pdf",
            "No extractable text was found in the PDF document.",
        )
    return texts


def extract_pdf_text(raw: bytes) -> str:
    """Extract text from PDF bytes without executing or trusting content."""
    if not raw:
        raise DocumentExtractionError("empty_document", "The document is empty.")
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise DocumentExtractionError(
            "file_too_large", "The document exceeds the safe indexing size limit."
        )
    pages = _extract_pdf_with_pypdf(raw)
    if pages is None:
        pages = _extract_pdf_fallback(raw)
    return "\n".join(page for page in pages if page and page.strip())


def normalize_document_text(text: str) -> str:
    """Normalize line endings/whitespace while preserving readable content."""
    if not isinstance(text, str):
        return ""
    value = text.replace("\r\n", "\n").replace("\r", "\n")
    value = _CONTROL_RE.sub("", value)
    value = value.replace("\t", " ")
    lines = [line.rstrip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = _MULTI_BLANK_LINES_RE.sub("\n\n", value)
    return value.strip()


def redact_sensitive_text(text: str) -> str:
    """Redact credential-like values from untrusted document text.

    This is a deterministic safety filter, not a guarantee that every possible
    secret format is detected. It covers common password/key/token assignments,
    bearer tokens, URL credentials, table cells and private-key blocks.
    """
    if not isinstance(text, str) or not text:
        return ""
    value = _PRIVATE_KEY_RE.sub("[REDACTED PRIVATE KEY]", text)
    value = _BEARER_RE.sub(r"\1" + REDACTED, value)
    value = _KEYWORD_SECRET_RE.sub(r"\1\2" + REDACTED, value)
    value = _TABLE_SECRET_RE.sub(r"\1" + REDACTED, value)
    value = _URL_CREDENTIALS_RE.sub(r"\1" + REDACTED + "@", value)
    value = _KNOWN_TOKEN_RE.sub(REDACTED, value)
    return value


def _extract_csv_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    reader = csv.reader(io.StringIO(normalized))
    rows: list[list[str]] = []
    try:
        for index, row in enumerate(reader):
            if index >= MAX_CSV_ROWS:
                break
            if row and any(cell.strip() for cell in row):
                rows.append(row)
    except csv.Error:
        raise DocumentExtractionError(
            "invalid_csv", "The CSV document could not be parsed safely."
        ) from None
    if not rows:
        return ""
    if len(rows) == 1:
        return " | ".join(cell.strip() for cell in rows[0] if cell.strip())
    header = [cell.strip() for cell in rows[0]]
    lines: list[str] = []
    for row in rows[1:]:
        pairs: list[str] = []
        for column_index, cell in enumerate(row):
            value = cell.strip()
            if not value:
                continue
            name = (
                header[column_index].strip()
                if column_index < len(header) and header[column_index].strip()
                else f"column_{column_index + 1}"
            )
            pairs.append(f"{name}: {value}")
        if pairs:
            lines.append(" | ".join(pairs))
    return "\n".join(lines) if lines else " | ".join(cell.strip() for cell in rows[0] if cell.strip())


def extract_document_text(raw: bytes, fmt: str) -> str:
    """Extract normalized, credential-redacted text for a supported format."""
    if not isinstance(raw, (bytes, bytearray)):
        raise DocumentExtractionError("invalid_document", "The document could not be read.")
    data = bytes(raw)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentExtractionError(
            "file_too_large", "The document exceeds the safe indexing size limit."
        )
    if not data or not data.strip():
        raise DocumentExtractionError("empty_document", "The document is empty.")
    if fmt == "pdf":
        extracted = extract_pdf_text(data)
    else:
        decoded = _decode_text_bytes(data)
        if fmt == "csv":
            extracted = _extract_csv_text(decoded)
        elif fmt in ("txt", "md"):
            extracted = decoded
        else:
            raise DocumentExtractionError(
                "unsupported_format", "The document format is not supported."
            )
    normalized = normalize_document_text(extracted)
    if not normalized:
        raise DocumentExtractionError("empty_document", "The document is empty.")
    redacted = normalize_document_text(redact_sensitive_text(normalized))
    if not redacted:
        raise DocumentExtractionError("empty_document", "The document is empty.")
    return redacted


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or not (MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE)
    ):
        raise ValueError(
            f"chunk_size must be an integer between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}."
        )
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or not (0 <= chunk_overlap <= MAX_CHUNK_OVERLAP)
        or chunk_overlap >= chunk_size
    ):
        raise ValueError(
            "chunk_overlap must be a non-negative integer smaller than chunk_size "
            f"and at most {MAX_CHUNK_OVERLAP}."
        )
    return chunk_size, chunk_overlap


def _pick_chunk_end(text: str, start: int, hard_end: int) -> int:
    window = text[start:hard_end]
    minimum = max(1, len(window) // 2)
    paragraph = window.rfind("\n\n")
    if paragraph >= minimum:
        return start + paragraph + 1
    newline = window.rfind("\n")
    if newline >= minimum:
        return start + newline + 1
    sentence = max(window.rfind(". "), window.rfind("? "), window.rfind("! "), window.rfind("; "))
    if sentence >= minimum:
        return start + sentence + 1
    whitespace = window.rfind(" ")
    if whitespace >= minimum:
        return start + whitespace + 1
    return hard_end


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split normalized document text into overlapping, readable chunks.

    Chunk boundaries prefer paragraph, line, sentence and whitespace breaks.
    Each returned mapping preserves deterministic metadata: zero-based
    ``chunk_index``, character offsets and 1-based line numbers. ``page`` is
    present only as metadata and stays ``None`` unless a parser provided it.
    """
    size, overlap = validate_chunk_settings(chunk_size, chunk_overlap)
    if not isinstance(text, str) or not text.strip():
        return []
    chunks: list[dict[str, Any]] = []
    length = len(text)
    start = 0
    while start < length:
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break
        hard_end = min(length, start + size)
        if hard_end >= length:
            end = length
        else:
            end = _pick_chunk_end(text, start, hard_end)
            if end <= start or end - start > size:
                end = hard_end
        raw_chunk = text[start:end]
        if raw_chunk.strip():
            leading = len(raw_chunk) - len(raw_chunk.lstrip())
            content = raw_chunk.strip()
            char_start = start + leading
            char_end = char_start + len(content)
            line_start = text.count("\n", 0, char_start) + 1
            line_end = text.count("\n", 0, max(char_start, char_end - 1)) + 1
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "content": content,
                    "char_start": char_start,
                    "char_end": char_end,
                    "line_start": line_start,
                    "line_end": line_end,
                    "page": None,
                }
            )
        if end >= length:
            break
        if overlap > 0:
            next_start = max(start + 1, end - overlap)
            adjusted = next_start
            # Prefer starting the overlap at a word boundary without moving past
            # the previous chunk end (which would drop content).
            while (
                adjusted < end
                and (adjusted - next_start) < 60
                and not text[adjusted].isspace()
            ):
                adjusted += 1
            if adjusted < end:
                next_start = adjusted
        else:
            next_start = end
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


__all__ = [
    "FORMAT_BY_SUFFIX",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_FORMATS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "MIN_CHUNK_SIZE",
    "MAX_CHUNK_SIZE",
    "MAX_CHUNK_OVERLAP",
    "MAX_DOCUMENT_BYTES",
    "REDACTED",
    "DocumentExtractionError",
    "detect_format",
    "extract_pdf_text",
    "normalize_document_text",
    "redact_sensitive_text",
    "extract_document_text",
    "validate_chunk_settings",
    "chunk_text",
]
