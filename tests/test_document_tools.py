"""Day 7 tests for the local document-metadata tools."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.mock_store import DOCUMENTS_DIR_ENV_VAR, TOOL_DB_PATH_ENV_VAR
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.document_tools import (
    DOCUMENT_TYPES,
    PUBLIC_COLUMNS,
    get_document,
    get_manufacturing_document,
    list_documents,
    list_manufacturing_documents,
    register_document,
    register_manufacturing_document,
    search_documents,
    search_manufacturing_documents,
)
from tests._day7_helpers import (
    assert_database_error,
    assert_invalid,
    assert_not_found,
    assert_success,
)

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path | str]:
    tools_db = tmp_path / "mock_tools.db"
    documents = tmp_path / "documents"
    (documents / "orders").mkdir(parents=True)
    content = "CONFIDENTIAL PURCHASE ORDER CONTENT - must never be returned"
    po_file = documents / "orders" / "po-001.txt"
    po_file.write_text(content, encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE SECRET CONTENT", encoding="utf-8")
    return {
        "tmp": tmp_path,
        "db": tools_db,
        "docs": documents,
        "po": po_file,
        "outside": outside,
        "content": content,
    }


def test_register_and_get_document_with_verified_file(workspace):
    content_before = workspace["po"].read_bytes()
    hash_before = hashlib.sha256(content_before).hexdigest()

    result = assert_success(
        register_document(
            "Purchase order 2026-001",
            "purchase_order",
            "commercial",
            "PO-2026-001",
            file_path="orders/po-001.txt",
            documents_dir=workspace["docs"],
            db_path=workspace["db"],
        )
    )
    assert result["metadata_only"] is True
    assert result["contents_included"] is False
    assert str(workspace["content"]) not in json.dumps(result)
    document = result["document"]
    assert document["document_id"] == "DOC-000001"
    assert document["title"] == "Purchase order 2026-001"
    assert document["document_type"] == "purchase_order"
    assert document["category"] == "commercial"
    assert document["reference"] == "PO-2026-001"
    assert document["file_path"] == "orders/po-001.txt"
    assert document["file_verified"] is True
    assert document["file_status"] == "verified"
    assert document["file_size_bytes"] == len(content_before)
    assert TIMESTAMP_RE.fullmatch(document["file_verified_at"])
    assert TIMESTAMP_RE.fullmatch(document["created_at"])
    assert TIMESTAMP_RE.fullmatch(document["updated_at"])
    assert set(document) == set(PUBLIC_COLUMNS) | {"file_status"}

    fetched = assert_success(get_document(document["document_id"], db_path=workspace["db"]))
    assert fetched["document"] == document
    assert fetched["contents_included"] is False
    assert fetched["metadata_only"] is True

    # Backslash references are normalized to a safe relative POSIX-style path.
    normalized = assert_success(
        register_document(
            "Purchase order copy",
            "purchase_order",
            "commercial",
            "PO-2026-002",
            file_path="orders\\po-001.txt",
            documents_dir=workspace["docs"],
            db_path=workspace["db"],
        )
    )["document"]
    assert normalized["file_path"] == "orders/po-001.txt"
    assert normalized["file_verified"] is True

    # Registering metadata never modifies the referenced file.
    assert workspace["po"].read_bytes() == content_before
    assert hashlib.sha256(workspace["po"].read_bytes()).hexdigest() == hash_before

    assert_not_found(
        get_document("DOC-999999", db_path=workspace["db"]), "document_not_found"
    )
    for bad_id in (None, 123, "", "   ", "bad id!", "D" * 65):
        assert_invalid(
            get_document(bad_id, db_path=workspace["db"]),  # type: ignore[arg-type]
            "invalid_document_id",
        )


def test_register_document_without_file_and_missing_file_is_honest(workspace):
    no_file = assert_success(
        register_document(
            "Production report without file",
            "production_report",
            "production",
            "PR-2026-010",
            db_path=workspace["db"],
        )
    )["document"]
    assert no_file["document_id"] == "DOC-000001"
    assert no_file["file_path"] is None
    assert no_file["file_verified"] is False
    assert no_file["file_status"] == "not_provided"
    assert no_file["file_size_bytes"] is None
    assert no_file["file_verified_at"] is None

    missing_file_path = workspace["docs"] / "orders" / "missing.pdf"
    missing_result = register_document(
        "Quality report with missing file",
        "quality_report",
        "quality",
        "QR-2026-011",
        file_path="orders/missing.pdf",
        documents_dir=workspace["docs"],
        db_path=workspace["db"],
    )
    missing = assert_success(missing_result)["document"]
    assert missing["document_id"] == "DOC-000002"
    assert missing["file_path"] == "orders/missing.pdf"
    assert missing["file_verified"] is False
    assert missing["file_status"] == "unverified_not_found"
    assert missing["file_size_bytes"] is None
    assert missing["file_verified_at"] is None
    assert not missing_file_path.exists()
    assert missing["file_status"] == "unverified_not_found"
    assert missing["file_status"] != "verified"

    fetched = assert_success(
        get_document(missing["document_id"], db_path=workspace["db"])
    )["document"]
    assert fetched == missing
    assert not missing_file_path.exists()


def test_register_document_metadata_validation_and_supported_types(workspace):
    for title in ("", "   ", None, 123, "x" * 201, "bad\ntitle", "bad\x00title"):
        assert_invalid(
            register_document(
                title,  # type: ignore[arg-type]
                "purchase_order",
                "commercial",
                "PO-2026-001",
                db_path=workspace["db"],
            ),
            "invalid_title",
        )

    for document_type in ("", "receipt", "PURCHASE_ORDER", None, 123):
        assert_invalid(
            register_document(
                "Document title",
                document_type,  # type: ignore[arg-type]
                "commercial",
                "PO-2026-001",
                db_path=workspace["db"],
            ),
            "invalid_document_type",
        )

    for category in ("", "sales", "COMMERCIAL", None, 123):
        assert_invalid(
            register_document(
                "Document title",
                "purchase_order",
                category,  # type: ignore[arg-type]
                "PO-2026-001",
                db_path=workspace["db"],
            ),
            "invalid_category",
        )

    for reference in (
        "",
        "   ",
        "ab",
        "x" * 65,
        "bad reference",
        "../etc/passwd",
        "a/b/../c",
        "REF;DROP",
        None,
        123,
        "REF\x00-001",
    ):
        assert_invalid(
            register_document(
                "Document title",
                "purchase_order",
                "commercial",
                reference,  # type: ignore[arg-type]
                db_path=workspace["db"],
            ),
            "invalid_reference",
        )

    assert_invalid(
        register_document(
            "Document title",
            "purchase_order",
            "commercial",
            "PO-2026-001",
            file_path=123,  # type: ignore[arg-type]
            documents_dir=workspace["docs"],
            db_path=workspace["db"],
        ),
        "invalid_file_path",
    )

    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 0

    type_categories = {
        "purchase_order": "commercial",
        "invoice": "commercial",
        "production_report": "production",
        "dispatch_note": "logistics",
        "quality_report": "quality",
        "inventory_report": "inventory",
        "other": "other",
    }
    assert set(type_categories) == set(DOCUMENT_TYPES)
    for index, (document_type, category) in enumerate(type_categories.items(), start=1):
        created = assert_success(
            register_document(
                f"Document {document_type}",
                document_type,
                category,
                f"REF-TYPE-{index:03d}",
                db_path=workspace["db"],
            )
        )["document"]
        assert created["document_type"] == document_type
        assert created["category"] == category

    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 7

    for duplicate_reference in ("REF-TYPE-001", "ref-type-001", "  Ref-Type-001  "):
        assert_invalid(
            register_document(
                "Duplicate reference",
                "purchase_order",
                "commercial",
                duplicate_reference,
                db_path=workspace["db"],
            ),
            "duplicate_document_reference",
        )
    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 7


def test_file_reference_path_traversal_and_unsafe_paths_are_rejected(workspace):
    outside_before = workspace["outside"].read_bytes()
    po_before = workspace["po"].read_bytes()

    unsafe_paths = [
        "../outside.txt",
        "orders/../../outside.txt",
        "orders\\..\\..\\outside.txt",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "c:/temp/file.txt",
        "\\\\server\\share\\file.txt",
        "//server/share/file.txt",
        "file:///etc/passwd",
        "orders//po-001.txt",
        "./orders/po-001.txt",
        "orders/./po-001.txt",
        "orders/",
        "",
        "   ",
        "a" * 256,
        "orders/po-001.txt\x00.jpg",
        "orders/po-001.txt\n",
        "orders/po-001.txt:stream",
        "orders",
        "orders/..",
    ]
    for index, unsafe_path in enumerate(unsafe_paths, start=1):
        result = register_document(
            "Unsafe document",
            "purchase_order",
            "commercial",
            f"UNSAFE-{index:03d}",
            file_path=unsafe_path,
            documents_dir=workspace["docs"],
            db_path=workspace["db"],
        )
        assert_invalid(result, "invalid_file_path")
        assert str(workspace["content"]) not in json.dumps(result)
        assert "OUTSIDE SECRET CONTENT" not in json.dumps(result)

    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 0
    assert workspace["outside"].read_bytes() == outside_before
    assert workspace["po"].read_bytes() == po_before


def test_symlink_or_junction_escape_outside_documents_directory_is_rejected(
    workspace,
):
    outside_dir = workspace["tmp"] / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("OUTSIDE SECRET", encoding="utf-8")

    link_path = workspace["docs"] / "escape-link"
    if os.name == "nt":
        # Directory junctions can be created without administrator privileges.
        assert shutil.which("cmd") is not None
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(outside_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        relative_path = "escape-link/secret.txt"
    else:
        link_path.symlink_to(outside_dir, target_is_directory=True)
        relative_path = "escape-link/secret.txt"

    result = register_document(
        "Link escape",
        "purchase_order",
        "commercial",
        "LINK-ESCAPE-001",
        file_path=relative_path,
        documents_dir=workspace["docs"],
        db_path=workspace["db"],
    )
    assert_invalid(result, "invalid_file_path")
    assert "OUTSIDE SECRET" not in json.dumps(result)
    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 0

    if link_path.exists():
        if os.name == "nt":
            link_path.rmdir()
        else:
            link_path.unlink()


def test_document_search_list_filters_and_pagination(workspace):
    documents = [
        (
            "Purchase order for aluminium",
            "purchase_order",
            "commercial",
            "PO-2026-001",
            "orders/po-001.txt",
        ),
        (
            "Invoice for mounting brackets",
            "invoice",
            "commercial",
            "INV-2026-001",
            None,
        ),
        (
            "Daily production report",
            "production_report",
            "production",
            "PR-2026-001",
            None,
        ),
        (
            "Dispatch note for order 101",
            "dispatch_note",
            "logistics",
            "DN-2026-001",
            None,
        ),
        (
            "Quality inspection report",
            "quality_report",
            "quality",
            "QR-2026-001",
            None,
        ),
        (
            "Inventory stock report",
            "inventory_report",
            "inventory",
            "IR-2026-001",
            None,
        ),
    ]
    ids: list[str] = []
    for title, doc_type, category, reference, file_path in documents:
        created = assert_success(
            register_document(
                title,
                doc_type,
                category,
                reference,
                file_path=file_path,
                documents_dir=workspace["docs"],
                db_path=workspace["db"],
            )
        )["document"]
        ids.append(created["document_id"])

    reports = assert_success(search_documents("REPORT", db_path=workspace["db"]))
    assert [row["document_id"] for row in reports["records"]] == [
        ids[2],
        ids[4],
        ids[5],
    ]
    assert reports["query"] == "REPORT"
    assert reports["search_columns"] == ["title", "reference"]
    assert reports["contents_included"] is False
    assert reports["metadata_only"] is True
    assert str(workspace["content"]) not in json.dumps(reports)

    assert [
        row["document_id"]
        for row in assert_success(search_documents("invoice", db_path=workspace["db"]))[
            "records"
        ]
    ] == [ids[1]]
    assert [
        row["document_id"]
        for row in assert_success(
            search_documents("PURCHASE", db_path=workspace["db"])
        )["records"]
    ] == [ids[0]]

    by_reference = assert_success(
        search_documents("PO-2026", columns=["reference"], db_path=workspace["db"])
    )
    assert [row["document_id"] for row in by_reference["records"]] == [ids[0]]
    assert by_reference["search_columns"] == ["reference"]
    assert (
        assert_success(
            search_documents("PO-2026", columns=["title"], db_path=workspace["db"])
        )["records"]
        == []
    )

    assert [
        row["document_id"]
        for row in assert_success(
            search_documents(filters={"category": "quality"}, db_path=workspace["db"])
        )["records"]
    ] == [ids[4]]
    assert [
        row["document_id"]
        for row in assert_success(
            search_documents(
                filters={"document_type": "dispatch_note"}, db_path=workspace["db"]
            )
        )["records"]
    ] == [ids[3]]
    by_title = assert_success(
        search_documents(
            filters={"title": "Invoice for mounting brackets"}, db_path=workspace["db"]
        )
    )
    assert [row["document_id"] for row in by_title["records"]] == [ids[1]]
    assert by_title["query"] == ""
    by_ref_filter = assert_success(
        search_documents(
            filters={"reference": "inv-2026-001"}, db_path=workspace["db"]
        )
    )
    assert [row["document_id"] for row in by_ref_filter["records"]] == [ids[1]]
    assert by_ref_filter["filters"] == {"reference": "inv-2026-001"}

    combined = assert_success(
        search_documents(
            "invoice",
            filters={"category": "commercial", "document_type": "invoice"},
            db_path=workspace["db"],
        )
    )
    assert [row["document_id"] for row in combined["records"]] == [ids[1]]
    assert combined["filters"] == {
        "category": "commercial",
        "document_type": "invoice",
    }

    empty = assert_success(search_documents("", db_path=workspace["db"]))
    assert empty["records"] == []
    assert empty["count"] == 0
    assert empty["has_more"] is False
    assert (
        assert_success(search_documents("   ", db_path=workspace["db"]))["records"] == []
    )

    listed = assert_success(list_documents(db_path=workspace["db"]))
    assert [row["document_id"] for row in listed["records"]] == ids
    assert listed["count"] == 6
    assert listed["contents_included"] is False

    filtered_list = assert_success(
        list_documents(filters={"category": "commercial"}, db_path=workspace["db"])
    )
    assert [row["document_id"] for row in filtered_list["records"]] == [
        ids[0],
        ids[1],
    ]

    page = assert_success(list_documents(limit=2, offset=0, db_path=workspace["db"]))
    assert [row["document_id"] for row in page["records"]] == [ids[0], ids[1]]
    assert page["count"] == 2
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert page["has_more"] is True

    second = assert_success(list_documents(limit=2, offset=2, db_path=workspace["db"]))
    assert [row["document_id"] for row in second["records"]] == [ids[2], ids[3]]
    assert second["has_more"] is True

    last = assert_success(list_documents(limit=2, offset=4, db_path=workspace["db"]))
    assert [row["document_id"] for row in last["records"]] == [ids[4], ids[5]]
    assert last["has_more"] is False

    past_end = assert_success(list_documents(limit=2, offset=6, db_path=workspace["db"]))
    assert past_end["records"] == []
    assert past_end["count"] == 0
    assert past_end["has_more"] is False


def test_document_search_and_list_validation_and_boundaries(workspace):
    db_path = workspace["db"]
    for query in (None, 123, 1.5, ["report"], {"q": "report"}):
        assert_invalid(search_documents(query, db_path=db_path), "invalid_query")  # type: ignore[arg-type]
    assert_invalid(search_documents("x" * 201, db_path=db_path), "invalid_query")
    assert_invalid(search_documents("x\x00y", db_path=db_path), "invalid_query")

    for columns in (
        "title",
        b"title",
        [],
        ["title", "title"],
        ["file_path"],
        ["document_type"],
        ["category"],
        [123],
    ):
        assert_invalid(
            search_documents("a", columns=columns, db_path=db_path),  # type: ignore[arg-type]
            "invalid_column",
        )

    for filters in (["category"], "category", 123):
        assert_invalid(
            search_documents("a", filters=filters, db_path=db_path),  # type: ignore[arg-type]
            "invalid_filter_value",
        )
    for filters in (
        {"file_verified": True},
        {"file_path": "orders/po-001.txt"},
        {"id": "DOC-000001"},
        {"category": "commercial", "extra": "x"},
    ):
        assert_invalid(
            search_documents("a", filters=filters, db_path=db_path),
            "invalid_filter_column",
        )
    invalid_filter_cases = [
        {"category": "sales"},
        {"category": "COMMERCIAL"},
        {"category": None},
        {"document_type": "receipt"},
        {"document_type": "PURCHASE_ORDER"},
        {"title": ""},
        {"title": "   "},
        {"title": "x" * 201},
        {"title": 123},
        {"title": "bad\x00title"},
        {"reference": "ab"},
        {"reference": "../etc/passwd"},
        {"reference": "bad reference"},
        {"reference": None},
    ]
    for filters in invalid_filter_cases:
        assert_invalid(
            search_documents("a", filters=filters, db_path=db_path),
            "invalid_filter_value",
        )

    for limit in (0, -1, 101, 2.5, "2", True, False, None):
        assert_invalid(
            search_documents("a", limit=limit, db_path=db_path),  # type: ignore[arg-type]
            "invalid_limit",
        )
    for offset in (-1, 1_000_001, 10**12, 1.5, "0", True, False, None):
        assert_invalid(
            search_documents("a", offset=offset, db_path=db_path),  # type: ignore[arg-type]
            "invalid_offset",
        )
    assert_invalid(
        list_documents(filters={"category": "sales"}, db_path=db_path),
        "invalid_filter_value",
    )
    assert_invalid(list_documents(limit=0, db_path=db_path), "invalid_limit")

    max_query = assert_success(search_documents("q" * 200, db_path=db_path))
    assert max_query["count"] == 0
    max_bounds = assert_success(
        search_documents("a", limit=100, offset=1_000_000, db_path=db_path)
    )
    assert max_bounds["records"] == []
    assert max_bounds["limit"] == 100
    assert max_bounds["offset"] == 1_000_000


def test_register_document_invalid_documents_directory_configuration(workspace):
    for index, documents_dir in enumerate(("", 123, workspace["outside"]), start=1):
        result = register_document(
            "Document",
            "purchase_order",
            "commercial",
            f"DIR-ERR-{index:03d}",
            file_path="orders/po-001.txt",
            documents_dir=documents_dir,  # type: ignore[arg-type]
            db_path=workspace["db"],
        )
        assert_database_error(result, "invalid_documents_dir")
        assert str(workspace["tmp"]) not in json.dumps(result)
    assert assert_success(list_documents(db_path=workspace["db"]))["count"] == 0


def test_document_database_failures_are_safe(workspace):
    corrupt = workspace["tmp"] / "corrupt_tools.db"
    corrupt.write_bytes(b"this is not a sqlite database")
    results = [
        register_document(
            "Document",
            "purchase_order",
            "commercial",
            "PO-2026-001",
            db_path=corrupt,
        ),
        get_document("DOC-000001", db_path=corrupt),
        search_documents("document", db_path=corrupt),
        list_documents(db_path=corrupt),
    ]
    for result in results:
        assert_database_error(result, "storage_error")
        assert str(corrupt) not in json.dumps(result)

    invalid_path = register_document(
        "Document",
        "purchase_order",
        "commercial",
        "PO-2026-001",
        db_path="",
    )
    assert_database_error(invalid_path, "invalid_store_path")

    directory = workspace["tmp"] / "db_is_a_directory"
    directory.mkdir()
    dir_error = list_documents(db_path=directory)
    assert_database_error(dir_error, "storage_error")
    assert str(directory) not in json.dumps(dir_error)

    fresh = workspace["tmp"] / "fresh" / "tools.db"
    assert_not_found(get_document("DOC-999999", db_path=fresh), "document_not_found")
    assert fresh.exists()


def test_document_langchain_wrappers_use_env_and_return_json(workspace, monkeypatch):
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(workspace["db"]))
    monkeypatch.setenv(DOCUMENTS_DIR_ENV_VAR, str(workspace["docs"]))

    wrappers = (
        register_manufacturing_document,
        get_manufacturing_document,
        search_manufacturing_documents,
        list_manufacturing_documents,
    )
    for wrapper in wrappers:
        assert "db_path" not in wrapper.args
        assert "documents_dir" not in wrapper.args
        assert wrapper not in TOOLS
        assert wrapper.name not in {tool.name for tool in TOOLS}
    assert [tool.name for tool in TOOLS] == ["lookup_record", "send_message"]
    assert NEEDS_APPROVAL == {"send_message"}

    registered_raw = register_manufacturing_document.invoke(
        {
            "title": "Purchase order 2026-001",
            "document_type": "purchase_order",
            "category": "commercial",
            "reference": "PO-2026-001",
            "file_path": "orders/po-001.txt",
        }
    )
    assert isinstance(registered_raw, str)
    assert str(workspace["content"]) not in registered_raw
    registered = json.loads(registered_raw)
    document_id = assert_success(registered)["document"]["document_id"]
    assert registered["data"]["document"]["file_verified"] is True
    assert registered["data"]["document"]["file_status"] == "verified"
    assert registered["data"]["contents_included"] is False

    missing_file = json.loads(
        register_manufacturing_document.invoke(
            {
                "title": "Invoice 2026-001",
                "document_type": "invoice",
                "category": "commercial",
                "reference": "INV-2026-001",
                "file_path": "orders/not-there.pdf",
            }
        )
    )
    assert missing_file["data"]["document"]["file_verified"] is False
    assert missing_file["data"]["document"]["file_status"] == "unverified_not_found"

    fetched = json.loads(
        get_manufacturing_document.invoke({"document_id": document_id})
    )
    assert fetched == get_document(document_id)
    assert fetched["data"]["document"]["title"] == "Purchase order 2026-001"

    searched = json.loads(
        search_manufacturing_documents.invoke(
            {
                "query": "PURCHASE",
                "filters": {"category": "commercial", "document_type": "purchase_order"},
                "limit": 5,
            }
        )
    )
    assert [row["document_id"] for row in searched["data"]["records"]] == [document_id]
    assert searched["data"]["contents_included"] is False

    listed = json.loads(
        list_manufacturing_documents.invoke({"filters": {"category": "commercial"}})
    )
    assert [row["document_id"] for row in listed["data"]["records"]] == [
        document_id,
        missing_file["data"]["document"]["document_id"],
    ]

    error_payloads = [
        json.loads(
            get_manufacturing_document.invoke({"document_id": "DOC-999999"})
        ),
        json.loads(
            register_manufacturing_document.invoke(
                {
                    "title": "Unsafe",
                    "document_type": "purchase_order",
                    "category": "commercial",
                    "reference": "UNSAFE-001",
                    "file_path": "../outside.txt",
                }
            )
        ),
        json.loads(
            register_manufacturing_document.invoke(
                {
                    "title": "Bad type",
                    "document_type": "receipt",
                    "category": "commercial",
                    "reference": "BAD-TYPE-001",
                }
            )
        ),
        json.loads(
            register_manufacturing_document.invoke(
                {
                    "title": "Duplicate",
                    "document_type": "purchase_order",
                    "category": "commercial",
                    "reference": "po-2026-001",
                }
            )
        ),
        json.loads(search_manufacturing_documents.invoke({"query": "a", "limit": 0})),
    ]
    assert_not_found(error_payloads[0], "document_not_found")
    assert_invalid(error_payloads[1], "invalid_file_path")
    assert_invalid(error_payloads[2], "invalid_document_type")
    assert_invalid(error_payloads[3], "duplicate_document_reference")
    assert_invalid(error_payloads[4], "invalid_limit")
