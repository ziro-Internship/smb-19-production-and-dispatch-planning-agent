"""Day 7 tests for the local simulated payment tools."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.payment_tools import (
    MAX_AMOUNT_MINOR,
    PUBLIC_COLUMNS,
    create_payment,
    create_simulated_payment,
    get_payment,
    get_simulated_payment,
    list_payments,
    list_simulated_payments,
    search_payments,
    search_simulated_payments,
    update_payment_status,
    update_simulated_payment_status,
)
from tests._day7_helpers import (
    assert_database_error,
    assert_invalid,
    assert_not_found,
    assert_success,
)

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


@pytest.fixture
def tools_db(tmp_path: Path) -> Path:
    return tmp_path / "mock_tools.db"


def test_create_and_get_simulated_payment(tools_db):
    created = assert_success(
        create_payment(
            "Acme Components (Fictional)",
            125000,
            "INR",
            "PO-2026-001",
            description="50% advance for mounting brackets",
            db_path=tools_db,
        )
    )
    assert created["simulated"] is True
    assert created["gateway"] == "local_mock"
    assert created["mock_backend"] == "local_sqlite"
    payment = created["payment"]
    assert payment["payment_id"] == "PAY-000001"
    assert payment["payment_reference"] == "PO-2026-001"
    assert payment["payee"] == "Acme Components (Fictional)"
    assert payment["amount_minor"] == 125000
    assert payment["currency"] == "INR"
    assert payment["description"] == "50% advance for mounting brackets"
    assert payment["status"] == "pending"
    assert payment["simulated"] is True
    assert payment["completed_at"] is None
    assert payment["status_note"] is None
    assert TIMESTAMP_RE.fullmatch(payment["created_at"])
    assert TIMESTAMP_RE.fullmatch(payment["updated_at"])
    assert set(payment) == set(PUBLIC_COLUMNS)

    second = assert_success(
        create_payment(
            "Beta Components (Fictional)",
            1,
            "JPY",
            "INV-2026-002",
            description="   ",
            db_path=tools_db,
        )
    )["payment"]
    assert second["payment_id"] == "PAY-000002"
    assert second["amount_minor"] == 1
    assert second["currency"] == "JPY"
    assert second["description"] is None

    fetched = assert_success(get_payment(payment["payment_id"], db_path=tools_db))
    assert fetched["payment"] == payment
    assert fetched["simulated"] is True
    assert fetched["gateway"] == "local_mock"

    assert_not_found(get_payment("PAY-999999", db_path=tools_db), "payment_not_found")
    for bad_id in (None, 123, "", "   ", "bad id!", "P" * 65):
        assert_invalid(get_payment(bad_id, db_path=tools_db), "invalid_payment_id")  # type: ignore[arg-type]


def test_payment_search_list_filters_and_pagination(tools_db):
    p1 = assert_success(
        create_payment(
            "Alpha Precision (Fictional)",
            125000,
            "INR",
            "PO-2026-001",
            description="Advance for mounting brackets",
            db_path=tools_db,
        )
    )["payment"]["payment_id"]
    p2 = assert_success(
        create_payment(
            "Beta Components (Fictional)",
            250000,
            "USD",
            "INV-2026-010",
            description="Export tooling invoice",
            db_path=tools_db,
        )
    )["payment"]["payment_id"]
    p3 = assert_success(
        create_payment(
            "Gamma Hydraulics (Fictional)",
            99000,
            "EUR",
            "PO-2026-003",
            description="Hydraulic valve deposit",
            db_path=tools_db,
        )
    )["payment"]["payment_id"]
    p4 = assert_success(
        create_payment(
            "Delta Assemblies (Fictional)",
            500000,
            "INR",
            "INV_2026_011",
            description="100% payment for assemblies",
            db_path=tools_db,
        )
    )["payment"]["payment_id"]

    assert_success(update_payment_status(p1, "processing", db_path=tools_db))
    assert_success(update_payment_status(p3, "cancelled", db_path=tools_db))
    assert_success(update_payment_status(p4, "processing", db_path=tools_db))

    by_payee = assert_success(search_payments("ALPHA", db_path=tools_db))
    assert [row["payment_id"] for row in by_payee["records"]] == [p1]
    assert by_payee["query"] == "ALPHA"
    assert by_payee["search_columns"] == [
        "payment_reference",
        "payee",
        "description",
    ]
    assert by_payee["simulated"] is True
    assert by_payee["mock_backend"] == "local_sqlite"

    by_description = assert_success(search_payments("invoice", db_path=tools_db))
    assert [row["payment_id"] for row in by_description["records"]] == [p2]

    only_reference = assert_success(
        search_payments("PO-2026", columns=["payment_reference"], db_path=tools_db)
    )
    assert [row["payment_id"] for row in only_reference["records"]] == [p1, p3]
    assert only_reference["search_columns"] == ["payment_reference"]
    assert (
        assert_success(
            search_payments("PO-2026", columns=["payee"], db_path=tools_db)
        )["records"]
        == []
    )

    filter_only = assert_success(
        search_payments(filters={"currency": "INR"}, db_path=tools_db)
    )
    assert [row["payment_id"] for row in filter_only["records"]] == [p1, p4]
    assert filter_only["query"] == ""
    assert filter_only["filters"] == {"currency": "INR"}

    combined = assert_success(
        search_payments(
            "",
            filters={"status": "processing", "currency": "INR"},
            db_path=tools_db,
        )
    )
    assert [row["payment_id"] for row in combined["records"]] == [p1, p4]
    assert combined["filters"] == {"status": "processing", "currency": "INR"}

    usd_pending = assert_success(
        search_payments(
            "tooling", filters={"status": "pending", "currency": "USD"}, db_path=tools_db
        )
    )
    assert [row["payment_id"] for row in usd_pending["records"]] == [p2]

    # Wildcard characters are literal, not SQL patterns.
    percent = assert_success(search_payments("%", db_path=tools_db))
    assert [row["payment_id"] for row in percent["records"]] == [p4]
    underscore = assert_success(search_payments("_", db_path=tools_db))
    assert [row["payment_id"] for row in underscore["records"]] == [p4]

    empty = assert_success(search_payments("", db_path=tools_db))
    assert empty["records"] == []
    assert empty["count"] == 0
    assert empty["has_more"] is False
    assert assert_success(search_payments("   ", db_path=tools_db))["records"] == []

    all_matching = assert_success(
        search_payments("fictional", db_path=tools_db)
    )
    assert [row["payment_id"] for row in all_matching["records"]] == [p1, p2, p3, p4]

    page = assert_success(
        search_payments("fictional", limit=2, offset=0, db_path=tools_db)
    )
    assert [row["payment_id"] for row in page["records"]] == [p1, p2]
    assert page["count"] == 2
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert page["has_more"] is True

    second = assert_success(
        search_payments("fictional", limit=2, offset=2, db_path=tools_db)
    )
    assert [row["payment_id"] for row in second["records"]] == [p3, p4]
    assert second["has_more"] is False

    past_end = assert_success(
        search_payments("fictional", limit=2, offset=4, db_path=tools_db)
    )
    assert past_end["records"] == []
    assert past_end["count"] == 0
    assert past_end["has_more"] is False

    listed = assert_success(list_payments(db_path=tools_db))
    assert [row["payment_id"] for row in listed["records"]] == [p1, p2, p3, p4]
    assert listed["simulated"] is True

    filtered_list = assert_success(
        list_payments(filters={"status": "processing"}, limit=1, offset=1, db_path=tools_db)
    )
    assert [row["payment_id"] for row in filtered_list["records"]] == [p4]
    assert filtered_list["has_more"] is False


def test_valid_payment_status_transitions_and_terminal_states(tools_db):
    p1 = assert_success(
        create_payment("Payee A", 1000, "INR", "REF-2026-A", db_path=tools_db)
    )["payment"]["payment_id"]
    processing = assert_success(
        update_payment_status(
            p1, "processing", note="Submitted to mock processor", db_path=tools_db
        )
    )
    assert processing["simulated"] is True
    assert processing["gateway"] == "local_mock"
    assert processing["payment"]["status"] == "processing"
    assert processing["payment"]["status_note"] == "Submitted to mock processor"
    assert processing["payment"]["completed_at"] is None

    completed = assert_success(
        update_payment_status(
            p1, "completed", note="Settled in mock ledger", db_path=tools_db
        )
    )["payment"]
    assert completed["status"] == "completed"
    assert completed["status_note"] == "Settled in mock ledger"
    assert TIMESTAMP_RE.fullmatch(completed["completed_at"])

    for next_status in ("pending", "processing", "failed", "cancelled", "completed"):
        assert_invalid(
            update_payment_status(p1, next_status, db_path=tools_db),
            "invalid_status_transition",
        )
    assert assert_success(get_payment(p1, db_path=tools_db))["payment"]["status"] == "completed"

    p2 = assert_success(
        create_payment("Payee B", 2000, "USD", "REF-2026-B", db_path=tools_db)
    )["payment"]["payment_id"]
    assert assert_success(
        update_payment_status(p2, "failed", note="Simulated decline", db_path=tools_db)
    )["payment"]["status"] == "failed"
    assert_invalid(
        update_payment_status(p2, "pending", db_path=tools_db),
        "invalid_status_transition",
    )

    p3 = assert_success(
        create_payment("Payee C", 3000, "EUR", "REF-2026-C", db_path=tools_db)
    )["payment"]["payment_id"]
    assert assert_success(
        update_payment_status(p3, "cancelled", db_path=tools_db)
    )["payment"]["status"] == "cancelled"
    assert_invalid(
        update_payment_status(p3, "processing", db_path=tools_db),
        "invalid_status_transition",
    )

    p4 = assert_success(
        create_payment("Payee D", 4000, "GBP", "REF-2026-D", db_path=tools_db)
    )["payment"]["payment_id"]
    assert_success(update_payment_status(p4, "processing", db_path=tools_db))
    assert assert_success(
        update_payment_status(p4, "failed", db_path=tools_db)
    )["payment"]["status"] == "failed"

    p5 = assert_success(
        create_payment("Payee E", 5000, "INR", "REF-2026-E", db_path=tools_db)
    )["payment"]["payment_id"]
    assert_success(update_payment_status(p5, "processing", db_path=tools_db))
    assert assert_success(
        update_payment_status(p5, "cancelled", db_path=tools_db)
    )["payment"]["status"] == "cancelled"


def test_invalid_payment_status_transitions_and_validation(tools_db):
    payment_id = assert_success(
        create_payment("Payee A", 1000, "INR", "REF-2026-A", db_path=tools_db)
    )["payment"]["payment_id"]

    for target in ("completed", "processing", "pending"):
        if target == "processing":
            continue
        assert_invalid(
            update_payment_status(payment_id, target, db_path=tools_db),
            "invalid_status_transition",
        )
    assert assert_success(get_payment(payment_id, db_path=tools_db))["payment"]["status"] == "pending"

    # pending -> processing is valid, but the note is validated before any write.
    for bad_note in ("", "   ", "x" * 501, 123, "bad\x00note"):
        assert_invalid(
            update_payment_status(
                payment_id, "processing", note=bad_note, db_path=tools_db  # type: ignore[arg-type]
            ),
            "invalid_status_note",
        )
    assert assert_success(get_payment(payment_id, db_path=tools_db))["payment"]["status"] == "pending"

    assert_success(update_payment_status(payment_id, "processing", db_path=tools_db))
    assert_invalid(
        update_payment_status(payment_id, "processing", db_path=tools_db),
        "invalid_status_transition",
    )
    assert_invalid(
        update_payment_status(payment_id, "pending", db_path=tools_db),
        "invalid_status_transition",
    )

    for bad_status in ("", "PENDING", "refunded", None, 123, ["pending"]):
        assert_invalid(
            update_payment_status(payment_id, bad_status, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_status",
        )

    assert_not_found(
        update_payment_status("PAY-999999", "processing", db_path=tools_db),
        "payment_not_found",
    )
    for bad_id in (None, 123, "", "bad id!"):
        assert_invalid(
            update_payment_status(bad_id, "processing", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_payment_id",
        )


def test_payment_creation_validation(tools_db):
    for amount in (
        0,
        -1,
        1.5,
        "100",
        True,
        False,
        None,
        MAX_AMOUNT_MINOR + 1,
        10**18,
    ):
        assert_invalid(
            create_payment("Payee", amount, "INR", "REF-2026-001", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_amount",
        )

    for payee in ("", "   ", None, 123, "x" * 201, "bad\npayee", "bad\x00payee"):
        assert_invalid(
            create_payment(payee, 1000, "INR", "REF-2026-001", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_payee",
        )

    for currency in ("", "inr", "USDX", "RUPEE", None, 123):
        assert_invalid(
            create_payment("Payee", 1000, currency, "REF-2026-001", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_currency",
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
            create_payment("Payee", 1000, "INR", reference, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_reference",
        )

    for description in (123, ["description"], "x" * 501, "bad\x00description", "bad\x07"):
        assert_invalid(
            create_payment(
                "Payee", 1000, "INR", "REF-2026-001", description=description, db_path=tools_db  # type: ignore[arg-type]
            ),
            "invalid_description",
        )

    assert assert_success(list_payments(db_path=tools_db))["count"] == 0

    # Valid boundary values and references containing allowed separators work.
    max_amount = assert_success(
        create_payment(
            "Payee",
            MAX_AMOUNT_MINOR,
            "INR",
            "REF-2026-001",
            description="Line one\nLine two",
            db_path=tools_db,
        )
    )["payment"]
    assert max_amount["amount_minor"] == MAX_AMOUNT_MINOR
    slash_reference = assert_success(
        create_payment("Payee", 1000, "USD", "PO/2026/001", db_path=tools_db)
    )["payment"]
    assert slash_reference["payment_reference"] == "PO/2026/001"


def test_duplicate_payment_references_are_rejected_case_insensitively(tools_db):
    assert_success(
        create_payment("Payee A", 1000, "INR", "PO-2026-001", db_path=tools_db)
    )
    for reference in ("PO-2026-001", "po-2026-001", "  Po-2026-001  "):
        assert_invalid(
            create_payment("Payee B", 2000, "USD", reference, db_path=tools_db),
            "duplicate_payment_reference",
        )

    assert_success(
        create_payment("Payee C", 3000, "EUR", "PO-2026-002", db_path=tools_db)
    )["payment"]
    listed = assert_success(list_payments(db_path=tools_db))
    assert listed["count"] == 2
    assert [row["payment_reference"] for row in listed["records"]] == [
        "PO-2026-001",
        "PO-2026-002",
    ]


def test_payment_search_and_list_validation_and_boundaries(tools_db):
    for query in (None, 123, 1.5, ["alpha"], {"q": "alpha"}):
        assert_invalid(search_payments(query, db_path=tools_db), "invalid_query")  # type: ignore[arg-type]
    assert_invalid(search_payments("x" * 201, db_path=tools_db), "invalid_query")
    assert_invalid(search_payments("x\x00y", db_path=tools_db), "invalid_query")

    for columns in (
        "payee",
        b"payee",
        [],
        ["payee", "payee"],
        ["amount_minor"],
        ["status"],
        [123],
    ):
        assert_invalid(
            search_payments("a", columns=columns, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_column",
        )

    for filters in (["status"], "status", 123):
        assert_invalid(
            search_payments("a", filters=filters, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_filter_value",
        )
    assert_invalid(
        search_payments("a", filters={"payee": "Alpha"}, db_path=tools_db),
        "invalid_filter_column",
    )
    for filters in (
        {"status": "PROCESSING"},
        {"status": "bogus"},
        {"status": None},
        {"currency": "inr"},
        {"currency": "CAD"},
        {"currency": 123},
        {"status": "pending", "extra": "x"},
    ):
        expected = (
            "invalid_filter_column" if "extra" in filters else "invalid_filter_value"
        )
        assert_invalid(search_payments("a", filters=filters, db_path=tools_db), expected)

    for limit in (0, -1, 101, 2.5, "2", True, False, None):
        assert_invalid(
            search_payments("a", limit=limit, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_limit",
        )
    for offset in (-1, 1_000_001, 10**12, 1.5, "0", True, False, None):
        assert_invalid(
            search_payments("a", offset=offset, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_offset",
        )
    assert_invalid(
        list_payments(filters={"currency": "CAD"}, db_path=tools_db),
        "invalid_filter_value",
    )
    assert_invalid(list_payments(offset=-1, db_path=tools_db), "invalid_offset")

    max_query = assert_success(search_payments("q" * 200, db_path=tools_db))
    assert max_query["count"] == 0
    max_bounds = assert_success(
        search_payments("a", limit=100, offset=1_000_000, db_path=tools_db)
    )
    assert max_bounds["records"] == []
    assert max_bounds["limit"] == 100
    assert max_bounds["offset"] == 1_000_000


def test_payment_database_failures_are_safe(tmp_path):
    corrupt = tmp_path / "corrupt_tools.db"
    corrupt.write_bytes(b"not a sqlite file at all")
    results = [
        create_payment("Payee", 1000, "INR", "REF-2026-001", db_path=corrupt),
        get_payment("PAY-000001", db_path=corrupt),
        search_payments("payee", db_path=corrupt),
        list_payments(db_path=corrupt),
        update_payment_status("PAY-000001", "processing", db_path=corrupt),
    ]
    for result in results:
        assert_database_error(result, "storage_error")
        assert str(corrupt) not in json.dumps(result)

    invalid_path = create_payment("Payee", 1000, "INR", "REF-2026-001", db_path="")
    assert_database_error(invalid_path, "invalid_store_path")

    directory = tmp_path / "db_is_a_directory"
    directory.mkdir()
    dir_error = list_payments(db_path=directory)
    assert_database_error(dir_error, "storage_error")
    assert str(directory) not in json.dumps(dir_error)

    fresh = tmp_path / "fresh" / "tools.db"
    assert_not_found(get_payment("PAY-999999", db_path=fresh), "payment_not_found")
    assert fresh.exists()


def test_payment_records_and_wrappers_exclude_credentials_or_card_fields(tools_db):
    created = assert_success(
        create_payment(
            "Acme Components (Fictional)",
            125000,
            "INR",
            "PO-2026-001",
            description="Advance",
            db_path=tools_db,
        )
    )
    payment = created["payment"]
    forbidden_name_fragments = (
        "card",
        "cvv",
        "cvc",
        "password",
        "secret",
        "bank",
        "account",
        "routing",
        "iban",
        "pin",
    )
    for key in payment:
        for fragment in forbidden_name_fragments:
            assert fragment not in key.lower()
    assert "card" not in json.dumps(created).lower()
    assert "cvv" not in json.dumps(created).lower()

    connection = sqlite3.connect(tools_db)
    try:
        columns = [
            row[1] for row in connection.execute("PRAGMA table_info(mock_payments)")
        ]
    finally:
        connection.close()
    for column in columns:
        for fragment in forbidden_name_fragments:
            assert fragment not in column.lower()

    credential_terms = forbidden_name_fragments + ("credentials",)
    create_args = set(create_simulated_payment.args)
    update_args = set(update_simulated_payment_status.args)
    for key in create_args | update_args:
        for fragment in credential_terms:
            assert fragment not in key.lower()
    assert create_args == {
        "payee",
        "amount_minor",
        "currency",
        "reference",
        "description",
    }
    assert update_args == {"payment_id", "new_status", "note"}


def test_payment_langchain_wrappers_use_env_store_and_return_json(tools_db, monkeypatch):
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))

    wrappers = (
        create_simulated_payment,
        get_simulated_payment,
        search_simulated_payments,
        list_simulated_payments,
        update_simulated_payment_status,
    )
    for wrapper in wrappers:
        assert "db_path" not in wrapper.args
        assert wrapper not in TOOLS
        assert wrapper.name not in {tool.name for tool in TOOLS}
    assert [tool.name for tool in TOOLS] == ["lookup_record", "send_message"]
    assert NEEDS_APPROVAL == {"send_message"}

    created_raw = create_simulated_payment.invoke(
        {
            "payee": "Acme Components (Fictional)",
            "amount_minor": 125000,
            "currency": "INR",
            "reference": "PO-2026-001",
            "description": "Advance",
        }
    )
    assert isinstance(created_raw, str)
    created = json.loads(created_raw)
    payment_id = assert_success(created)["payment"]["payment_id"]
    assert created["data"]["simulated"] is True
    assert created["data"]["gateway"] == "local_mock"

    fetched = json.loads(get_simulated_payment.invoke({"payment_id": payment_id}))
    assert fetched == get_payment(payment_id)
    assert fetched["data"]["payment"]["status"] == "pending"

    updated = json.loads(
        update_simulated_payment_status.invoke(
            {"payment_id": payment_id, "new_status": "processing", "note": "Mock batch"}
        )
    )
    assert updated["data"]["payment"]["status"] == "processing"
    assert updated["data"]["payment"]["status_note"] == "Mock batch"

    searched = json.loads(
        search_simulated_payments.invoke(
            {"query": "ACME", "filters": {"currency": "INR"}, "limit": 5}
        )
    )
    assert [row["payment_id"] for row in searched["data"]["records"]] == [payment_id]
    assert searched["data"]["simulated"] is True

    listed = json.loads(
        list_simulated_payments.invoke({"filters": {"status": "processing"}})
    )
    assert [row["payment_id"] for row in listed["data"]["records"]] == [payment_id]

    error_payloads = [
        json.loads(get_simulated_payment.invoke({"payment_id": "PAY-999999"})),
        json.loads(
            create_simulated_payment.invoke(
                {
                    "payee": "Acme",
                    "amount_minor": 0,
                    "currency": "INR",
                    "reference": "PO-2026-002",
                }
            )
        ),
        json.loads(
            create_simulated_payment.invoke(
                {
                    "payee": "Acme",
                    "amount_minor": 100,
                    "currency": "INR",
                    "reference": "PO-2026-001",
                }
            )
        ),
        json.loads(
            update_simulated_payment_status.invoke(
                {"payment_id": payment_id, "new_status": "pending"}
            )
        ),
        json.loads(
            search_simulated_payments.invoke({"query": "a", "limit": 0})
        ),
    ]
    assert_not_found(error_payloads[0], "payment_not_found")
    assert_invalid(error_payloads[1], "invalid_amount")
    assert_invalid(error_payloads[2], "duplicate_payment_reference")
    assert_invalid(error_payloads[3], "invalid_status_transition")
    assert_invalid(error_payloads[4], "invalid_limit")
