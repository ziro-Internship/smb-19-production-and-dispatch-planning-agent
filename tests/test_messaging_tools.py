"""Day 7 tests for the local simulated messaging tools."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.messaging_tools import (
    PUBLIC_COLUMNS,
    get_mock_message,
    get_message,
    list_messages,
    list_mock_messages,
    prepare_message,
    prepare_mock_message,
    search_messages,
    search_mock_messages,
    send_message,
    send_mock_message,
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


def test_prepare_message_validates_and_stores_pending_simulated_messages(tools_db):
    email = assert_success(
        prepare_message(
            "email",
            "  Planner@Example.COM  ",
            "  Dispatch plan ready  ",
            "  Hello team,\nPlease review the plan.\n",
            db_path=tools_db,
        )
    )
    message = email["message"]
    assert email["simulated"] is True
    assert email["delivery"] == "not_sent"
    assert message["message_id"] == "MSG-000001"
    assert message["channel"] == "email"
    assert message["recipient"] == "planner@example.com"
    assert message["subject"] == "Dispatch plan ready"
    assert message["body"] == "Hello team,\nPlease review the plan."
    assert message["status"] == "pending"
    assert message["simulated"] is True
    assert message["attempt_count"] == 0
    assert message["sent_at"] is None
    assert message["failure_reason"] is None
    assert TIMESTAMP_RE.fullmatch(message["created_at"])
    assert set(message) == set(PUBLIC_COLUMNS)

    sms = assert_success(
        prepare_message(
            "sms",
            "+91 98765-43210",
            "Dispatch update",
            "Truck leaves at 17:00.",
            db_path=tools_db,
        )
    )["message"]
    assert sms["message_id"] == "MSG-000002"
    assert sms["recipient"] == "+919876543210"
    assert sms["status"] == "pending"

    whatsapp = assert_success(
        prepare_message(
            "whatsapp",
            "+1 (415) 555-0123",
            "Delivery confirmation",
            "Please confirm receipt.",
            db_path=tools_db,
        )
    )["message"]
    assert whatsapp["message_id"] == "MSG-000003"
    assert whatsapp["recipient"] == "+14155550123"

    listed = assert_success(list_messages(db_path=tools_db))
    assert [row["message_id"] for row in listed["records"]] == [
        "MSG-000001",
        "MSG-000002",
        "MSG-000003",
    ]
    assert listed["count"] == 3
    assert listed["has_more"] is False
    assert listed["simulated"] is True


def test_duplicate_message_preparation_is_rejected(tools_db):
    assert_success(
        prepare_message(
            "email",
            "ops@example.example",
            "Plan ready",
            "Please review the dispatch plan.",
            db_path=tools_db,
        )
    )

    duplicate = prepare_message(
        "email",
        "  OPS@EXAMPLE.EXAMPLE ",
        "  Plan ready  ",
        "  Please review the dispatch plan.  ",
        db_path=tools_db,
    )
    assert_invalid(duplicate, "duplicate_message")

    different = assert_success(
        prepare_message(
            "email",
            "ops@example.example",
            "Plan updated",
            "Please review the dispatch plan.",
            db_path=tools_db,
        )
    )
    assert different["message"]["message_id"] == "MSG-000002"

    listed = assert_success(list_messages(db_path=tools_db))
    assert listed["count"] == 2


def test_send_message_simulates_success_and_failure(tools_db):
    success_id = assert_success(
        prepare_message(
            "email",
            "alpha@example.example",
            "Plan ready",
            "Please review.",
            db_path=tools_db,
        )
    )["message"]["message_id"]

    sent = assert_success(send_message(success_id, db_path=tools_db))
    assert sent["simulated"] is True
    assert sent["delivery"] == "simulated"
    assert sent["mock_backend"] == "local_sqlite"
    message = sent["message"]
    assert message["status"] == "sent"
    assert message["simulated"] is True
    assert message["attempt_count"] == 1
    assert TIMESTAMP_RE.fullmatch(message["sent_at"])
    assert message["failure_reason"] is None

    repeated = send_message(success_id, db_path=tools_db)
    assert_invalid(repeated, "message_already_sent")
    stored = assert_success(get_message(success_id, db_path=tools_db))["message"]
    assert stored["status"] == "sent"
    assert stored["attempt_count"] == 1

    failure_id = assert_success(
        prepare_message(
            "sms",
            "+919876543210",
            "Dispatch delay",
            "Line 2 is under maintenance.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    failed = assert_success(
        send_message(
            failure_id,
            simulate_failure=True,
            failure_reason="Simulated carrier timeout",
            db_path=tools_db,
        )
    )
    assert failed["simulated"] is True
    assert failed["delivery"] == "simulated"
    failed_message = failed["message"]
    assert failed_message["status"] == "failed"
    assert failed_message["attempt_count"] == 1
    assert failed_message["sent_at"] is None
    assert failed_message["failure_reason"] == "Simulated carrier timeout"

    assert_invalid(send_message(failure_id, db_path=tools_db), "message_already_failed")
    stored_failed = assert_success(
        get_message(failure_id, db_path=tools_db)
    )["message"]
    assert stored_failed["status"] == "failed"
    assert stored_failed["attempt_count"] == 1

    default_failure_id = assert_success(
        prepare_message(
            "whatsapp",
            "+14155550123",
            "Reminder",
            "Please check the dispatch board.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    default_failed = assert_success(
        send_message(default_failure_id, simulate_failure=True, db_path=tools_db)
    )["message"]
    assert default_failed["status"] == "failed"
    assert default_failed["failure_reason"] == "Simulated delivery failure."


def test_send_message_validates_failure_options_and_missing_records(tools_db):
    message_id = assert_success(
        prepare_message(
            "email",
            "alpha@example.example",
            "Plan ready",
            "Please review.",
            db_path=tools_db,
        )
    )["message"]["message_id"]

    for invalid_mode in ("yes", 1, 0, None, [], {}):
        assert_invalid(
            send_message(message_id, simulate_failure=invalid_mode, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_failure_mode",
        )

    assert_invalid(
        send_message(
            message_id, simulate_failure=False, failure_reason="not allowed", db_path=tools_db
        ),
        "invalid_failure_reason",
    )
    for bad_reason in ("", "   ", "x" * 301, 123, "bad\x00reason"):
        assert_invalid(
            send_message(
                message_id,
                simulate_failure=True,
                failure_reason=bad_reason,  # type: ignore[arg-type]
                db_path=tools_db,
            ),
            "invalid_failure_reason",
        )

    # None is a valid default reason, so the message is still pending.
    stored = assert_success(get_message(message_id, db_path=tools_db))["message"]
    assert stored["status"] == "pending"

    assert_not_found(
        send_message("MSG-999999", db_path=tools_db), "message_not_found"
    )
    for bad_id in (None, 123, "", "   ", "bad id!", "MSG-" + "1" * 62):
        assert_invalid(send_message(bad_id, db_path=tools_db), "invalid_message_id")  # type: ignore[arg-type]


def test_get_message_and_missing_records(tools_db):
    created = assert_success(
        prepare_message(
            "email",
            "beta@example.example",
            "Invoice query",
            "Please confirm the invoice quantity.",
            db_path=tools_db,
        )
    )["message"]

    fetched = assert_success(get_message(created["message_id"], db_path=tools_db))
    assert fetched["simulated"] is True
    assert fetched["mock_backend"] == "local_sqlite"
    assert fetched["message"] == created

    assert_not_found(get_message("MSG-999999", db_path=tools_db), "message_not_found")
    for bad_id in (None, 123, "", "bad id", "x" * 65):
        assert_invalid(get_message(bad_id, db_path=tools_db), "invalid_message_id")  # type: ignore[arg-type]


def test_prepare_message_input_validation(tools_db):
    for channel in ("push", "EMAIL", "", None, 123):
        assert_invalid(
            prepare_message(channel, "a@example.example", "Subject", "Body", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_channel",
        )

    invalid_recipients = [
        ("email", None),
        ("email", 123),
        ("email", ""),
        ("email", "   "),
        ("email", "not-an-email"),
        ("email", "a@@example.com"),
        ("email", "a..b@example.com"),
        ("email", ".a@example.com"),
        ("email", "a.@example.com"),
        ("email", "a@b"),
        ("email", "a@" + "b" * 64 + ".com"),
        ("email", "a b@example.com"),
        ("email", "a@example.com\x00"),
        ("sms", ""),
        ("sms", "12345"),
        ("sms", "abcdefghij"),
        ("sms", "+0123456789"),
        ("sms", "+91 1234567890123456"),
        ("whatsapp", "phone-number"),
        ("whatsapp", None),
    ]
    for channel, recipient in invalid_recipients:
        assert_invalid(
            prepare_message(channel, recipient, "Subject", "Body", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_recipient",
        )

    for subject in (None, 123, "", "   ", "x" * 201, "line1\nline2", "bad\x00subject", "bad\x07"):
        assert_invalid(
            prepare_message(
                "email", "a@example.example", subject, "Body", db_path=tools_db  # type: ignore[arg-type]
            ),
            "invalid_subject",
        )

    for body in (None, 123, "", "   ", "x" * 5001, "bad\x00body", "bad\x07body"):
        assert_invalid(
            prepare_message(
                "email", "a@example.example", "Subject", body, db_path=tools_db  # type: ignore[arg-type]
            ),
            "invalid_body",
        )

    # Boundary lengths and newlines/tabs in bodies are accepted.
    max_subject = assert_success(
        prepare_message(
            "email",
            "a@example.example",
            "s" * 200,
            "b" * 5000,
            db_path=tools_db,
        )
    )
    assert len(max_subject["message"]["subject"]) == 200
    assert len(max_subject["message"]["body"]) == 5000
    multiline = assert_success(
        prepare_message(
            "email",
            "b@example.example",
            "Line one",
            "Line one\nLine two\tTabbed",
            db_path=tools_db,
        )
    )
    assert "\n" in multiline["message"]["body"]

    assert assert_success(list_messages(db_path=tools_db))["count"] == 2


def test_search_messages_columns_filters_wildcards_and_empty_query(tools_db):
    a = assert_success(
        prepare_message(
            "email",
            "alpha@example.example",
            "Dispatch plan ready",
            "Truck leaves at 5 PM.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    b = assert_success(
        prepare_message(
            "email",
            "beta@example.example",
            "Invoice query",
            "Please confirm the quantity.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    c = assert_success(
        prepare_message(
            "sms",
            "+919876543210",
            "Dispatch delay",
            "Line 2 maintenance update.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    d = assert_success(
        prepare_message(
            "whatsapp",
            "+14155550123",
            "Payment reminder",
            "Invoice INV-001 is due.",
            db_path=tools_db,
        )
    )["message"]["message_id"]
    e = assert_success(
        prepare_message(
            "email",
            "gamma@example.example",
            "Quality notice",
            "100% inspection on the next batch.",
            db_path=tools_db,
        )
    )["message"]["message_id"]

    assert_success(send_message(a, db_path=tools_db))
    assert_success(send_message(b, simulate_failure=True, db_path=tools_db))
    assert_success(send_message(c, db_path=tools_db))

    dispatch = assert_success(search_messages("DISPATCH", db_path=tools_db))
    assert [row["message_id"] for row in dispatch["records"]] == [a, c]
    assert dispatch["query"] == "DISPATCH"
    assert dispatch["search_columns"] == ["recipient", "subject", "body"]
    assert dispatch["simulated"] is True

    by_recipient = assert_success(
        search_messages("beta", columns=["recipient"], db_path=tools_db)
    )
    assert [row["message_id"] for row in by_recipient["records"]] == [b]
    assert by_recipient["search_columns"] == ["recipient"]

    assert (
        assert_success(
            search_messages("dispatch", columns=["body"], db_path=tools_db)
        )["records"]
        == []
    )

    filter_only = assert_success(
        search_messages(filters={"status": "pending"}, db_path=tools_db)
    )
    assert [row["message_id"] for row in filter_only["records"]] == [d, e]
    assert filter_only["query"] == ""
    assert filter_only["filters"] == {"status": "pending"}

    combined = assert_success(
        search_messages(
            "dispatch",
            filters={"status": "sent", "channel": "sms"},
            db_path=tools_db,
        )
    )
    assert [row["message_id"] for row in combined["records"]] == [c]

    email_sent = assert_success(
        search_messages(
            filters={"channel": "email", "status": "sent"}, db_path=tools_db
        )
    )
    assert [row["message_id"] for row in email_sent["records"]] == [a]
    assert email_sent["filters"] == {"status": "sent", "channel": "email"}

    # Wildcards are literal characters, not SQL LIKE patterns.
    percent = assert_success(search_messages("%", db_path=tools_db))
    assert [row["message_id"] for row in percent["records"]] == [e]
    underscore = assert_success(search_messages("_", db_path=tools_db))
    assert underscore["records"] == []

    empty = assert_success(search_messages("", db_path=tools_db))
    assert empty["records"] == []
    assert empty["count"] == 0
    assert empty["has_more"] is False
    whitespace = assert_success(search_messages("   ", db_path=tools_db))
    assert whitespace["records"] == []

    all_messages = assert_success(search_messages("a", db_path=tools_db))
    assert [row["message_id"] for row in all_messages["records"]] == [a, b, c, d, e]

    page = assert_success(
        search_messages("a", limit=2, offset=0, db_path=tools_db)
    )
    assert [row["message_id"] for row in page["records"]] == [a, b]
    assert page["count"] == 2
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert page["has_more"] is True

    second = assert_success(
        search_messages("a", limit=2, offset=2, db_path=tools_db)
    )
    assert [row["message_id"] for row in second["records"]] == [c, d]
    assert second["has_more"] is True

    last = assert_success(
        search_messages("a", limit=2, offset=4, db_path=tools_db)
    )
    assert [row["message_id"] for row in last["records"]] == [e]
    assert last["has_more"] is False

    past_end = assert_success(
        search_messages("a", limit=2, offset=5, db_path=tools_db)
    )
    assert past_end["records"] == []
    assert past_end["has_more"] is False


def test_search_and_list_messages_validation_and_boundaries(tools_db):
    for query in (None, 123, 1.5, ["dispatch"], {"q": "dispatch"}):
        assert_invalid(search_messages(query, db_path=tools_db), "invalid_query")  # type: ignore[arg-type]
    assert_invalid(search_messages("x" * 201, db_path=tools_db), "invalid_query")
    assert_invalid(search_messages("x\x00y", db_path=tools_db), "invalid_query")

    for columns in ("recipient", b"subject", [], ["subject", "subject"], ["body", "dedupe_key"], [123]):
        assert_invalid(
            search_messages("a", columns=columns, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_column",
        )

    for filters in (["status"], "status", 123):
        assert_invalid(
            search_messages("a", filters=filters, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_filter_value",
        )
    assert_invalid(
        search_messages("a", filters={"recipient": "a@example.example"}, db_path=tools_db),
        "invalid_filter_column",
    )
    for filters in (
        {"status": "SENT"},
        {"status": "bogus"},
        {"status": None},
        {"channel": "push"},
        {"channel": "EMAIL"},
        {"status": "sent", "extra": "x"},
    ):
        expected = (
            "invalid_filter_column"
            if "extra" in filters
            else "invalid_filter_value"
        )
        assert_invalid(search_messages("a", filters=filters, db_path=tools_db), expected)

    for limit in (0, -1, 101, 2.5, "2", True, False, None):
        assert_invalid(
            search_messages("a", limit=limit, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_limit",
        )
    for offset in (-1, 1_000_001, 10**12, 1.5, "0", True, False, None):
        assert_invalid(
            search_messages("a", offset=offset, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_offset",
        )
    assert_invalid(
        list_messages(filters={"status": "bad"}, db_path=tools_db),
        "invalid_filter_value",
    )
    assert_invalid(
        list_messages(limit=0, db_path=tools_db), "invalid_limit"
    )

    max_query = assert_success(search_messages("q" * 200, db_path=tools_db))
    assert max_query["count"] == 0
    max_limit = assert_success(
        search_messages("a", limit=100, offset=1_000_000, db_path=tools_db)
    )
    assert max_limit["records"] == []
    assert max_limit["limit"] == 100
    assert max_limit["offset"] == 1_000_000


def test_messaging_database_failures_are_safe(tmp_path):
    corrupt = tmp_path / "corrupt_tools.db"
    corrupt.write_bytes(b"this is not a SQLite database")
    message = prepare_message(
        "email", "a@example.example", "Subject", "Body", db_path=corrupt
    )
    assert_database_error(message, "storage_error")
    assert str(corrupt) not in json.dumps(message)
    assert_database_error(list_messages(db_path=corrupt), "storage_error")
    assert_database_error(get_message("MSG-000001", db_path=corrupt), "storage_error")
    assert_database_error(search_messages("a", db_path=corrupt), "storage_error")

    invalid_path = prepare_message(
        "email", "a@example.example", "Subject", "Body", db_path=""
    )
    assert_database_error(invalid_path, "invalid_store_path")

    directory = tmp_path / "db_is_a_directory"
    directory.mkdir()
    dir_error = list_messages(db_path=directory)
    assert_database_error(dir_error, "storage_error")
    assert str(directory) not in json.dumps(dir_error)

    missing = tmp_path / "fresh" / "tools.db"
    result = get_message("MSG-999999", db_path=missing)
    assert_not_found(result, "message_not_found")
    assert missing.exists()


def test_messaging_langchain_wrappers_use_env_store_and_return_json(tools_db, monkeypatch):
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))

    wrappers = (
        prepare_mock_message,
        send_mock_message,
        get_mock_message,
        search_mock_messages,
        list_mock_messages,
    )
    for wrapper in wrappers:
        assert "db_path" not in wrapper.args
        assert wrapper not in TOOLS
        assert wrapper.name not in {tool.name for tool in TOOLS}
    assert [tool.name for tool in TOOLS] == ["lookup_record", "send_message"]
    assert NEEDS_APPROVAL == {"send_message"}

    prepared_raw = prepare_mock_message.invoke(
        {
            "channel": "email",
            "recipient": "ops@example.example",
            "subject": "Plan ready",
            "body": "Please review.",
        }
    )
    assert isinstance(prepared_raw, str)
    prepared = json.loads(prepared_raw)
    message_id = assert_success(prepared)["message"]["message_id"]
    assert prepared["data"]["simulated"] is True

    duplicate = json.loads(
        prepare_mock_message.invoke(
            {
                "channel": "email",
                "recipient": "ops@example.example",
                "subject": "Plan ready",
                "body": "Please review.",
            }
        )
    )
    assert_invalid(duplicate, "duplicate_message")

    fetched = json.loads(get_mock_message.invoke({"message_id": message_id}))
    assert fetched == get_message(message_id)
    assert fetched["data"]["message"]["status"] == "pending"

    sent = json.loads(send_mock_message.invoke({"message_id": message_id}))
    assert sent["data"]["message"]["status"] == "sent"
    assert sent["data"]["delivery"] == "simulated"

    failure_id = json.loads(
        prepare_mock_message.invoke(
            {
                "channel": "sms",
                "recipient": "+919876543210",
                "subject": "Plan ready",
                "body": "Please review.",
            }
        )
    )["data"]["message"]["message_id"]
    failed = json.loads(
        send_mock_message.invoke(
            {
                "message_id": failure_id,
                "simulate_failure": True,
                "failure_reason": "Simulated timeout",
            }
        )
    )
    assert failed["data"]["message"]["status"] == "failed"

    searched = json.loads(
        search_mock_messages.invoke(
            {"query": "PLAN", "filters": {"status": "sent"}, "limit": 5}
        )
    )
    assert [row["message_id"] for row in searched["data"]["records"]] == [message_id]
    assert searched["data"]["simulated"] is True

    listed = json.loads(list_mock_messages.invoke({"filters": {"channel": "sms"}}))
    assert [row["message_id"] for row in listed["data"]["records"]] == [failure_id]

    error_payloads = [
        json.loads(get_mock_message.invoke({"message_id": "MSG-999999"})),
        json.loads(
            prepare_mock_message.invoke(
                {
                    "channel": "email",
                    "recipient": "not-an-email",
                    "subject": "S",
                    "body": "B",
                }
            )
        ),
        json.loads(search_mock_messages.invoke({"query": "x", "limit": 0})),
        json.loads(send_mock_message.invoke({"message_id": message_id})),
    ]
    assert_not_found(error_payloads[0], "message_not_found")
    assert_invalid(error_payloads[1], "invalid_recipient")
    assert_invalid(error_payloads[2], "invalid_limit")
    assert_invalid(error_payloads[3], "message_already_sent")
