"""Day 7 tests for the local planning calendar tools."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.calendar_tools import (
    PUBLIC_COLUMNS,
    cancel_calendar_event,
    cancel_event,
    create_event,
    create_planning_event,
    get_calendar_event,
    get_event,
    list_calendar_events,
    list_events,
    search_calendar_events,
    search_events,
    update_calendar_event,
    update_event,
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


def test_create_and_get_planning_event(tools_db):
    created = assert_success(
        create_event(
            "Line A production run",
            "production",
            "2027-01-10T08:00:00",
            "2027-01-10T10:30:00",
            location="Bay 1",
            notes="Run 200 mounting brackets.\nCheck fixture first.",
            db_path=tools_db,
        )
    )
    assert created["mock_backend"] == "local_sqlite"
    assert created["external_sync"] is False
    event = created["event"]
    assert event["event_id"] == "EVT-000001"
    assert event["title"] == "Line A production run"
    assert event["event_type"] == "production"
    assert event["start_at"] == "2027-01-10T08:00:00"
    assert event["end_at"] == "2027-01-10T10:30:00"
    assert event["location"] == "Bay 1"
    assert event["notes"] == "Run 200 mounting brackets.\nCheck fixture first."
    assert event["status"] == "scheduled"
    assert event["cancelled_at"] is None
    assert event["cancellation_reason"] is None
    assert TIMESTAMP_RE.fullmatch(event["created_at"])
    assert TIMESTAMP_RE.fullmatch(event["updated_at"])
    assert set(event) == set(PUBLIC_COLUMNS)

    fetched = assert_success(get_event(event["event_id"], db_path=tools_db))
    assert fetched["event"] == event
    assert fetched["external_sync"] is False

    assert_not_found(get_event("EVT-999999", db_path=tools_db), "event_not_found")
    for bad_id in (None, 123, "", "   ", "bad id!", "E" * 65):
        assert_invalid(get_event(bad_id, db_path=tools_db), "invalid_event_id")  # type: ignore[arg-type]


def test_create_event_input_validation(tools_db):
    for title in ("", "   ", None, 123, "x" * 201, "line1\nline2", "bad\x00title", "bad\x07"):
        assert_invalid(
            create_event(
                title,  # type: ignore[arg-type]
                "production",
                "2027-01-10T08:00:00",
                "2027-01-10T09:00:00",
                db_path=tools_db,
            ),
            "invalid_title",
        )

    for event_type in ("", "PRODUCTION", "holiday", None, 123):
        assert_invalid(
            create_event(
                "Plan",
                event_type,  # type: ignore[arg-type]
                "2027-01-10T08:00:00",
                "2027-01-10T09:00:00",
                db_path=tools_db,
            ),
            "invalid_event_type",
        )

    invalid_starts = (
        "2027-01-10 08:00:00",
        "2027-01-10T8:00:00",
        "2027-01-10T08:00",
        "2027-02-30T08:00:00",
        "2027-13-01T08:00:00",
        "2027-01-10T25:00:00",
        "2027-01-10T08:60:00",
        "",
        None,
        123,
    )
    for bad_start in invalid_starts:
        assert_invalid(
            create_event(
                "Plan",
                "production",
                bad_start,  # type: ignore[arg-type]
                "2027-01-10T09:00:00",
                db_path=tools_db,
            ),
            "invalid_start_at",
        )

    invalid_ends = (
        "2027-01-10 09:00:00",
        "2027-01-10T9:00:00",
        "2027-02-30T09:00:00",
        "2027-01-10T24:00:00",
        "",
        None,
        123,
    )
    for bad_end in invalid_ends:
        assert_invalid(
            create_event(
                "Plan",
                "production",
                "2027-01-10T08:00:00",
                bad_end,  # type: ignore[arg-type]
                db_path=tools_db,
            ),
            "invalid_end_at",
        )

    for end_at in ("2027-01-10T08:00:00", "2027-01-10T07:59:59"):
        assert_invalid(
            create_event(
                "Plan",
                "production",
                "2027-01-10T08:00:00",
                end_at,
                db_path=tools_db,
            ),
            "invalid_time_range",
        )

    for location in (123, "", "   ", "x" * 201, "dock\nline", "dock\x00"):
        assert_invalid(
            create_event(
                "Plan",
                "production",
                "2027-01-10T08:00:00",
                "2027-01-10T09:00:00",
                location=location,  # type: ignore[arg-type]
                db_path=tools_db,
            ),
            "invalid_location",
        )
    for notes in (123, "", "   ", "x" * 1001, "bad\x00notes", "bad\x07"):
        assert_invalid(
            create_event(
                "Plan",
                "production",
                "2027-01-10T08:00:00",
                "2027-01-10T09:00:00",
                notes=notes,  # type: ignore[arg-type]
                db_path=tools_db,
            ),
            "invalid_notes",
        )

    assert assert_success(list_events(db_path=tools_db))["count"] == 0

    # Leap day and boundary lengths are valid.
    leap = assert_success(
        create_event(
            "Leap day planning",
            "other",
            "2028-02-29T08:00:00",
            "2028-02-29T09:00:00",
            location="L" * 200,
            notes="N" * 1000,
            db_path=tools_db,
        )
    )["event"]
    assert leap["start_at"] == "2028-02-29T08:00:00"
    assert len(leap["location"]) == 200
    assert len(leap["notes"]) == 1000


def test_scheduling_conflicts_adjacent_events_and_rescheduling(tools_db):
    first = assert_success(
        create_event(
            "Line A run",
            "production",
            "2027-01-10T08:00:00",
            "2027-01-10T10:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]

    for start, end in (
        ("2027-01-10T09:00:00", "2027-01-10T11:00:00"),
        ("2027-01-10T08:30:00", "2027-01-10T09:30:00"),
        ("2027-01-10T07:00:00", "2027-01-10T12:00:00"),
        ("2027-01-10T09:59:59", "2027-01-10T10:00:01"),
    ):
        assert_invalid(
            create_event("Overlap", "meeting", start, end, db_path=tools_db),
            "scheduling_conflict",
        )

    before = assert_success(
        create_event(
            "Before",
            "meeting",
            "2027-01-10T07:00:00",
            "2027-01-10T08:00:00",
            db_path=tools_db,
        )
    )["event"]
    after = assert_success(
        create_event(
            "After",
            "meeting",
            "2027-01-10T10:00:00",
            "2027-01-10T12:00:00",
            db_path=tools_db,
        )
    )["event"]
    assert before["event_id"] == "EVT-000002"
    assert after["event_id"] == "EVT-000003"

    # Cancelling frees the slot for a new event.
    slot = assert_success(
        create_event(
            "Temporary maintenance",
            "maintenance",
            "2027-01-10T15:00:00",
            "2027-01-10T17:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    assert_success(cancel_event(slot, db_path=tools_db))
    replacement = assert_success(
        create_event(
            "Replacement maintenance",
            "maintenance",
            "2027-01-10T15:00:00",
            "2027-01-10T17:00:00",
            db_path=tools_db,
        )
    )["event"]
    assert replacement["status"] == "scheduled"

    # Updates ignore the event itself but detect conflicts with others.
    event_e = assert_success(
        create_event(
            "Event E",
            "meeting",
            "2027-01-10T18:00:00",
            "2027-01-10T20:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    assert_success(
        create_event(
            "Event F",
            "meeting",
            "2027-01-10T21:00:00",
            "2027-01-10T23:00:00",
            db_path=tools_db,
        )
    )

    adjacent_update = assert_success(
        update_event(
            event_e,
            start_at="2027-01-10T20:00:00",
            end_at="2027-01-10T21:00:00",
            db_path=tools_db,
        )
    )["event"]
    assert adjacent_update["start_at"] == "2027-01-10T20:00:00"
    assert adjacent_update["end_at"] == "2027-01-10T21:00:00"

    before_conflict = assert_success(get_event(event_e, db_path=tools_db))["event"]
    for start, end in (
        ("2027-01-10T22:00:00", "2027-01-10T22:30:00"),
        ("2027-01-10T21:30:00", "2027-01-10T22:30:00"),
        ("2027-01-10T20:30:00", "2027-01-10T21:30:00"),
    ):
        assert_invalid(
            update_event(event_e, start_at=start, end_at=end, db_path=tools_db),
            "scheduling_conflict",
        )
    assert assert_success(get_event(event_e, db_path=tools_db))["event"] == before_conflict

    # A title-only update is not blocked by existing time slots.
    assert assert_success(
        update_event(event_e, title="Event E renamed", db_path=tools_db)
    )["event"]["title"] == "Event E renamed"

    # Touching the next event at its boundary is allowed.
    boundary = assert_success(
        update_event(
            event_e,
            start_at="2027-01-10T19:00:00",
            end_at="2027-01-10T21:00:00",
            db_path=tools_db,
        )
    )["event"]
    assert boundary["end_at"] == "2027-01-10T21:00:00"

    # First event still occupies 08:00-10:00, so moving E into it conflicts.
    assert_invalid(
        update_event(
            event_e,
            start_at="2027-01-10T09:00:00",
            end_at="2027-01-10T11:00:00",
            db_path=tools_db,
        ),
        "scheduling_conflict",
    )
    assert first == "EVT-000001"


def test_event_update_details_and_invalid_updates(tools_db):
    event_id = assert_success(
        create_event(
            "Original title",
            "production",
            "2027-02-01T08:00:00",
            "2027-02-01T09:00:00",
            location="Bay 1",
            notes="Original notes",
            db_path=tools_db,
        )
    )["event"]["event_id"]

    renamed = assert_success(
        update_event(event_id, title="Updated title", db_path=tools_db)
    )["event"]
    assert renamed["title"] == "Updated title"
    assert renamed["event_type"] == "production"
    assert renamed["location"] == "Bay 1"
    assert renamed["notes"] == "Original notes"
    assert renamed["start_at"] == "2027-02-01T08:00:00"

    updated = assert_success(
        update_event(
            event_id,
            event_type="quality_check",
            start_at="2027-02-01T10:00:00",
            end_at="2027-02-01T11:30:00",
            location="QC Lab",
            notes="Updated notes",
            db_path=tools_db,
        )
    )["event"]
    assert updated["event_type"] == "quality_check"
    assert updated["start_at"] == "2027-02-01T10:00:00"
    assert updated["end_at"] == "2027-02-01T11:30:00"
    assert updated["location"] == "QC Lab"
    assert updated["notes"] == "Updated notes"

    # Core API can clear optional fields by explicitly passing None.
    cleared = assert_success(
        update_event(event_id, location=None, notes=None, db_path=tools_db)
    )["event"]
    assert cleared["location"] is None
    assert cleared["notes"] is None

    assert_invalid(update_event(event_id, db_path=tools_db), "invalid_update")
    invalid_updates = [
        ({"title": ""}, "invalid_title"),
        ({"title": "x" * 201}, "invalid_title"),
        ({"event_type": "holiday"}, "invalid_event_type"),
        ({"start_at": "2027-02-30T10:00:00"}, "invalid_start_at"),
        ({"end_at": "2027-02-01T10:00:00"}, "invalid_time_range"),
        (
            {"start_at": "2027-02-01T12:00:00", "end_at": "2027-02-01T13:00:00"},
            None,
        ),
        ({"location": 123}, "invalid_location"),
        ({"notes": "x" * 1001}, "invalid_notes"),
    ]
    for kwargs, expected_code in invalid_updates:
        if expected_code is None:
            # A reversed explicit range is rejected as an invalid range.
            assert_invalid(
                update_event(
                    event_id,
                    start_at="2027-02-01T13:00:00",
                    end_at="2027-02-01T12:00:00",
                    db_path=tools_db,
                ),
                "invalid_time_range",
            )
        else:
            assert_invalid(
                update_event(event_id, **kwargs, db_path=tools_db), expected_code
            )

    unchanged = assert_success(get_event(event_id, db_path=tools_db))["event"]
    assert unchanged["event_type"] == "quality_check"
    assert unchanged["start_at"] == "2027-02-01T10:00:00"
    assert unchanged["title"] == "Updated title"

    assert_not_found(
        update_event("EVT-999999", title="Nope", db_path=tools_db), "event_not_found"
    )
    for bad_id in (None, 123, "", "bad id!"):
        assert_invalid(
            update_event(bad_id, title="Nope", db_path=tools_db),  # type: ignore[arg-type]
            "invalid_event_id",
        )

    assert_success(cancel_event(event_id, db_path=tools_db))
    assert_invalid(
        update_event(event_id, title="Cannot edit", db_path=tools_db),
        "invalid_event_state",
    )


def test_cancel_event_is_safe_and_idempotent(tools_db):
    event_id = assert_success(
        create_event(
            "Cancel me",
            "meeting",
            "2027-03-01T08:00:00",
            "2027-03-01T09:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]

    cancelled = assert_success(
        cancel_event(event_id, reason="Planner rescheduled", db_path=tools_db)
    )
    assert cancelled["external_sync"] is False
    event = cancelled["event"]
    assert event["status"] == "cancelled"
    assert TIMESTAMP_RE.fullmatch(event["cancelled_at"])
    assert event["cancellation_reason"] == "Planner rescheduled"
    assert event["created_at"] != ""
    assert assert_success(get_event(event_id, db_path=tools_db))["event"] == event

    assert_invalid(cancel_event(event_id, db_path=tools_db), "event_already_cancelled")

    second_id = assert_success(
        create_event(
            "Cancel without reason",
            "dispatch",
            "2027-03-01T10:00:00",
            "2027-03-01T11:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    second = assert_success(cancel_event(second_id, db_path=tools_db))["event"]
    assert second["status"] == "cancelled"
    assert second["cancellation_reason"] is None

    assert_not_found(cancel_event("EVT-999999", db_path=tools_db), "event_not_found")
    for bad_id in (None, 123, "", "bad id!"):
        assert_invalid(
            cancel_event(bad_id, db_path=tools_db), "invalid_event_id"  # type: ignore[arg-type]
        )
    for bad_reason in (123, "", "   ", "x" * 501, "bad\x00reason"):
        assert_invalid(
            cancel_event(second_id, reason=bad_reason, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_reason",
        )

    # Simulate an event already marked completed directly in the temp database.
    completed_id = assert_success(
        create_event(
            "Completed event",
            "meeting",
            "2027-03-02T08:00:00",
            "2027-03-02T09:00:00",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    connection = sqlite3.connect(tools_db)
    try:
        connection.execute(
            "UPDATE mock_calendar_events SET status = 'completed' WHERE event_id = ?",
            (completed_id,),
        )
        connection.commit()
    finally:
        connection.close()
    assert_invalid(cancel_event(completed_id, db_path=tools_db), "event_completed")
    assert_invalid(
        update_event(completed_id, title="Nope", db_path=tools_db),
        "invalid_event_state",
    )


def test_event_search_list_filters_and_pagination(tools_db):
    production = assert_success(
        create_event(
            "Line A production run",
            "production",
            "2027-01-10T08:00:00",
            "2027-01-10T10:00:00",
            location="Bay 1",
            notes="Mounting brackets",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    inspection = assert_success(
        create_event(
            "Incoming quality inspection",
            "quality_check",
            "2027-01-10T12:00:00",
            "2027-01-10T14:00:00",
            location="QC Lab",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    handover = assert_success(
        create_event(
            "Night shift handover",
            "meeting",
            "2027-01-10T23:00:00",
            "2027-01-11T01:00:00",
            location="Meeting room",
            notes="Crosses midnight",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    dispatch = assert_success(
        create_event(
            "Order dispatch",
            "dispatch",
            "2027-01-11T09:00:00",
            "2027-01-11T11:00:00",
            location="Loading dock",
            notes="Truck at 9",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    maintenance = assert_success(
        create_event(
            "CNC maintenance",
            "maintenance",
            "2027-01-12T09:00:00",
            "2027-01-12T10:00:00",
            location="CNC cell",
            db_path=tools_db,
        )
    )["event"]["event_id"]
    assert_success(cancel_event(maintenance, reason="Rescheduled", db_path=tools_db))

    by_text = assert_success(search_events("MAINTENANCE", db_path=tools_db))
    assert [row["event_id"] for row in by_text["records"]] == [maintenance]
    assert by_text["query"] == "MAINTENANCE"
    assert by_text["search_columns"] == ["title", "location", "notes", "event_type"]
    assert by_text["external_sync"] is False

    dispatch_search = assert_success(search_events("DISPATCH", db_path=tools_db))
    assert [row["event_id"] for row in dispatch_search["records"]] == [dispatch]

    by_type_text = assert_success(search_events("production", db_path=tools_db))
    assert [row["event_id"] for row in by_type_text["records"]] == [production]

    by_location = assert_success(
        search_events("dock", columns=["location"], db_path=tools_db)
    )
    assert [row["event_id"] for row in by_location["records"]] == [dispatch]
    assert by_location["search_columns"] == ["location"]
    assert (
        assert_success(
            search_events("dock", columns=["title"], db_path=tools_db)
        )["records"]
        == []
    )

    mid_day = assert_success(
        search_events(filters={"date": "2027-01-11"}, db_path=tools_db)
    )
    assert [row["event_id"] for row in mid_day["records"]] == [handover, dispatch]
    assert mid_day["filters"] == {"date": "2027-01-11"}
    assert mid_day["query"] == ""

    first_day = assert_success(
        search_events(filters={"date": "2027-01-10"}, db_path=tools_db)
    )
    assert [row["event_id"] for row in first_day["records"]] == [
        production,
        inspection,
        handover,
    ]

    by_event_type = assert_success(
        search_events(filters={"event_type": "production"}, db_path=tools_db)
    )
    assert [row["event_id"] for row in by_event_type["records"]] == [production]

    cancelled_only = assert_success(
        search_events(filters={"status": "cancelled"}, db_path=tools_db)
    )
    assert [row["event_id"] for row in cancelled_only["records"]] == [maintenance]

    combined = assert_success(
        search_events(
            filters={"event_type": "meeting", "status": "scheduled", "date": "2027-01-11"},
            db_path=tools_db,
        )
    )
    assert [row["event_id"] for row in combined["records"]] == [handover]
    assert combined["filters"] == {
        "event_type": "meeting",
        "status": "scheduled",
        "date": "2027-01-11",
    }

    date_range = assert_success(
        search_events(
            filters={"from_date": "2027-01-11", "to_date": "2027-01-12"},
            db_path=tools_db,
        )
    )
    assert [row["event_id"] for row in date_range["records"]] == [
        dispatch,
        maintenance,
    ]

    single_day_range = assert_success(
        list_events(
            filters={"from_date": "2027-01-10", "to_date": "2027-01-10"},
            db_path=tools_db,
        )
    )
    assert [row["event_id"] for row in single_day_range["records"]] == [
        production,
        inspection,
        handover,
    ]

    empty = assert_success(search_events("", db_path=tools_db))
    assert empty["records"] == []
    assert empty["count"] == 0
    assert empty["has_more"] is False
    assert assert_success(search_events("   ", db_path=tools_db))["records"] == []

    listed = assert_success(list_events(db_path=tools_db))
    assert [row["event_id"] for row in listed["records"]] == [
        production,
        inspection,
        handover,
        dispatch,
        maintenance,
    ]
    assert listed["count"] == 5

    page = assert_success(list_events(limit=2, offset=0, db_path=tools_db))
    assert [row["event_id"] for row in page["records"]] == [production, inspection]
    assert page["count"] == 2
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert page["has_more"] is True

    second = assert_success(list_events(limit=2, offset=2, db_path=tools_db))
    assert [row["event_id"] for row in second["records"]] == [handover, dispatch]
    assert second["has_more"] is True

    third = assert_success(list_events(limit=2, offset=4, db_path=tools_db))
    assert [row["event_id"] for row in third["records"]] == [maintenance]
    assert third["has_more"] is False

    past_end = assert_success(list_events(limit=2, offset=5, db_path=tools_db))
    assert past_end["records"] == []
    assert past_end["count"] == 0
    assert past_end["has_more"] is False


def test_calendar_search_and_list_validation_and_boundaries(tools_db):
    for query in (None, 123, 1.5, ["meeting"], {"q": "meeting"}):
        assert_invalid(search_events(query, db_path=tools_db), "invalid_query")  # type: ignore[arg-type]
    assert_invalid(search_events("x" * 201, db_path=tools_db), "invalid_query")
    assert_invalid(search_events("x\x00y", db_path=tools_db), "invalid_query")

    for columns in (
        "title",
        b"title",
        [],
        ["title", "title"],
        ["status"],
        ["start_at"],
        [123],
    ):
        assert_invalid(
            search_events("a", columns=columns, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_column",
        )

    for filters in (["status"], "status", 123):
        assert_invalid(
            search_events("a", filters=filters, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_filter_value",
        )
    assert_invalid(
        search_events("a", filters={"location": "Bay 1"}, db_path=tools_db),
        "invalid_filter_column",
    )
    invalid_filter_cases = [
        {"event_type": "PRODUCTION"},
        {"event_type": "holiday"},
        {"event_type": None},
        {"status": "SCHEDULED"},
        {"status": "bogus"},
        {"date": "2027-02-30"},
        {"date": "2027-1-1"},
        {"date": None},
        {"from_date": "2027-13-01"},
        {"to_date": 20270101},
        {"from_date": "2027-01-12", "to_date": "2027-01-10"},
        {"status": "scheduled", "extra": "x"},
    ]
    for filters in invalid_filter_cases:
        expected = (
            "invalid_filter_column" if "extra" in filters else "invalid_filter_value"
        )
        assert_invalid(search_events("a", filters=filters, db_path=tools_db), expected)

    for limit in (0, -1, 101, 2.5, "2", True, False, None):
        assert_invalid(
            search_events("a", limit=limit, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_limit",
        )
    for offset in (-1, 1_000_001, 10**12, 1.5, "0", True, False, None):
        assert_invalid(
            search_events("a", offset=offset, db_path=tools_db),  # type: ignore[arg-type]
            "invalid_offset",
        )
    assert_invalid(
        list_events(filters={"date": "not-a-date"}, db_path=tools_db),
        "invalid_filter_value",
    )
    assert_invalid(list_events(limit=101, db_path=tools_db), "invalid_limit")

    max_query = assert_success(search_events("q" * 200, db_path=tools_db))
    assert max_query["count"] == 0
    max_bounds = assert_success(
        search_events("a", limit=100, offset=1_000_000, db_path=tools_db)
    )
    assert max_bounds["records"] == []
    assert max_bounds["limit"] == 100
    assert max_bounds["offset"] == 1_000_000


def test_calendar_database_failures_are_safe(tmp_path):
    corrupt = tmp_path / "corrupt_tools.db"
    corrupt.write_bytes(b"definitely not a sqlite database")
    results = [
        create_event(
            "Plan",
            "production",
            "2027-01-10T08:00:00",
            "2027-01-10T09:00:00",
            db_path=corrupt,
        ),
        get_event("EVT-000001", db_path=corrupt),
        search_events("plan", db_path=corrupt),
        list_events(db_path=corrupt),
        update_event("EVT-000001", title="New", db_path=corrupt),
        cancel_event("EVT-000001", db_path=corrupt),
    ]
    for result in results:
        assert_database_error(result, "storage_error")
        assert str(corrupt) not in json.dumps(result)

    invalid_path = create_event(
        "Plan",
        "production",
        "2027-01-10T08:00:00",
        "2027-01-10T09:00:00",
        db_path="",
    )
    assert_database_error(invalid_path, "invalid_store_path")

    directory = tmp_path / "db_is_a_directory"
    directory.mkdir()
    dir_error = list_events(db_path=directory)
    assert_database_error(dir_error, "storage_error")
    assert str(directory) not in json.dumps(dir_error)

    fresh = tmp_path / "fresh" / "tools.db"
    assert_not_found(get_event("EVT-999999", db_path=fresh), "event_not_found")
    assert fresh.exists()


def test_calendar_langchain_wrappers_use_env_store_and_return_json(tools_db, monkeypatch):
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))

    wrappers = (
        create_planning_event,
        get_calendar_event,
        search_calendar_events,
        list_calendar_events,
        update_calendar_event,
        cancel_calendar_event,
    )
    for wrapper in wrappers:
        assert "db_path" not in wrapper.args
        assert wrapper not in TOOLS
        assert wrapper.name not in {tool.name for tool in TOOLS}
    assert [tool.name for tool in TOOLS] == ["lookup_record", "send_message"]
    assert NEEDS_APPROVAL == {"send_message"}

    created_raw = create_planning_event.invoke(
        {
            "title": "Planning meeting",
            "event_type": "meeting",
            "start_at": "2027-04-01T09:00:00",
            "end_at": "2027-04-01T10:00:00",
            "location": "Meeting room",
            "notes": "Daily planning",
        }
    )
    assert isinstance(created_raw, str)
    created = json.loads(created_raw)
    event_id = assert_success(created)["event"]["event_id"]
    assert created["data"]["external_sync"] is False

    fetched = json.loads(get_calendar_event.invoke({"event_id": event_id}))
    assert fetched == get_event(event_id)
    assert fetched["data"]["event"]["title"] == "Planning meeting"

    updated = json.loads(
        update_calendar_event.invoke(
            {
                "event_id": event_id,
                "title": "Planning meeting updated",
                "event_type": "production",
            }
        )
    )
    assert updated["data"]["event"]["title"] == "Planning meeting updated"
    assert updated["data"]["event"]["event_type"] == "production"
    assert updated["data"]["event"]["location"] == "Meeting room"
    assert updated["data"]["event"]["notes"] == "Daily planning"

    searched = json.loads(
        search_calendar_events.invoke(
            {
                "query": "PLANNING",
                "filters": {"event_type": "production", "date": "2027-04-01"},
                "limit": 5,
            }
        )
    )
    assert [row["event_id"] for row in searched["data"]["records"]] == [event_id]
    assert searched["data"]["external_sync"] is False

    listed = json.loads(
        list_calendar_events.invoke({"filters": {"status": "scheduled"}})
    )
    assert [row["event_id"] for row in listed["data"]["records"]] == [event_id]

    cancelled = json.loads(
        cancel_calendar_event.invoke(
            {"event_id": event_id, "reason": "Mock planning complete"}
        )
    )
    assert cancelled["data"]["event"]["status"] == "cancelled"
    assert cancelled["data"]["event"]["cancellation_reason"] == "Mock planning complete"

    error_payloads = [
        json.loads(get_calendar_event.invoke({"event_id": "EVT-999999"})),
        json.loads(update_calendar_event.invoke({"event_id": event_id})),
        json.loads(
            update_calendar_event.invoke({"event_id": event_id, "title": "Cannot edit"})
        ),
        json.loads(
            create_planning_event.invoke(
                {
                    "title": "Bad time",
                    "event_type": "meeting",
                    "start_at": "2027-04-02T10:00:00",
                    "end_at": "2027-04-02T09:00:00",
                }
            )
        ),
        json.loads(search_calendar_events.invoke({"query": "a", "limit": 0})),
    ]
    assert_not_found(error_payloads[0], "event_not_found")
    assert_invalid(error_payloads[1], "invalid_update")
    assert_invalid(error_payloads[2], "invalid_event_state")
    assert_invalid(error_payloads[3], "invalid_time_range")
    assert_invalid(error_payloads[4], "invalid_limit")
