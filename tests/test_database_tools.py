"""Day 6 tests for the read-only lookup and search database tools."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.database import (
    DB_PATH_ENV_VAR,
    TABLE_SCHEMA,
    create_schema,
    quote_identifier,
)
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.database_tools import (
    lookup_manufacturing_record,
    lookup_record_by_pk,
    search_manufacturing_records,
    search_records,
)

CREATED = "2026-11-18T09:00:00"
UPDATED = "2026-12-01T09:00:00"

FORBIDDEN_MESSAGE_FRAGMENTS = (
    "select ",
    "insert ",
    "update ",
    "delete ",
    "drop ",
    "sqlite",
    "traceback",
    "operationalerror",
    "integrityerror",
    "file:",
    "password",
    "secret",
)


def _insert(connection: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    columns = list(row)
    sql = (
        f"INSERT INTO {quote_identifier(table)} "
        f"({', '.join(quote_identifier(column) for column in columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})"
    )
    connection.execute(sql, [row[column] for column in columns])


def _populate_fixture(connection: sqlite3.Connection) -> None:
    customers = [
        {
            "customer_id": "CUST-001",
            "customer_name": "Alpha Precision Works (Fictional)",
            "city": "Pune",
            "state": "Maharashtra",
            "contact_name": "Asha Rao",
            "contact_email": "alpha@example.example",
            "contact_phone": "+91-00000-10001",
            "status": "active",
            "created_at": CREATED,
            "notes": "Priority customer with 100% inspection.",
        },
        {
            "customer_id": "CUST-002",
            "customer_name": "Beta Components (Fictional)",
            "city": "Chennai",
            "state": "Tamil Nadu",
            "contact_name": "Bala Iyer",
            "contact_email": "beta@example.example",
            "contact_phone": "+91-00000-10002",
            "status": "active",
            "created_at": CREATED,
            "notes": "Export packing required.",
        },
        {
            "customer_id": "CUST-003",
            "customer_name": "Gamma Hydraulics (Fictional)",
            "city": "Pune",
            "state": "Maharashtra",
            "contact_name": "Chitra Das",
            "contact_email": "gamma@example.example",
            "contact_phone": "+91-00000-10003",
            "status": "inactive",
            "created_at": CREATED,
            "notes": None,
        },
        {
            "customer_id": "CUST-004",
            "customer_name": "Delta Assemblies (Fictional)",
            "city": "Mumbai",
            "state": "Maharashtra",
            "contact_name": "Ravi Kumar",
            "contact_email": "delta@example.example",
            "contact_phone": "+91-00000-10004",
            "status": "active",
            "created_at": CREATED,
            "notes": "Local delivery.",
        },
        {
            "customer_id": "CUST-005",
            "customer_name": "Epsilon Assemblies (Fictional)",
            "city": "Bengaluru",
            "state": "Karnataka",
            "contact_name": "Esha Nair",
            "contact_email": "epsilon@example.example",
            "contact_phone": "+91-00000-10005",
            "status": "active",
            "created_at": CREATED,
            "notes": None,
        },
    ]
    for row in customers:
        _insert(connection, "customers", row)

    orders = [
        {
            "order_id": "ORD-001",
            "customer_id": "CUST-001",
            "order_date": "2026-12-20",
            "due_date": "2026-12-24",
            "priority": 1,
            "status": "in_planning",
            "notes": "Urgent bracket order",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
        {
            "order_id": "ORD-002",
            "customer_id": "CUST-002",
            "order_date": "2026-12-20",
            "due_date": "2026-12-25",
            "priority": 2,
            "status": "confirmed",
            "notes": "Export carton requirement",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
        {
            "order_id": "ORD-003",
            "customer_id": "CUST-003",
            "order_date": "2026-12-21",
            "due_date": "2026-12-26",
            "priority": 1,
            "status": "in_planning",
            "notes": None,
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
        {
            "order_id": "ORD-004",
            "customer_id": "CUST-001",
            "order_date": "2026-12-21",
            "due_date": "2026-12-27",
            "priority": 3,
            "status": "on_hold",
            "notes": "Waiting for customer confirmation",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    ]
    for row in orders:
        _insert(connection, "customer_orders", row)

    _insert(
        connection,
        "products",
        {
            "product_id": "PROD-001",
            "product_code": "FG-BRK-A",
            "product_name": "Machined Mounting Bracket A",
            "description": "CNC machined aluminium bracket",
            "unit_of_measure": "pcs",
            "status": "active",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )
    _insert(
        connection,
        "products",
        {
            "product_id": "PROD-002",
            "product_code": "FG-SHF-B",
            "product_name": "Precision Drive Shaft B",
            "description": "Turned steel drive shaft",
            "unit_of_measure": "pcs",
            "status": "inactive",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )

    _insert(
        connection,
        "raw_materials",
        {
            "material_id": "RM-001",
            "material_code": "RM-ALU-01",
            "material_name": "Aluminium Billet 6061",
            "specification": "Fictional 120 mm billet",
            "unit_of_measure": "kg",
            "status": "active",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )
    _insert(
        connection,
        "raw_materials",
        {
            "material_id": "RM-002",
            "material_code": "RM-STL-EN8",
            "material_name": "Carbon Steel Round Bar EN8",
            "specification": "Fictional 25 mm bar",
            "unit_of_measure": "kg",
            "status": "active",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )

    _insert(
        connection,
        "work_centres",
        {
            "work_centre_id": "WC-CNC",
            "work_centre_code": "CNC-CELL",
            "work_centre_name": "CNC Cell",
            "work_centre_type": "cnc",
            "status": "active",
            "description": "Fictional CNC machining cell",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )
    _insert(
        connection,
        "work_centres",
        {
            "work_centre_id": "WC-ASM",
            "work_centre_code": "ASM-CELL",
            "work_centre_name": "Assembly Cell",
            "work_centre_type": "assembly",
            "status": "active",
            "description": "Fictional assembly cell",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    )

    machines = [
        {
            "machine_id": "MCH-001",
            "machine_code": "MCH-CNC-01",
            "machine_name": "CNC Vertical Mill 01",
            "work_centre_id": "WC-CNC",
            "machine_type": "cnc",
            "status": "active",
            "notes": "Primary milling machine",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
        {
            "machine_id": "MCH-002",
            "machine_code": "MCH-CNC-02",
            "machine_name": "Legacy CNC Mill 02",
            "work_centre_id": "WC-CNC",
            "machine_type": "cnc",
            "status": "retired",
            "notes": None,
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
        {
            "machine_id": "MCH-003",
            "machine_code": "MCH-ASM-01",
            "machine_name": "Assembly Bench 01",
            "work_centre_id": "WC-ASM",
            "machine_type": "assembly",
            "status": "maintenance",
            "notes": "Scheduled maintenance",
            "created_at": CREATED,
            "updated_at": UPDATED,
        },
    ]
    for row in machines:
        _insert(connection, "machines", row)


@pytest.fixture()
def fixture_db(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.db"
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    create_schema(connection)
    _populate_fixture(connection)
    connection.commit()
    connection.close()
    return path


def _assert_invalid(result: dict[str, Any], code: str) -> None:
    assert set(result) == {"ok", "status", "data", "error"}
    assert result["ok"] is False
    assert result["status"] == "invalid_input"
    assert result["data"] is None
    assert result["error"]["code"] == code
    assert isinstance(result["error"]["message"], str) and result["error"]["message"]
    _assert_no_internal_leaks(result)


def _assert_database_error(result: dict[str, Any], code: str) -> None:
    assert set(result) == {"ok", "status", "data", "error"}
    assert result["ok"] is False
    assert result["status"] == "database_error"
    assert result["data"] is None
    assert result["error"]["code"] == code
    assert isinstance(result["error"]["message"], str) and result["error"]["message"]
    _assert_no_internal_leaks(result)


def _assert_success(result: dict[str, Any]) -> dict[str, Any]:
    assert set(result) == {"ok", "status", "data", "error"}
    assert result["ok"] is True
    assert result["status"] == "ok"
    assert result["error"] is None
    assert isinstance(result["data"], dict)
    return result["data"]


def _assert_no_internal_leaks(result: dict[str, Any]) -> None:
    message = (result.get("error") or {}).get("message", "")
    lowered = message.lower()
    for fragment in FORBIDDEN_MESSAGE_FRAGMENTS:
        assert fragment not in lowered, f"leaked internals via {fragment!r}: {message!r}"


def _customer_ids(result: dict[str, Any]) -> list[str]:
    return [row["customer_id"] for row in result["data"]["records"]]


# ---------------------------------------------------------------------------
# Lookup tests
# ---------------------------------------------------------------------------


def test_lookup_success_returns_record_fields_in_schema_order(fixture_db):
    result = lookup_record_by_pk("customers", "CUST-001", db_path=fixture_db)
    data = _assert_success(result)

    assert data["table"] == "customers"
    assert data["primary_key"] == "customer_id"
    record = data["record"]
    assert list(record) == list(TABLE_SCHEMA["customers"].column_names)
    assert record == {
        "customer_id": "CUST-001",
        "customer_name": "Alpha Precision Works (Fictional)",
        "city": "Pune",
        "state": "Maharashtra",
        "contact_name": "Asha Rao",
        "contact_email": "alpha@example.example",
        "contact_phone": "+91-00000-10001",
        "status": "active",
        "created_at": CREATED,
        "notes": "Priority customer with 100% inspection.",
    }

    nullable_result = lookup_record_by_pk("customers", "CUST-003", db_path=fixture_db)
    nullable_record = _assert_success(nullable_result)["record"]
    assert list(nullable_record) == list(TABLE_SCHEMA["customers"].column_names)
    assert nullable_record["notes"] is None


def test_lookup_success_with_matching_pk_column_and_other_tables(fixture_db):
    explicit = lookup_record_by_pk(
        "customers", "CUST-002", pk_column="customer_id", db_path=fixture_db
    )
    assert _assert_success(explicit)["record"]["customer_name"] == "Beta Components (Fictional)"

    order = _assert_success(
        lookup_record_by_pk("customer_orders", "ORD-001", db_path=fixture_db)
    )
    assert order["primary_key"] == "order_id"
    assert list(order["record"]) == list(TABLE_SCHEMA["customer_orders"].column_names)
    assert order["record"]["priority"] == 1
    assert order["record"]["status"] == "in_planning"

    product = _assert_success(
        lookup_record_by_pk("products", "PROD-001", db_path=fixture_db)
    )["record"]
    assert product["product_code"] == "FG-BRK-A"
    assert product["product_name"] == "Machined Mounting Bracket A"

    material = _assert_success(
        lookup_record_by_pk("raw_materials", "RM-002", db_path=fixture_db)
    )["record"]
    assert material["material_name"] == "Carbon Steel Round Bar EN8"
    assert material["unit_of_measure"] == "kg"

    machine = _assert_success(
        lookup_record_by_pk("machines", "MCH-002", db_path=fixture_db)
    )["record"]
    assert machine["status"] == "retired"
    assert machine["notes"] is None


def test_lookup_record_not_found_is_distinct_from_errors(fixture_db):
    result = lookup_record_by_pk("customers", "CUST-999", db_path=fixture_db)

    assert set(result) == {"ok", "status", "data", "error"}
    assert result["ok"] is False
    assert result["status"] == "not_found"
    assert result["data"] is None
    assert result["error"]["code"] == "not_found"
    assert "customers" in result["error"]["message"]
    _assert_no_internal_leaks(result)


def test_lookup_invalid_table_names_are_rejected(fixture_db):
    bad_tables = [
        "",
        "unknown_table",
        "Customers",
        "sqlite_master",
        "customers; DROP TABLE customers; --",
        "customers JOIN customer_orders",
        None,
        123,
        ["customers"],
        {"table": "customers"},
    ]
    for table in bad_tables:
        result = lookup_record_by_pk(table, "CUST-001", db_path=fixture_db)
        _assert_invalid(result, "invalid_table")

    # The allowlist held and the database is untouched.
    assert _assert_success(
        lookup_record_by_pk("customers", "CUST-001", db_path=fixture_db)
    )["record"]["customer_id"] == "CUST-001"


def test_lookup_invalid_primary_key_column_is_rejected(fixture_db):
    for pk_column in (
        "customer_name",
        "customer_id; --",
        "CUSTOMER_ID",
        "customers.customer_id",
        "notes",
        "",
        123,
    ):
        result = lookup_record_by_pk(
            "customers", "CUST-001", pk_column=pk_column, db_path=fixture_db
        )
        _assert_invalid(result, "invalid_primary_key")

    # A table's PK column is not valid for a different table either.
    wrong_table_pk = lookup_record_by_pk(
        "customers", "ORD-001", pk_column="order_id", db_path=fixture_db
    )
    _assert_invalid(wrong_table_pk, "invalid_primary_key")


def test_lookup_invalid_primary_key_values_are_rejected(fixture_db):
    for record_id in ("", "   ", None, 123, 1.5, ["CUST-001"], "x" * 201, "CUST-001\x00"):
        result = lookup_record_by_pk("customers", record_id, db_path=fixture_db)
        _assert_invalid(result, "invalid_value")


def test_lookup_missing_database_returns_safe_database_error(tmp_path):
    missing = tmp_path / "not_initialized.db"
    result = lookup_record_by_pk("customers", "CUST-001", db_path=missing)

    _assert_database_error(result, "database_not_found")
    assert str(missing) not in json.dumps(result)
    assert not missing.exists()


def test_lookup_invalid_database_path_configuration(fixture_db):
    _assert_database_error(
        lookup_record_by_pk("customers", "CUST-001", db_path=""),
        "invalid_database_path",
    )
    _assert_database_error(
        lookup_record_by_pk("customers", "CUST-001", db_path=123),  # type: ignore[arg-type]
        "invalid_database_path",
    )


def test_lookup_missing_table_in_existing_database_is_database_error(tmp_path):
    path = tmp_path / "unrelated.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE unrelated (id TEXT)")
    connection.commit()
    connection.close()

    result = lookup_record_by_pk("customers", "CUST-001", db_path=path)
    _assert_database_error(result, "table_missing")
    assert "unrelated" not in result["error"]["message"].lower()


def test_lookup_corrupt_database_hides_internal_details(tmp_path):
    path = tmp_path / "corrupt.db"
    path.write_bytes(b"this is definitely not a SQLite database file")

    result = lookup_record_by_pk("customers", "CUST-001", db_path=path)
    _assert_database_error(result, "query_failed")
    assert "not a sqlite" not in result["error"]["message"].lower()


def test_lookup_sql_injection_attempts_are_parameterized(fixture_db):
    payloads = [
        "CUST-001' OR '1'='1",
        "CUST-001' --",
        "CUST-001'; DROP TABLE customers; --",
        "CUST-001' UNION SELECT * FROM customers --",
        "' OR 1=1 --",
        "%",
    ]
    for payload in payloads:
        result = lookup_record_by_pk("customers", payload, db_path=fixture_db)
        assert result["ok"] is False
        assert result["status"] == "not_found"
        assert result["data"] is None
        assert result["error"]["code"] == "not_found"
        _assert_no_internal_leaks(result)

    connection = sqlite3.connect(fixture_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 5
    finally:
        connection.close()
    assert lookup_record_by_pk("customers", "CUST-001", db_path=fixture_db)["ok"] is True


# ---------------------------------------------------------------------------
# Search tests
# ---------------------------------------------------------------------------


def test_search_success_text_search_returns_expected_envelope(fixture_db):
    result = search_records("customers", "Pune", db_path=fixture_db)
    data = _assert_success(result)

    assert list(data) == [
        "table",
        "records",
        "count",
        "limit",
        "offset",
        "has_more",
        "query",
        "search_columns",
        "filters",
    ]
    assert data["table"] == "customers"
    assert data["count"] == 2
    assert len(data["records"]) == 2
    assert [row["customer_id"] for row in data["records"]] == ["CUST-001", "CUST-003"]
    for record in data["records"]:
        assert list(record) == list(TABLE_SCHEMA["customers"].column_names)
    assert data["records"][0]["customer_name"] == "Alpha Precision Works (Fictional)"
    assert data["records"][0]["notes"] == "Priority customer with 100% inspection."
    assert data["records"][1]["notes"] is None
    assert data["limit"] == 20
    assert data["offset"] == 0
    assert data["has_more"] is False
    assert data["query"] == "Pune"
    assert data["search_columns"] == list(TABLE_SCHEMA["customers"].searchable)
    assert data["filters"] == {}


def test_search_is_case_insensitive(fixture_db):
    expected = ["CUST-001", "CUST-003"]
    for query in ("pune", "PUNE", "PuNe", "  pUnE  "):
        result = search_records("customers", query, db_path=fixture_db)
        data = _assert_success(result)
        assert [row["customer_id"] for row in data["records"]] == expected
        assert data["count"] == 2

    notes_result = search_records("customers", "pRiOrItY", db_path=fixture_db)
    assert _customer_ids(notes_result) == ["CUST-001"]
    assert notes_result["data"]["query"] == "pRiOrItY"

    name_result = search_records("machines", "cnc", db_path=fixture_db)
    machine_ids = [row["machine_id"] for row in _assert_success(name_result)["records"]]
    assert machine_ids == ["MCH-001", "MCH-002"]


def test_search_can_restrict_to_selected_columns(fixture_db):
    restricted = search_records(
        "customers", "Pune", columns=["city"], db_path=fixture_db
    )
    assert _customer_ids(restricted) == ["CUST-001", "CUST-003"]
    assert restricted["data"]["search_columns"] == ["city"]

    not_in_name = search_records(
        "customers", "Pune", columns=["customer_name"], db_path=fixture_db
    )
    assert _assert_success(not_in_name)["records"] == []
    assert not_in_name["data"]["search_columns"] == ["customer_name"]

    not_selected = search_records(
        "customers", "export", columns=["city"], db_path=fixture_db
    )
    assert _assert_success(not_selected)["count"] == 0

    all_default = search_records("customers", "export", db_path=fixture_db)
    assert all_default["data"]["count"] == 1
    assert _customer_ids(all_default) == ["CUST-002"]

    tuple_columns = search_records(
        "machines", "assembly", columns=("machine_name", "machine_type"), db_path=fixture_db
    )
    assert [row["machine_id"] for row in tuple_columns["data"]["records"]] == ["MCH-003"]
    assert tuple_columns["data"]["search_columns"] == ["machine_name", "machine_type"]


def test_search_no_matching_results_is_ok_with_empty_list(fixture_db):
    result = search_records("customers", "no-such-customer-xyz", db_path=fixture_db)
    data = _assert_success(result)

    assert data["records"] == []
    assert data["count"] == 0
    assert data["has_more"] is False
    assert data["query"] == "no-such-customer-xyz"


def test_search_treats_query_as_literal_text_not_sql_or_like_pattern(fixture_db):
    # '%' and '_' must match literally, not act as SQL LIKE wildcards.
    percent = _assert_success(search_records("customers", "%", db_path=fixture_db))
    assert [row["customer_id"] for row in percent["records"]] == ["CUST-001"]
    underscore = _assert_success(search_records("customers", "_", db_path=fixture_db))
    assert underscore["records"] == []

    for payload in (
        "' OR '1'='1",
        "Pune' --",
        "'; DROP TABLE customers; --",
        '" OR 1=1 --',
        "1; DELETE FROM customers",
    ):
        result = search_records("customers", payload, db_path=fixture_db)
        data = _assert_success(result)
        assert data["records"] == []
        assert data["count"] == 0
        _assert_no_internal_leaks(result)

    connection = sqlite3.connect(fixture_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 5
    finally:
        connection.close()


def test_search_empty_query_returns_empty_ok_result(fixture_db):
    default_columns = list(TABLE_SCHEMA["customers"].searchable)
    for query in ("", "   ", "\t\n"):
        result = search_records("customers", query, db_path=fixture_db)
        data = _assert_success(result)
        assert data == {
            "table": "customers",
            "records": [],
            "count": 0,
            "limit": 20,
            "offset": 0,
            "has_more": False,
            "query": "",
            "search_columns": default_columns,
            "filters": {},
        }


def test_search_empty_query_with_filters_is_filter_only(fixture_db):
    result = search_records(
        "customers", "   ", filters={"status": "active"}, db_path=fixture_db
    )
    data = _assert_success(result)
    assert [row["customer_id"] for row in data["records"]] == [
        "CUST-001", "CUST-002", "CUST-004", "CUST-005",
    ]
    assert data["query"] == ""
    assert data["filters"] == {"status": "active"}
    assert data["count"] == 4


def test_search_with_supported_filters(fixture_db):
    active = _assert_success(
        search_records("customers", filters={"status": "active"}, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in active["records"]] == [
        "CUST-001", "CUST-002", "CUST-004", "CUST-005",
    ]

    pune = _assert_success(
        search_records("customers", filters={"city": "Pune"}, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in pune["records"]] == ["CUST-001", "CUST-003"]

    combined = _assert_success(
        search_records(
            "customers",
            filters={"status": "active", "city": "Pune"},
            db_path=fixture_db,
        )
    )
    assert [row["customer_id"] for row in combined["records"]] == ["CUST-001"]
    assert combined["filters"] == {"status": "active", "city": "Pune"}

    text_and_filter = _assert_success(
        search_records(
            "customers",
            "alpha",
            filters={"status": "active"},
            db_path=fixture_db,
        )
    )
    assert [row["customer_id"] for row in text_and_filter["records"]] == ["CUST-001"]

    mismatch = _assert_success(
        search_records(
            "customers",
            "alpha",
            filters={"status": "inactive"},
            db_path=fixture_db,
        )
    )
    assert mismatch["records"] == []

    orders_by_status = _assert_success(
        search_records(
            "customer_orders", filters={"status": "in_planning"}, db_path=fixture_db
        )
    )
    assert [row["order_id"] for row in orders_by_status["records"]] == [
        "ORD-001", "ORD-003",
    ]

    orders_by_priority = _assert_success(
        search_records("customer_orders", filters={"priority": 1}, db_path=fixture_db)
    )
    assert [row["order_id"] for row in orders_by_priority["records"]] == [
        "ORD-001", "ORD-003",
    ]
    assert orders_by_priority["filters"] == {"priority": 1}

    orders_by_customer = _assert_success(
        search_records(
            "customer_orders", filters={"customer_id": "CUST-001"}, db_path=fixture_db
        )
    )
    assert [row["order_id"] for row in orders_by_customer["records"]] == [
        "ORD-001", "ORD-004",
    ]

    urgent_in_planning = _assert_success(
        search_records(
            "customer_orders",
            "urgent",
            filters={"status": "in_planning"},
            db_path=fixture_db,
        )
    )
    assert [row["order_id"] for row in urgent_in_planning["records"]] == ["ORD-001"]

    maintenance = _assert_success(
        search_records("machines", filters={"status": "maintenance"}, db_path=fixture_db)
    )
    assert [row["machine_id"] for row in maintenance["records"]] == ["MCH-003"]

    assembly_maintenance = _assert_success(
        search_records(
            "machines",
            "assembly",
            filters={"status": "maintenance"},
            db_path=fixture_db,
        )
    )
    assert [row["machine_id"] for row in assembly_maintenance["records"]] == ["MCH-003"]

    cnc_maintenance = _assert_success(
        search_records(
            "machines",
            "cnc",
            filters={"status": "maintenance"},
            db_path=fixture_db,
        )
    )
    assert cnc_maintenance["records"] == []

    cnc_cell = _assert_success(
        search_records(
            "machines",
            filters={"work_centre_id": "WC-CNC", "machine_type": "cnc"},
            db_path=fixture_db,
        )
    )
    assert [row["machine_id"] for row in cnc_cell["records"]] == ["MCH-001", "MCH-002"]


def test_search_invalid_filters_are_rejected(fixture_db):
    invalid_value_filters = [
        {"status": "bogus"},
        {"status": "ACTIVE"},
        {"status": None},
        {"city": 123},
        {"city": ""},
        {"city": "   "},
        {"city": ["Pune"]},
        {"city": "x" * 201},
        {"city": "Pune\x00"},
    ]
    for filters in invalid_value_filters:
        result = search_records("customers", "Pune", filters=filters, db_path=fixture_db)
        _assert_invalid(result, "invalid_filter_value")

    for filters in (
        {"priority": "1"},
        {"priority": True},
        {"priority": 1.0},
        {"status": "confirmed", "priority": 2.5},
    ):
        result = search_records(
            "customer_orders", filters=filters, db_path=fixture_db
        )
        _assert_invalid(result, "invalid_filter_value")

    invalid_column_filters = [
        {"customer_name": "Alpha Precision Works (Fictional)"},
        {"contact_name": "Asha Rao"},
        {"created_at": CREATED},
        {"status; DROP TABLE customers": "active"},
        {"city = 'Pune' OR 1=1 --": "x"},
        {"": "x"},
    ]
    for filters in invalid_column_filters:
        result = search_records(
            "customers", filters=filters, db_path=fixture_db
        )
        _assert_invalid(result, "invalid_filter_column")

    for bad_filters in (["status", "active"], "status=active", 42, True):
        result = search_records(
            "customers", filters=bad_filters, db_path=fixture_db  # type: ignore[arg-type]
        )
        _assert_invalid(result, "invalid_filter_value")

    # Validation happened before any query and the database is unchanged.
    still_active = search_records(
        "customers", filters={"status": "active"}, db_path=fixture_db
    )
    assert _assert_success(still_active)["count"] == 4


def test_search_invalid_table_names_are_rejected(fixture_db):
    for table in (
        "",
        "unknown_table",
        "Customers",
        "sqlite_master",
        "customers; DROP TABLE customers; --",
        None,
        42,
        ["customers"],
        {"table": "customers"},
    ):
        result = search_records(table, "Pune", db_path=fixture_db)
        _assert_invalid(result, "invalid_table")

    assert search_records("customers", "Pune", db_path=fixture_db)["data"]["count"] == 2


def test_search_invalid_columns_are_rejected(fixture_db):
    invalid_columns = [
        "customer_name",
        b"city",
        [],
        ["customer_name", "unknown_column"],
        ["customer_name", "password"],
        ["created_at"],
        ["customer_name", "customer_name"],
        ["city", 123],
        ["city; DROP TABLE customers"],
        ["city", None],
        {"city": True},
        123,
    ]
    for columns in invalid_columns:
        result = search_records(
            "customers", "Pune", columns=columns, db_path=fixture_db  # type: ignore[arg-type]
        )
        _assert_invalid(result, "invalid_column")

    # Existing schema columns that are not approved for search are rejected too.
    orders_result = search_records(
        "customer_orders", "2026", columns=["order_date"], db_path=fixture_db
    )
    _assert_invalid(orders_result, "invalid_column")

    assert search_records("customers", "Pune", db_path=fixture_db)["data"]["count"] == 2


def test_search_query_input_validation(fixture_db):
    for query in (None, 123, 1.5, ["Pune"], {"q": "Pune"}):
        result = search_records("customers", query, db_path=fixture_db)  # type: ignore[arg-type]
        _assert_invalid(result, "invalid_query")

    _assert_invalid(
        search_records("customers", "x" * 201, db_path=fixture_db), "invalid_query"
    )
    _assert_invalid(
        search_records("customers", "Pune\x00", db_path=fixture_db), "invalid_query"
    )

    max_length = search_records("customers", "x" * 200, db_path=fixture_db)
    data = _assert_success(max_length)
    assert data["records"] == []
    assert data["query"] == "x" * 200


def test_search_limit_and_pagination(fixture_db):
    all_matches = search_records("customers", "a", db_path=fixture_db)
    all_data = _assert_success(all_matches)
    assert [row["customer_id"] for row in all_data["records"]] == [
        "CUST-001", "CUST-002", "CUST-003", "CUST-004", "CUST-005",
    ]
    assert all_data["count"] == 5
    assert all_data["has_more"] is False

    first = _assert_success(
        search_records("customers", "a", limit=2, offset=0, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in first["records"]] == ["CUST-001", "CUST-002"]
    assert first["count"] == 2
    assert first["limit"] == 2
    assert first["offset"] == 0
    assert first["has_more"] is True
    assert len(first["records"]) == 2  # limit + 1 lookahead row is not returned

    second = _assert_success(
        search_records("customers", "a", limit=2, offset=2, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in second["records"]] == ["CUST-003", "CUST-004"]
    assert second["has_more"] is True

    third = _assert_success(
        search_records("customers", "a", limit=2, offset=4, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in third["records"]] == ["CUST-005"]
    assert third["count"] == 1
    assert third["has_more"] is False

    past_end = _assert_success(
        search_records("customers", "a", limit=2, offset=5, db_path=fixture_db)
    )
    assert past_end["records"] == []
    assert past_end["count"] == 0
    assert past_end["has_more"] is False

    middle = _assert_success(
        search_records("customers", "a", limit=3, offset=1, db_path=fixture_db)
    )
    assert [row["customer_id"] for row in middle["records"]] == [
        "CUST-002", "CUST-003", "CUST-004",
    ]
    assert middle["has_more"] is True

    filtered_page = _assert_success(
        search_records(
            "customers",
            "a",
            filters={"status": "active"},
            limit=2,
            offset=2,
            db_path=fixture_db,
        )
    )
    assert [row["customer_id"] for row in filtered_page["records"]] == [
        "CUST-004", "CUST-005",
    ]
    assert filtered_page["has_more"] is False

    max_limit = _assert_success(
        search_records("customers", "a", limit=100, db_path=fixture_db)
    )
    assert max_limit["count"] == 5
    assert max_limit["has_more"] is False

    max_offset = _assert_success(
        search_records("customers", "a", offset=1_000_000, db_path=fixture_db)
    )
    assert max_offset["records"] == []


def test_search_limit_and_offset_validation(fixture_db):
    for limit in (0, -1, 101, 2.5, "2", True, False, None):
        result = search_records(
            "customers", "a", limit=limit, db_path=fixture_db  # type: ignore[arg-type]
        )
        _assert_invalid(result, "invalid_limit")

    for offset in (-1, 1_000_001, 10**12, 1.5, "0", True, False, None):
        result = search_records(
            "customers", "a", offset=offset, db_path=fixture_db  # type: ignore[arg-type]
        )
        _assert_invalid(result, "invalid_offset")

    # Table/database errors still take precedence only after valid input checks.
    assert search_records("customers", "a", limit=1, offset=0, db_path=fixture_db)["ok"]


def test_search_missing_database_returns_safe_database_error(tmp_path):
    missing = tmp_path / "not_initialized.db"
    result = search_records("customers", "Pune", db_path=missing)

    _assert_database_error(result, "database_not_found")
    assert str(missing) not in json.dumps(result)
    assert not missing.exists()

    _assert_database_error(
        search_records("customers", "Pune", db_path=""),
        "invalid_database_path",
    )


def test_search_missing_table_and_corrupt_database(tmp_path):
    unrelated = tmp_path / "unrelated.db"
    connection = sqlite3.connect(unrelated)
    connection.execute("CREATE TABLE unrelated (id TEXT)")
    connection.commit()
    connection.close()
    _assert_database_error(
        search_records("customers", "Pune", db_path=unrelated),
        "table_missing",
    )

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is definitely not a SQLite database file")
    _assert_database_error(
        search_records("customers", "Pune", db_path=corrupt),
        "query_failed",
    )


def test_tools_are_read_only_and_do_not_modify_database_file(fixture_db):
    before = hashlib.sha256(fixture_db.read_bytes()).hexdigest()

    lookup_record_by_pk("customers", "CUST-001", db_path=fixture_db)
    lookup_record_by_pk("customers", "CUST-999", db_path=fixture_db)
    search_records("customers", "Pune", db_path=fixture_db)
    search_records("customers", "a", limit=2, offset=0, db_path=fixture_db)
    search_records("customers", "x' OR 1=1 --", db_path=fixture_db)
    search_records("unknown", "Pune", db_path=fixture_db)

    after = hashlib.sha256(fixture_db.read_bytes()).hexdigest()
    assert after == before


# ---------------------------------------------------------------------------
# Optional LangChain wrappers and scope checks
# ---------------------------------------------------------------------------


def test_langchain_wrappers_use_configured_env_path_and_return_json(fixture_db, monkeypatch):
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(fixture_db))

    assert "db_path" not in lookup_manufacturing_record.args
    assert "db_path" not in search_manufacturing_records.args

    lookup_raw = lookup_manufacturing_record.invoke(
        {"table": "machines", "record_id": "MCH-002"}
    )
    assert isinstance(lookup_raw, str)
    lookup_payload = json.loads(lookup_raw)
    assert lookup_payload == lookup_record_by_pk("machines", "MCH-002")
    assert lookup_payload["ok"] is True
    assert lookup_payload["data"]["primary_key"] == "machine_id"
    assert lookup_payload["data"]["record"]["status"] == "retired"

    search_raw = search_manufacturing_records.invoke(
        {"table": "customer_orders", "filters": {"status": "in_planning"}}
    )
    assert isinstance(search_raw, str)
    search_payload = json.loads(search_raw)
    assert search_payload["ok"] is True
    assert [row["order_id"] for row in search_payload["data"]["records"]] == [
        "ORD-001", "ORD-003",
    ]
    assert search_payload["data"]["query"] == ""

    default_query_payload = json.loads(
        search_manufacturing_records.invoke({"table": "customers"})
    )
    assert default_query_payload["status"] == "ok"
    assert default_query_payload["data"]["records"] == []

    columns_payload = json.loads(
        search_manufacturing_records.invoke(
            {
                "table": "customers",
                "query": "a",
                "columns": ["city"],
                "limit": 2,
                "offset": 0,
            }
        )
    )
    assert columns_payload["ok"] is True
    assert columns_payload["data"]["search_columns"] == ["city"]
    assert [row["customer_id"] for row in columns_payload["data"]["records"]] == [
        "CUST-002", "CUST-004",
    ]
    assert columns_payload["data"]["has_more"] is True


def test_langchain_wrappers_return_safe_structured_errors(fixture_db, tmp_path, monkeypatch):
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(fixture_db))

    not_found = json.loads(
        lookup_manufacturing_record.invoke({"table": "customers", "record_id": "CUST-999"})
    )
    assert not_found["ok"] is False
    assert not_found["status"] == "not_found"
    assert not_found["error"]["code"] == "not_found"
    _assert_no_internal_leaks(not_found)

    bad_table = json.loads(
        lookup_manufacturing_record.invoke(
            {"table": "customers; DROP TABLE customers; --", "record_id": "CUST-001"}
        )
    )
    _assert_invalid(bad_table, "invalid_table")

    bad_column = json.loads(
        search_manufacturing_records.invoke(
            {"table": "customers", "query": "Pune", "columns": ["password"]}
        )
    )
    _assert_invalid(bad_column, "invalid_column")

    bad_filter = json.loads(
        search_manufacturing_records.invoke(
            {"table": "customers", "query": "Pune", "filters": {"status": "bogus"}}
        )
    )
    _assert_invalid(bad_filter, "invalid_filter_value")

    missing = tmp_path / "missing_via_env.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(missing))
    for raw in (
        lookup_manufacturing_record.invoke({"table": "customers", "record_id": "CUST-001"}),
        search_manufacturing_records.invoke({"table": "customers", "query": "Pune"}),
    ):
        payload = json.loads(raw)
        _assert_database_error(payload, "database_not_found")
        assert str(missing) not in raw
    assert not missing.exists()


def test_new_tools_are_not_wired_into_template_tool_list():
    assert [tool.name for tool in TOOLS] == ["lookup_record", "send_message"]
    assert NEEDS_APPROVAL == {"send_message"}
    assert lookup_manufacturing_record not in TOOLS
    assert search_manufacturing_records not in TOOLS
    assert lookup_manufacturing_record.name == "lookup_manufacturing_record"
    assert search_manufacturing_records.name == "search_manufacturing_records"
