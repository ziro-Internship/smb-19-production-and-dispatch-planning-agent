"""Day 6 tests for the SQLite data-access layer (app/database.py)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from app.database import (
    DB_PATH_ENV_VAR,
    DEFAULT_DB_PATH,
    DEFAULT_DATA_DIR,
    TABLE_ORDER,
    TABLE_SCHEMA,
    MANIFEST_FILENAME,
    DatabaseExistsError,
    DatabaseInitializationError,
    DatabaseNotFoundError,
    connect_readonly,
    create_schema,
    initialize_database,
    resolve_db_path,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_validator():
    path = ROOT / "scripts" / "validate_data.py"
    spec = importlib.util.spec_from_file_location("smb19_validate_data_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _snapshot_source_data() -> dict[str, str]:
    """Hash the synthetic CSVs and manifest so tests can prove they were untouched."""
    files = sorted(DEFAULT_DATA_DIR.glob("*.csv")) + [DEFAULT_DATA_DIR / MANIFEST_FILENAME]
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def _copy_data_dir(tmp_path: Path) -> Path:
    target = tmp_path / "data_copy"
    shutil.copytree(DEFAULT_DATA_DIR, target)
    return target


def _rewrite_csv(path: Path, mutator) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    mutator(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


def test_schema_metadata_matches_validator_and_data_schema():
    vd = _load_validator()

    assert list(TABLE_ORDER) == list(vd.TABLE_ORDER)
    assert len(TABLE_ORDER) == 20
    assert set(TABLE_SCHEMA) == set(vd.TABLE_SPECS)

    manifest = json.loads((DEFAULT_DATA_DIR / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert set(TABLE_ORDER) == set(manifest["record_counts"])

    db_fks = {
        (parent_table, parent_column, table_name, child_column)
        for table_name, spec in TABLE_SCHEMA.items()
        for child_column, parent_table, parent_column in spec.foreign_keys
    }
    validator_fks = {
        (parent, parent_column, child, child_column)
        for parent, parent_column, child, child_column, _nullable in vd.FKS
    }
    assert db_fks == validator_fks

    db_uniques = {
        (table_name, unique)
        for table_name, spec in TABLE_SCHEMA.items()
        for unique in spec.uniques
        if table_name != "approvals"
    }
    validator_uniques = {(table, tuple(columns)) for table, columns in vd.UNIQUES}
    assert db_uniques == validator_uniques
    assert set(TABLE_SCHEMA["approvals"].uniques) == {("production_plan_id",), ("dispatch_plan_id",)}

    for table_name, spec in TABLE_SCHEMA.items():
        expected = vd.TABLE_SPECS[table_name]
        assert list(spec.column_names) == expected["columns"]
        assert spec.primary_key == expected["pk"]
        assert {c.name for c in spec.columns if c.nullable} == expected["nullable"]
        assert {c.name: list(c.enum) for c in spec.columns if c.enum} == expected["enums"]
        assert set(spec.searchable) <= set(expected["columns"])
        assert set(spec.filterable) <= set(expected["columns"])


def test_schema_enforces_enum_fk_and_unique_constraints():
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    create_schema(connection)

    customer_sql = """
        INSERT INTO customers (
            customer_id, customer_name, city, state, contact_name,
            contact_email, contact_phone, status, created_at, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    valid_customer = (
        "CUST-001", "Alpha Works (Fictional)", "Pune", "Maharashtra", "Asha Rao",
        "alpha@example.example", "+91-00000-10001", "active",
        "2026-11-18T09:00:00", None,
    )
    connection.execute(customer_sql, valid_customer)

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(customer_sql, (*valid_customer[:7], "bogus", *valid_customer[8:]))

    order_sql = """
        INSERT INTO customer_orders (
            order_id, customer_id, order_date, due_date, priority, status,
            notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            order_sql,
            (
                "ORD-999", "CUST-999", "2026-12-20", "2026-12-24", 1, "confirmed",
                None, "2026-12-20T09:00:00", "2026-12-20T09:00:00",
            ),
        )

    product_sql = """
        INSERT INTO products (
            product_id, product_code, product_name, description,
            unit_of_measure, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    product_row = (
        "PROD-001", "FG-BRK-A", "Bracket (Fictional)", None,
        "pcs", "active", "2026-11-20T09:00:00", "2026-11-20T09:00:00",
    )
    connection.execute(product_sql, product_row)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(product_sql, ("PROD-002", *product_row[1:]))

    connection.close()


def test_initialize_database_builds_full_dataset_and_readonly_access(tmp_path):
    before = _snapshot_source_data()
    target = tmp_path / "nested" / "smb19.db"

    counts = initialize_database(target)

    assert target.is_file()
    assert set(counts) == set(TABLE_ORDER)
    assert sum(counts.values()) == 448

    manifest = json.loads((DEFAULT_DATA_DIR / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert counts == {table: int(count) for table, count in manifest["record_counts"].items()}
    assert _snapshot_source_data() == before

    connection = connect_readonly(target)
    try:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert tables == set(TABLE_ORDER)

        row = connection.execute(
            "SELECT customer_name, city, status FROM customers WHERE customer_id = ?",
            ("CUST-001",),
        ).fetchone()
        assert row["customer_name"] == "Bakshi Enterprises Private Limited (Fictional)"
        assert row["city"] == "Pune"
        assert row["status"] == "active"

        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE should_not_be_allowed (id INTEGER)")
        with pytest.raises(sqlite3.OperationalError):
            connection.execute(
                "UPDATE customers SET status = 'inactive' WHERE customer_id = 'CUST-001'"
            )
    finally:
        connection.close()


def test_connect_readonly_missing_file_does_not_create_database(tmp_path):
    target = tmp_path / "missing.db"

    with pytest.raises(DatabaseNotFoundError):
        connect_readonly(target)

    assert not target.exists()


def test_initialize_database_refuses_overwrite_without_force(tmp_path):
    target = tmp_path / "smb19.db"
    counts = initialize_database(target)

    marker_connection = sqlite3.connect(target)
    marker_connection.execute("CREATE TABLE marker (value TEXT)")
    marker_connection.execute("INSERT INTO marker VALUES ('keep-me')")
    marker_connection.commit()
    marker_connection.close()

    with pytest.raises(DatabaseExistsError):
        initialize_database(target)

    check = sqlite3.connect(target)
    try:
        assert check.execute("SELECT value FROM marker").fetchone()[0] == "keep-me"
    finally:
        check.close()

    counts_again = initialize_database(target, overwrite=True)
    assert counts_again == counts

    rebuilt = sqlite3.connect(target)
    try:
        marker = rebuilt.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'marker'"
        ).fetchone()
        assert marker is None
        assert rebuilt.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == counts["customers"]
    finally:
        rebuilt.close()


def test_initialize_database_constraint_failure_is_atomic(tmp_path):
    target = tmp_path / "smb19.db"
    initialize_database(target)
    marker_connection = sqlite3.connect(target)
    marker_connection.execute("CREATE TABLE marker (value TEXT)")
    marker_connection.execute("INSERT INTO marker VALUES ('original')")
    marker_connection.commit()
    marker_connection.close()

    bad_data_dir = _copy_data_dir(tmp_path)

    def corrupt_order_status(rows):
        status_index = rows[0].index("status")
        rows[1][status_index] = "not_a_valid_status"

    _rewrite_csv(bad_data_dir / "customer_orders.csv", corrupt_order_status)

    with pytest.raises(DatabaseInitializationError, match="customer_orders"):
        initialize_database(target, data_dir=bad_data_dir, overwrite=True)

    # The original database is still intact and no temporary build files remain.
    check = sqlite3.connect(target)
    try:
        assert check.execute("SELECT value FROM marker").fetchone()[0] == "original"
    finally:
        check.close()
    assert list(tmp_path.glob(".smb19-db-*")) == []

    new_target = tmp_path / "should_not_exist.db"
    with pytest.raises(DatabaseInitializationError, match="customer_orders"):
        initialize_database(new_target, data_dir=bad_data_dir)
    assert not new_target.exists()
    assert list(tmp_path.glob(".smb19-db-*")) == []


def test_initialize_database_manifest_count_mismatch_fails_cleanly(tmp_path):
    bad_data_dir = _copy_data_dir(tmp_path)
    # approvals is a leaf table, so removing a row keeps foreign keys valid and
    # exercises the manifest row-count verification specifically.
    _rewrite_csv(bad_data_dir / "approvals.csv", lambda rows: rows.pop())
    target = tmp_path / "smb19.db"

    with pytest.raises(DatabaseInitializationError, match="record_counts"):
        initialize_database(target, data_dir=bad_data_dir)

    assert not target.exists()
    assert list(tmp_path.glob(".smb19-db-*")) == []


def test_initialize_database_missing_source_dir_fails(tmp_path):
    target = tmp_path / "smb19.db"
    with pytest.raises(DatabaseInitializationError):
        initialize_database(target, data_dir=tmp_path / "no_such_data_dir")
    assert not target.exists()


def test_resolve_db_path_precedence_and_validation(tmp_path, monkeypatch):
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    assert resolve_db_path() == DEFAULT_DB_PATH

    env_path = tmp_path / "from_env.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(env_path))
    assert resolve_db_path() == env_path

    explicit_path = tmp_path / "explicit.db"
    assert resolve_db_path(explicit_path) == explicit_path
    assert resolve_db_path(str(explicit_path)) == explicit_path

    with pytest.raises(ValueError):
        resolve_db_path("")
    with pytest.raises(ValueError):
        resolve_db_path("   ")
    with pytest.raises(ValueError):
        resolve_db_path(123)  # type: ignore[arg-type]
