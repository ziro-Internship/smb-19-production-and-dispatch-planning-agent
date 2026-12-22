"""SQLite access layer for the SMB-19 synthetic manufacturing dataset.

This module provides the local data-access foundation for the Day 6 read-only
database tools:

- an explicit allowlist of the 20 tables and their columns, primary keys,
  constraints and approved search/filter columns, derived from ``DATA_SCHEMA.md``;
- read-only connections for lookup and search (``mode=ro`` plus
  ``PRAGMA query_only = ON``);
- a reproducible CSV -> SQLite initializer.

The local SQLite database is **not** created automatically by lookup or search.
Initialise it separately from the repository root::

    python scripts/init_db.py

or programmatically::

    from app.database import initialize_database
    initialize_database()

The default database path is ``data/smb19.db``. It can be overridden with the
``SMB19_DB_PATH`` environment variable or an explicit ``db_path`` argument. It
is a local generated artifact and is listed in ``.gitignore``.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "smb19.db"
DB_PATH_ENV_VAR = "SMB19_DB_PATH"
MANIFEST_FILENAME = "generation_manifest.json"

_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


class DatabaseError(Exception):
    """Base error for local SMB-19 database operations."""


class DatabaseNotFoundError(DatabaseError):
    """Raised when the local SQLite database file has not been initialised."""


class DatabaseInitializationError(DatabaseError):
    """Raised when the local SQLite database cannot be built from the CSVs."""


class DatabaseExistsError(DatabaseInitializationError):
    """Raised when initialisation would overwrite an existing database."""


@dataclass(frozen=True)
class ColumnSpec:
    """One column in the SMB-19 schema allowlist."""

    name: str
    type: str  # "TEXT", "INTEGER" or "REAL"
    nullable: bool = False
    enum: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableSpec:
    """One table in the SMB-19 schema allowlist.

    ``uniques`` holds column tuples for UNIQUE constraints.
    ``foreign_keys`` holds (child_column, parent_table, parent_column) tuples.
    ``checks`` holds trusted, schema-derived SQL boolean expressions.
    ``searchable`` and ``filterable`` are the explicit tool allowlists.
    """

    name: str
    primary_key: str
    columns: tuple[ColumnSpec, ...]
    uniques: tuple[tuple[str, ...], ...] = ()
    foreign_keys: tuple[tuple[str, str, str], ...] = ()
    checks: tuple[str, ...] = ()
    searchable: tuple[str, ...] = ()
    filterable: tuple[str, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> ColumnSpec | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None


def _text(
    name: str,
    *,
    nullable: bool = False,
    enum: Iterable[str] = (),
) -> ColumnSpec:
    return ColumnSpec(name, "TEXT", nullable, tuple(enum))


def _integer(name: str, *, nullable: bool = False) -> ColumnSpec:
    return ColumnSpec(name, "INTEGER", nullable)


def _real(name: str, *, nullable: bool = False) -> ColumnSpec:
    return ColumnSpec(name, "REAL", nullable)


# Table order follows DATA_SCHEMA.md section 4 and scripts/validate_data.py so
# parent rows are inserted before the child rows that reference them.
TABLE_SCHEMA: dict[str, TableSpec] = {
    "customers": TableSpec(
        name="customers",
        primary_key="customer_id",
        columns=(
            _text("customer_id"),
            _text("customer_name"),
            _text("city"),
            _text("state", nullable=True),
            _text("contact_name", nullable=True),
            _text("contact_email", nullable=True),
            _text("contact_phone", nullable=True),
            _text("status", enum=("active", "inactive")),
            _text("created_at"),
            _text("notes", nullable=True),
        ),
        searchable=(
            "customer_id",
            "customer_name",
            "city",
            "state",
            "contact_name",
            "contact_email",
            "contact_phone",
            "status",
            "notes",
        ),
        filterable=("status", "city", "state"),
    ),
    "customer_orders": TableSpec(
        name="customer_orders",
        primary_key="order_id",
        columns=(
            _text("order_id"),
            _text("customer_id"),
            _text("order_date"),
            _text("due_date"),
            _integer("priority"),
            _text(
                "status",
                enum=(
                    "draft",
                    "confirmed",
                    "in_planning",
                    "partially_fulfilled",
                    "fulfilled",
                    "cancelled",
                    "on_hold",
                ),
            ),
            _text("notes", nullable=True),
            _text("created_at"),
            _text("updated_at"),
        ),
        foreign_keys=(("customer_id", "customers", "customer_id"),),
        checks=('"priority" BETWEEN 1 AND 5',),
        searchable=("order_id", "status", "notes"),
        filterable=("customer_id", "status", "priority", "order_date", "due_date"),
    ),
    "customer_order_lines": TableSpec(
        name="customer_order_lines",
        primary_key="order_line_id",
        columns=(
            _text("order_line_id"),
            _text("order_id"),
            _integer("line_no"),
            _text("product_id"),
            _integer("quantity_ordered"),
            _text("line_due_date"),
            _text(
                "status",
                enum=(
                    "open",
                    "partially_allocated",
                    "allocated",
                    "in_production",
                    "ready",
                    "dispatched",
                    "cancelled",
                ),
            ),
            _text("notes", nullable=True),
            _text("created_at"),
            _text("updated_at"),
        ),
        uniques=(("order_id", "line_no"),),
        foreign_keys=(
            ("order_id", "customer_orders", "order_id"),
            ("product_id", "products", "product_id"),
        ),
        checks=('"quantity_ordered" > 0',),
        searchable=("order_line_id", "status", "notes"),
        filterable=("order_id", "product_id", "status", "line_due_date"),
    ),
    "products": TableSpec(
        name="products",
        primary_key="product_id",
        columns=(
            _text("product_id"),
            _text("product_code"),
            _text("product_name"),
            _text("description", nullable=True),
            _text("unit_of_measure"),
            _text("status", enum=("active", "inactive")),
            _text("created_at"),
            _text("updated_at"),
        ),
        uniques=(("product_code",),),
        searchable=(
            "product_id",
            "product_code",
            "product_name",
            "description",
            "unit_of_measure",
            "status",
        ),
        filterable=("status", "unit_of_measure"),
    ),
    "bom_items": TableSpec(
        name="bom_items",
        primary_key="bom_item_id",
        columns=(
            _text("bom_item_id"),
            _text("product_id"),
            _text("material_id"),
            _real("quantity_per_unit"),
            _real("scrap_percent"),
            _text("notes", nullable=True),
        ),
        uniques=(("product_id", "material_id"),),
        foreign_keys=(
            ("product_id", "products", "product_id"),
            ("material_id", "raw_materials", "material_id"),
        ),
        checks=(
            '"quantity_per_unit" > 0',
            '"scrap_percent" BETWEEN 0 AND 100',
        ),
        searchable=("bom_item_id", "notes"),
        filterable=("product_id", "material_id"),
    ),
    "raw_materials": TableSpec(
        name="raw_materials",
        primary_key="material_id",
        columns=(
            _text("material_id"),
            _text("material_code"),
            _text("material_name"),
            _text("specification", nullable=True),
            _text("unit_of_measure"),
            _text("status", enum=("active", "inactive")),
            _text("created_at"),
            _text("updated_at"),
        ),
        uniques=(("material_code",),),
        searchable=(
            "material_id",
            "material_code",
            "material_name",
            "specification",
            "unit_of_measure",
            "status",
        ),
        filterable=("status", "unit_of_measure"),
    ),
    "raw_material_inventory": TableSpec(
        name="raw_material_inventory",
        primary_key="inventory_id",
        columns=(
            _text("inventory_id"),
            _text("material_id"),
            _text("location"),
            _real("on_hand_qty"),
            _real("reserved_qty"),
            _real("reorder_level"),
            _text("last_counted_at"),
            _text("updated_at"),
        ),
        uniques=(("material_id", "location"),),
        foreign_keys=(("material_id", "raw_materials", "material_id"),),
        checks=(
            '"on_hand_qty" >= 0',
            '"reserved_qty" >= 0',
            '"reserved_qty" <= "on_hand_qty"',
            '"reorder_level" >= 0',
        ),
        searchable=("inventory_id", "location"),
        filterable=("material_id", "location"),
    ),
    "finished_goods_inventory": TableSpec(
        name="finished_goods_inventory",
        primary_key="inventory_id",
        columns=(
            _text("inventory_id"),
            _text("product_id"),
            _text("location"),
            _integer("on_hand_qty"),
            _integer("reserved_qty"),
            _text("stock_status", enum=("available", "hold", "quarantine")),
            _text("last_counted_at"),
            _text("updated_at"),
        ),
        uniques=(("product_id", "location"),),
        foreign_keys=(("product_id", "products", "product_id"),),
        checks=(
            '"on_hand_qty" >= 0',
            '"reserved_qty" >= 0',
            '"reserved_qty" <= "on_hand_qty"',
        ),
        searchable=("inventory_id", "location", "stock_status"),
        filterable=("product_id", "location", "stock_status"),
    ),
    "finished_goods_allocations": TableSpec(
        name="finished_goods_allocations",
        primary_key="allocation_id",
        columns=(
            _text("allocation_id"),
            _text("order_line_id"),
            _text("inventory_id"),
            _integer("quantity_allocated"),
            _text("status", enum=("allocated", "released", "cancelled")),
            _text("allocated_at"),
            _text("released_at", nullable=True),
            _text("notes", nullable=True),
        ),
        foreign_keys=(
            ("order_line_id", "customer_order_lines", "order_line_id"),
            ("inventory_id", "finished_goods_inventory", "inventory_id"),
        ),
        checks=('"quantity_allocated" > 0',),
        searchable=("allocation_id", "status", "notes"),
        filterable=("order_line_id", "inventory_id", "status"),
    ),
    "work_centres": TableSpec(
        name="work_centres",
        primary_key="work_centre_id",
        columns=(
            _text("work_centre_id"),
            _text("work_centre_code"),
            _text("work_centre_name"),
            _text("work_centre_type", enum=("cnc", "assembly")),
            _text("status", enum=("active", "inactive")),
            _text("description", nullable=True),
            _text("created_at"),
            _text("updated_at"),
        ),
        uniques=(("work_centre_code",),),
        searchable=(
            "work_centre_id",
            "work_centre_code",
            "work_centre_name",
            "work_centre_type",
            "status",
            "description",
        ),
        filterable=("work_centre_type", "status"),
    ),
    "machines": TableSpec(
        name="machines",
        primary_key="machine_id",
        columns=(
            _text("machine_id"),
            _text("machine_code"),
            _text("machine_name"),
            _text("work_centre_id"),
            _text("machine_type", enum=("cnc", "assembly")),
            _text("status", enum=("active", "maintenance", "retired")),
            _text("notes", nullable=True),
            _text("created_at"),
            _text("updated_at"),
        ),
        uniques=(("machine_code",),),
        foreign_keys=(("work_centre_id", "work_centres", "work_centre_id"),),
        searchable=(
            "machine_id",
            "machine_code",
            "machine_name",
            "machine_type",
            "status",
            "notes",
        ),
        filterable=("work_centre_id", "machine_type", "status"),
    ),
    "machine_capacity": TableSpec(
        name="machine_capacity",
        primary_key="capacity_id",
        columns=(
            _text("capacity_id"),
            _text("machine_id"),
            _text("capacity_date"),
            _text("shift_code", enum=("A", "B", "C")),
            _integer("available_minutes"),
            _integer("planned_downtime_minutes"),
            _text("status", enum=("available", "maintenance", "unavailable")),
            _text("notes", nullable=True),
            _text("updated_at"),
        ),
        uniques=(("machine_id", "capacity_date", "shift_code"),),
        foreign_keys=(("machine_id", "machines", "machine_id"),),
        checks=(
            '"available_minutes" >= 0',
            '"planned_downtime_minutes" >= 0',
            "(\"status\" = 'available' OR \"available_minutes\" = 0)",
        ),
        searchable=("capacity_id", "shift_code", "status", "notes"),
        filterable=("machine_id", "capacity_date", "shift_code", "status"),
    ),
    "production_operations": TableSpec(
        name="production_operations",
        primary_key="operation_id",
        columns=(
            _text("operation_id"),
            _text("product_id"),
            _integer("sequence_no"),
            _text("operation_name"),
            _text("work_centre_id"),
            _real("run_time_minutes_per_unit"),
            _integer("setup_minutes"),
            _text("notes", nullable=True),
        ),
        uniques=(("product_id", "sequence_no"),),
        foreign_keys=(
            ("product_id", "products", "product_id"),
            ("work_centre_id", "work_centres", "work_centre_id"),
        ),
        checks=(
            '"sequence_no" > 0',
            '"run_time_minutes_per_unit" > 0',
            '"setup_minutes" >= 0',
        ),
        searchable=("operation_id", "operation_name", "notes"),
        filterable=("product_id", "work_centre_id", "sequence_no"),
    ),
    "production_plans": TableSpec(
        name="production_plans",
        primary_key="plan_id",
        columns=(
            _text("plan_id"),
            _text("plan_date"),
            _integer("version_no"),
            _text(
                "status",
                enum=(
                    "draft",
                    "pending_approval",
                    "approved",
                    "rejected",
                    "changes_requested",
                    "released",
                    "superseded",
                    "cancelled",
                ),
            ),
            _text("generated_by", enum=("agent", "human")),
            _text("created_at"),
            _text("submitted_at", nullable=True),
            _text("released_at", nullable=True),
            _text("released_by_approver_id", nullable=True),
            _text("supersedes_plan_id", nullable=True),
            _text("summary", nullable=True),
        ),
        uniques=(("plan_date", "version_no"),),
        foreign_keys=(
            ("released_by_approver_id", "approvers", "approver_id"),
            ("supersedes_plan_id", "production_plans", "plan_id"),
        ),
        checks=('"version_no" > 0',),
        searchable=("plan_id", "status", "generated_by", "summary"),
        filterable=("plan_date", "status", "generated_by", "version_no"),
    ),
    "production_plan_items": TableSpec(
        name="production_plan_items",
        primary_key="plan_item_id",
        columns=(
            _text("plan_item_id"),
            _text("plan_id"),
            _text("order_line_id"),
            _text("product_id"),
            _text("operation_id"),
            _text("machine_id"),
            _integer("sequence_no"),
            _integer("quantity_planned"),
            _text("planned_start"),
            _text("planned_end"),
            _integer("planned_minutes"),
            _text(
                "status",
                enum=(
                    "planned",
                    "scheduled",
                    "in_progress",
                    "completed",
                    "blocked",
                    "cancelled",
                ),
            ),
            _text("constraint_note", nullable=True),
        ),
        uniques=(("plan_id", "sequence_no"),),
        foreign_keys=(
            ("plan_id", "production_plans", "plan_id"),
            ("order_line_id", "customer_order_lines", "order_line_id"),
            ("product_id", "products", "product_id"),
            ("operation_id", "production_operations", "operation_id"),
            ("machine_id", "machines", "machine_id"),
        ),
        checks=(
            '"sequence_no" > 0',
            '"quantity_planned" > 0',
            '"planned_minutes" > 0',
            '"planned_end" > "planned_start"',
        ),
        searchable=("plan_item_id", "status", "constraint_note"),
        filterable=(
            "plan_id",
            "order_line_id",
            "product_id",
            "operation_id",
            "machine_id",
            "status",
        ),
    ),
    "production_plan_materials": TableSpec(
        name="production_plan_materials",
        primary_key="plan_material_id",
        columns=(
            _text("plan_material_id"),
            _text("plan_item_id"),
            _text("material_id"),
            _real("required_qty"),
            _real("available_qty_at_plan"),
            _real("shortage_qty"),
            _text(
                "allocation_status",
                enum=("allocated", "shortage", "pending", "not_required"),
            ),
            _text("explanation", nullable=True),
        ),
        uniques=(("plan_item_id", "material_id"),),
        foreign_keys=(
            ("plan_item_id", "production_plan_items", "plan_item_id"),
            ("material_id", "raw_materials", "material_id"),
        ),
        checks=(
            '"required_qty" > 0',
            '"available_qty_at_plan" >= 0',
            '"shortage_qty" >= 0',
            '"shortage_qty" <= "required_qty"',
        ),
        searchable=("plan_material_id", "allocation_status", "explanation"),
        filterable=("plan_item_id", "material_id", "allocation_status"),
    ),
    "dispatch_plans": TableSpec(
        name="dispatch_plans",
        primary_key="dispatch_plan_id",
        columns=(
            _text("dispatch_plan_id"),
            _text("dispatch_date"),
            _integer("version_no"),
            _text(
                "status",
                enum=(
                    "draft",
                    "pending_approval",
                    "approved",
                    "rejected",
                    "changes_requested",
                    "released",
                    "superseded",
                    "cancelled",
                ),
            ),
            _text("route_name", nullable=True),
            _text("generated_by", enum=("agent", "human")),
            _text("created_at"),
            _text("submitted_at", nullable=True),
            _text("released_at", nullable=True),
            _text("released_by_approver_id", nullable=True),
            _text("supersedes_dispatch_plan_id", nullable=True),
            _text("summary", nullable=True),
        ),
        uniques=(("dispatch_date", "version_no"),),
        foreign_keys=(
            ("released_by_approver_id", "approvers", "approver_id"),
            ("supersedes_dispatch_plan_id", "dispatch_plans", "dispatch_plan_id"),
        ),
        checks=('"version_no" > 0',),
        searchable=("dispatch_plan_id", "status", "route_name", "generated_by", "summary"),
        filterable=("dispatch_date", "status", "generated_by", "version_no"),
    ),
    "dispatch_plan_items": TableSpec(
        name="dispatch_plan_items",
        primary_key="dispatch_item_id",
        columns=(
            _text("dispatch_item_id"),
            _text("dispatch_plan_id"),
            _text("order_line_id"),
            _text("product_id"),
            _integer("quantity_planned"),
            _text("source", enum=("finished_goods", "production", "mixed")),
            _text("production_plan_item_id", nullable=True),
            _text("ready_at"),
            _text("status", enum=("planned", "ready", "dispatched", "delayed", "cancelled")),
            _text("notes", nullable=True),
        ),
        uniques=(("dispatch_plan_id", "order_line_id"),),
        foreign_keys=(
            ("dispatch_plan_id", "dispatch_plans", "dispatch_plan_id"),
            ("order_line_id", "customer_order_lines", "order_line_id"),
            ("product_id", "products", "product_id"),
            ("production_plan_item_id", "production_plan_items", "plan_item_id"),
        ),
        checks=('"quantity_planned" > 0',),
        searchable=("dispatch_item_id", "source", "status", "notes"),
        filterable=(
            "dispatch_plan_id",
            "order_line_id",
            "product_id",
            "production_plan_item_id",
            "source",
            "status",
        ),
    ),
    "approvers": TableSpec(
        name="approvers",
        primary_key="approver_id",
        columns=(
            _text("approver_id"),
            _text("full_name"),
            _text(
                "role",
                enum=("production_planner", "operations_manager", "business_owner"),
            ),
            _text("email", nullable=True),
            _integer("is_active"),
            _text("created_at"),
        ),
        checks=('"is_active" IN (0, 1)',),
        searchable=("approver_id", "full_name", "role", "email"),
        filterable=("role", "is_active"),
    ),
    "approvals": TableSpec(
        name="approvals",
        primary_key="approval_id",
        columns=(
            _text("approval_id"),
            _text("plan_type", enum=("production", "dispatch")),
            _text("production_plan_id", nullable=True),
            _text("dispatch_plan_id", nullable=True),
            _integer("plan_version"),
            _text("approver_id"),
            _text("decision", enum=("approved", "rejected", "changes_requested")),
            _text("decision_at"),
            _text("comments", nullable=True),
        ),
        uniques=(("production_plan_id",), ("dispatch_plan_id",)),
        foreign_keys=(
            ("production_plan_id", "production_plans", "plan_id"),
            ("dispatch_plan_id", "dispatch_plans", "dispatch_plan_id"),
            ("approver_id", "approvers", "approver_id"),
        ),
        checks=(
            '"plan_version" > 0',
            "("
            "(\"plan_type\" = 'production' AND \"production_plan_id\" IS NOT NULL "
            "AND \"dispatch_plan_id\" IS NULL) OR "
            "(\"plan_type\" = 'dispatch' AND \"dispatch_plan_id\" IS NOT NULL "
            "AND \"production_plan_id\" IS NULL)"
            ")",
        ),
        searchable=("approval_id", "plan_type", "decision", "comments"),
        filterable=(
            "plan_type",
            "production_plan_id",
            "dispatch_plan_id",
            "approver_id",
            "decision",
            "plan_version",
        ),
    ),
}

TABLE_ORDER: tuple[str, ...] = tuple(TABLE_SCHEMA.keys())


def _validate_schema_metadata() -> None:
    """Fail fast if the explicit allowlist is internally inconsistent."""
    for table_name, spec in TABLE_SCHEMA.items():
        if table_name != spec.name:
            raise RuntimeError(f"Schema key/name mismatch for {table_name!r}")
        columns = set(spec.column_names)
        if len(columns) != len(spec.columns):
            raise RuntimeError(f"Duplicate column in table {table_name!r}")
        if spec.primary_key not in columns:
            raise RuntimeError(f"Primary key missing from table {table_name!r}")
        primary = spec.column(spec.primary_key)
        if primary is None or primary.nullable or primary.type != "TEXT":
            raise RuntimeError(f"Primary key must be a non-null TEXT column: {table_name!r}")
        for group_name, group in (("searchable", spec.searchable), ("filterable", spec.filterable)):
            if not group:
                raise RuntimeError(f"Empty {group_name} allowlist for table {table_name!r}")
            unknown = [column for column in group if column not in columns]
            if unknown:
                raise RuntimeError(
                    f"Unknown {group_name} column(s) for table {table_name!r}: {unknown}"
                )
            if len(set(group)) != len(group):
                raise RuntimeError(f"Duplicate {group_name} column in table {table_name!r}")
        for unique in spec.uniques:
            if not unique or any(column not in columns for column in unique):
                raise RuntimeError(f"Invalid UNIQUE constraint for table {table_name!r}")
        for child_column, parent_table, parent_column in spec.foreign_keys:
            if child_column not in columns:
                raise RuntimeError(f"Unknown foreign-key column for table {table_name!r}")
            parent = TABLE_SCHEMA.get(parent_table)
            if parent is None or parent_column not in parent.column_names:
                raise RuntimeError(f"Invalid foreign-key target for table {table_name!r}")


_validate_schema_metadata()


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Return the configured SQLite path.

    Precedence: explicit ``db_path`` argument, ``SMB19_DB_PATH`` environment
    variable, then the repository-local default ``data/smb19.db``.
    """
    if db_path is not None:
        if isinstance(db_path, str) and not db_path.strip():
            raise ValueError("db_path must not be empty")
        if not isinstance(db_path, (str, Path)):
            raise ValueError("db_path must be a path or string")
        return Path(db_path).expanduser()
    env_path = os.getenv(DB_PATH_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_DB_PATH


def quote_identifier(identifier: str) -> str:
    """Quote a trusted, validated SQLite identifier.

    User-supplied table and column names are validated against the explicit
    schema allowlists before reaching this helper. Values are always bound as
    parameters.
    """
    if not isinstance(identifier, str) or not _IDENTIFIER_RE.match(identifier):
        raise ValueError("Unsafe SQL identifier")
    return f'"{identifier}"'


def _sql_literal(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a supported schema literal")
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    raise ValueError("Unsupported schema literal type")


def _build_create_table_sql(spec: TableSpec) -> str:
    definitions: list[str] = []
    for column in spec.columns:
        parts = [quote_identifier(column.name), column.type]
        if not column.nullable:
            parts.append("NOT NULL")
        if column.name == spec.primary_key:
            parts.append("PRIMARY KEY")
        if column.enum:
            values = ", ".join(_sql_literal(value) for value in column.enum)
            parts.append(f"CHECK ({quote_identifier(column.name)} IN ({values}))")
        definitions.append("    " + " ".join(parts))

    for unique in spec.uniques:
        columns = ", ".join(quote_identifier(name) for name in unique)
        definitions.append(f"    UNIQUE ({columns})")

    for child_column, parent_table, parent_column in spec.foreign_keys:
        definitions.append(
            f"    FOREIGN KEY ({quote_identifier(child_column)}) "
            f"REFERENCES {quote_identifier(parent_table)} ({quote_identifier(parent_column)}) "
            "ON DELETE RESTRICT"
        )

    for expression in spec.checks:
        definitions.append(f"    CHECK ({expression})")

    body = ",\n".join(definitions)
    return f"CREATE TABLE {quote_identifier(spec.name)} (\n{body}\n)"


def create_schema(connection: sqlite3.Connection) -> None:
    """Create all 20 SMB-19 tables and constraints on ``connection``.

    This helper does not commit or enable ``PRAGMA foreign_keys``; callers own
    the transaction and connection settings. It is used by the initializer and
    tests, not by the read-only lookup/search tools.
    """
    for spec in TABLE_SCHEMA.values():
        connection.execute(_build_create_table_sql(spec))


def connect_readonly(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open the local SQLite database in read-only mode.

    Raises ``DatabaseNotFoundError`` if the file is absent and
    ``sqlite3.Error`` / ``DatabaseError`` if it cannot be opened or is not a
    valid SQLite database.
    """
    path = resolve_db_path(db_path)
    if not path.is_file():
        raise DatabaseNotFoundError("SQLite database file does not exist")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
    except Exception:
        connection.close()
        raise
    return connection


def table_exists(connection: sqlite3.Connection, table: str) -> bool:
    """Return whether ``table`` exists in the connected database."""
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
        (table,),
    ).fetchone()
    return row is not None


def _convert_csv_value(
    column: ColumnSpec,
    raw_value: str,
    table_name: str,
    line_number: int,
) -> Any:
    if raw_value == "":
        if column.nullable:
            return None
        raise DatabaseInitializationError(
            f"Missing required value for {table_name}.{column.name} at CSV line {line_number}."
        )
    if column.type == "TEXT":
        return raw_value
    if column.type == "INTEGER":
        try:
            return int(raw_value)
        except ValueError as exc:
            raise DatabaseInitializationError(
                f"Invalid integer for {table_name}.{column.name} at CSV line {line_number}."
            ) from exc
    if column.type == "REAL":
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise DatabaseInitializationError(
                f"Invalid real number for {table_name}.{column.name} at CSV line {line_number}."
            ) from exc
        if not math.isfinite(value):
            raise DatabaseInitializationError(
                f"Non-finite number for {table_name}.{column.name} at CSV line {line_number}."
            )
        return value
    raise DatabaseInitializationError(f"Unsupported column type for {table_name}.{column.name}.")


def _read_csv_rows(csv_path: Path, spec: TableSpec) -> list[tuple[Any, ...]]:
    if not csv_path.is_file():
        raise DatabaseInitializationError(
            f"Missing CSV file for table '{spec.name}': {csv_path.name}"
        )
    expected_header = list(spec.column_names)
    rows: list[tuple[Any, ...]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DatabaseInitializationError(
                f"CSV file for table '{spec.name}' is empty."
            ) from exc
        if header != expected_header:
            raise DatabaseInitializationError(
                f"CSV header mismatch for table '{spec.name}'."
            )
        for line_number, raw_row in enumerate(reader, start=2):
            if len(raw_row) != len(spec.columns):
                raise DatabaseInitializationError(
                    f"CSV row width mismatch for table '{spec.name}' at line {line_number}."
                )
            rows.append(
                tuple(
                    _convert_csv_value(column, raw_value, spec.name, line_number)
                    for column, raw_value in zip(spec.columns, raw_row)
                )
            )
    return rows


def _load_manifest_counts(data_dir: Path) -> dict[str, int] | None:
    manifest_path = data_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatabaseInitializationError(
            f"Could not read {MANIFEST_FILENAME} for row-count verification."
        ) from exc
    record_counts = manifest.get("record_counts") if isinstance(manifest, dict) else None
    if record_counts is None:
        return None
    if not isinstance(record_counts, dict):
        raise DatabaseInitializationError(
            f"{MANIFEST_FILENAME} record_counts is not an object."
        )
    try:
        return {str(table): int(count) for table, count in record_counts.items()}
    except (TypeError, ValueError) as exc:
        raise DatabaseInitializationError(
            f"{MANIFEST_FILENAME} record_counts contains a non-integer value."
        ) from exc


def _populate_database(temp_path: Path, data_dir: Path) -> dict[str, int]:
    connection = sqlite3.connect(temp_path, isolation_level=None)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN")
        try:
            # The schema order is not a strict parent-before-child order for
            # production_plans/dispatch_plans -> approvers (approvers is table
            # 19). Defer FK enforcement to COMMIT so every table is loaded
            # before references are verified; foreign_key_check below is an
            # additional explicit guard.
            connection.execute("PRAGMA defer_foreign_keys = ON")
            create_schema(connection)
            counts: dict[str, int] = {}
            for table_name, spec in TABLE_SCHEMA.items():
                rows = _read_csv_rows(data_dir / f"{table_name}.csv", spec)
                counts[table_name] = len(rows)
                if rows:
                    columns_sql = ", ".join(quote_identifier(name) for name in spec.column_names)
                    placeholders = ", ".join("?" for _ in spec.columns)
                    insert_sql = (
                        f"INSERT INTO {quote_identifier(table_name)} "
                        f"({columns_sql}) VALUES ({placeholders})"
                    )
                    try:
                        connection.executemany(insert_sql, rows)
                    except sqlite3.IntegrityError as exc:
                        raise DatabaseInitializationError(
                            f"Constraint check failed while loading table '{table_name}'."
                        ) from exc
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise DatabaseInitializationError(
                    f"Foreign-key check failed for {len(violations)} row(s)."
                )
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise DatabaseInitializationError("SQLite integrity check failed.")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()

    manifest_counts = _load_manifest_counts(data_dir)
    if manifest_counts is not None and manifest_counts != counts:
        raise DatabaseInitializationError(
            f"Loaded row counts do not match {MANIFEST_FILENAME} record_counts."
        )
    return counts


def initialize_database(
    db_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, int]:
    """Build the local SQLite database from the 20 synthetic CSV tables.

    The CSV files are opened read-only and never modified. The database is
    built in a temporary file and atomically moved into place only after all
    tables load, constraints pass and (when present) the manifest row counts
    match. Existing databases are refused unless ``overwrite=True``.
    """
    target = resolve_db_path(db_path)
    source_dir = Path(data_dir).expanduser() if data_dir is not None else DEFAULT_DATA_DIR
    if target.exists() and not overwrite:
        raise DatabaseExistsError(
            "Database already exists. Pass overwrite=True (or --force) to rebuild it."
        )
    if not source_dir.is_dir():
        raise DatabaseInitializationError("Synthetic data directory was not found.")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".smb19-db-", dir=target.parent) as temp_dir:
            temp_path = Path(temp_dir) / "build.db"
            counts = _populate_database(temp_path, source_dir)
            os.replace(temp_path, target)
    except DatabaseInitializationError:
        raise
    except (OSError, sqlite3.Error, ValueError, csv.Error) as exc:
        raise DatabaseInitializationError(
            "Could not build the SQLite database from the synthetic CSV files."
        ) from exc
    return counts
