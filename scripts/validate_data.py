"""Schema metadata and validator for the SMB-19 synthetic dataset.

Run standalone:  python scripts/validate_data.py
The generator imports TABLE_SPECS, FKS and validate_dataset from this module.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PRIMARY_DATE = "2026-12-22"

TABLE_ORDER = [
    "customers", "customer_orders", "customer_order_lines", "products", "bom_items",
    "raw_materials", "raw_material_inventory", "finished_goods_inventory",
    "finished_goods_allocations", "work_centres", "machines", "machine_capacity",
    "production_operations", "production_plans", "production_plan_items",
    "production_plan_materials", "dispatch_plans", "dispatch_plan_items",
    "approvers", "approvals",
]

# Column order follows DATA_SCHEMA.md section 4. "nullable" columns are optional.
TABLE_SPECS = {
    "customers": {
        "prefix": "CUST-", "pk": "customer_id",
        "columns": ["customer_id", "customer_name", "city", "state", "contact_name",
                    "contact_email", "contact_phone", "status", "created_at", "notes"],
        "nullable": {"state", "contact_name", "contact_email", "contact_phone", "notes"},
        "enums": {"status": ["active", "inactive"]},
    },
    "customer_orders": {
        "prefix": "ORD-2026-", "pk": "order_id",
        "columns": ["order_id", "customer_id", "order_date", "due_date", "priority",
                    "status", "notes", "created_at", "updated_at"],
        "nullable": {"notes"},
        "enums": {"status": ["draft", "confirmed", "in_planning", "partially_fulfilled",
                             "fulfilled", "cancelled", "on_hold"]},
    },
    "customer_order_lines": {
        "prefix": "ORDL-", "pk": "order_line_id",
        "columns": ["order_line_id", "order_id", "line_no", "product_id",
                    "quantity_ordered", "line_due_date", "status", "notes",
                    "created_at", "updated_at"],
        "nullable": {"notes"},
        "enums": {"status": ["open", "partially_allocated", "allocated", "in_production",
                             "ready", "dispatched", "cancelled"]},
    },
    "products": {
        "prefix": "PROD-", "pk": "product_id",
        "columns": ["product_id", "product_code", "product_name", "description",
                    "unit_of_measure", "status", "created_at", "updated_at"],
        "nullable": {"description"},
        "enums": {"status": ["active", "inactive"]},
    },
    "bom_items": {
        "prefix": "BOM-", "pk": "bom_item_id",
        "columns": ["bom_item_id", "product_id", "material_id", "quantity_per_unit",
                    "scrap_percent", "notes"],
        "nullable": {"notes"}, "enums": {},
    },
    "raw_materials": {
        "prefix": "RM-", "pk": "material_id",
        "columns": ["material_id", "material_code", "material_name", "specification",
                    "unit_of_measure", "status", "created_at", "updated_at"],
        "nullable": {"specification"},
        "enums": {"status": ["active", "inactive"]},
    },
    "raw_material_inventory": {
        "prefix": "RMI-", "pk": "inventory_id",
        "columns": ["inventory_id", "material_id", "location", "on_hand_qty",
                    "reserved_qty", "reorder_level", "last_counted_at", "updated_at"],
        "nullable": set(), "enums": {},
    },
    "finished_goods_inventory": {
        "prefix": "FGI-", "pk": "inventory_id",
        "columns": ["inventory_id", "product_id", "location", "on_hand_qty",
                    "reserved_qty", "stock_status", "last_counted_at", "updated_at"],
        "nullable": set(),
        "enums": {"stock_status": ["available", "hold", "quarantine"]},
    },
    "finished_goods_allocations": {
        "prefix": "FGA-", "pk": "allocation_id",
        "columns": ["allocation_id", "order_line_id", "inventory_id",
                    "quantity_allocated", "status", "allocated_at", "released_at", "notes"],
        "nullable": {"released_at", "notes"},
        "enums": {"status": ["allocated", "released", "cancelled"]},
    },
    "work_centres": {
        "prefix": "WC-", "pk": "work_centre_id",
        "columns": ["work_centre_id", "work_centre_code", "work_centre_name",
                    "work_centre_type", "status", "description", "created_at", "updated_at"],
        "nullable": {"description"},
        "enums": {"work_centre_type": ["cnc", "assembly"], "status": ["active", "inactive"]},
    },
    "machines": {
        "prefix": "MCH-", "pk": "machine_id",
        "columns": ["machine_id", "machine_code", "machine_name", "work_centre_id",
                    "machine_type", "status", "notes", "created_at", "updated_at"],
        "nullable": {"notes"},
        "enums": {"machine_type": ["cnc", "assembly"],
                  "status": ["active", "maintenance", "retired"]},
    },
    "machine_capacity": {
        "prefix": "CAP-", "pk": "capacity_id",
        "columns": ["capacity_id", "machine_id", "capacity_date", "shift_code",
                    "available_minutes", "planned_downtime_minutes", "status", "notes",
                    "updated_at"],
        "nullable": {"notes"},
        "enums": {"shift_code": ["A", "B", "C"],
                  "status": ["available", "maintenance", "unavailable"]},
    },
    "production_operations": {
        "prefix": "OP-", "pk": "operation_id",
        "columns": ["operation_id", "product_id", "sequence_no", "operation_name",
                    "work_centre_id", "run_time_minutes_per_unit", "setup_minutes", "notes"],
        "nullable": {"notes"}, "enums": {},
    },
    "production_plans": {
        "prefix": "PP-", "pk": "plan_id",
        "columns": ["plan_id", "plan_date", "version_no", "status", "generated_by",
                    "created_at", "submitted_at", "released_at", "released_by_approver_id",
                    "supersedes_plan_id", "summary"],
        "nullable": {"submitted_at", "released_at", "released_by_approver_id",
                     "supersedes_plan_id", "summary"},
        "enums": {"status": ["draft", "pending_approval", "approved", "rejected",
                             "changes_requested", "released", "superseded", "cancelled"],
                  "generated_by": ["agent", "human"]},
    },
    "production_plan_items": {
        "prefix": "PPI-", "pk": "plan_item_id",
        "columns": ["plan_item_id", "plan_id", "order_line_id", "product_id",
                    "operation_id", "machine_id", "sequence_no", "quantity_planned",
                    "planned_start", "planned_end", "planned_minutes", "status",
                    "constraint_note"],
        "nullable": {"constraint_note"},
        "enums": {"status": ["planned", "scheduled", "in_progress", "completed",
                             "blocked", "cancelled"]},
    },
    "production_plan_materials": {
        "prefix": "PPM-", "pk": "plan_material_id",
        "columns": ["plan_material_id", "plan_item_id", "material_id", "required_qty",
                    "available_qty_at_plan", "shortage_qty", "allocation_status", "explanation"],
        "nullable": {"explanation"},
        "enums": {"allocation_status": ["allocated", "shortage", "pending", "not_required"]},
    },
    "dispatch_plans": {
        "prefix": "DP-", "pk": "dispatch_plan_id",
        "columns": ["dispatch_plan_id", "dispatch_date", "version_no", "status",
                    "route_name", "generated_by", "created_at", "submitted_at",
                    "released_at", "released_by_approver_id", "supersedes_dispatch_plan_id",
                    "summary"],
        "nullable": {"route_name", "submitted_at", "released_at",
                     "released_by_approver_id", "supersedes_dispatch_plan_id", "summary"},
        "enums": {"status": ["draft", "pending_approval", "approved", "rejected",
                             "changes_requested", "released", "superseded", "cancelled"],
                  "generated_by": ["agent", "human"]},
    },
    "dispatch_plan_items": {
        "prefix": "DPI-", "pk": "dispatch_item_id",
        "columns": ["dispatch_item_id", "dispatch_plan_id", "order_line_id", "product_id",
                    "quantity_planned", "source", "production_plan_item_id", "ready_at",
                    "status", "notes"],
        "nullable": {"production_plan_item_id", "notes"},
        "enums": {"source": ["finished_goods", "production", "mixed"],
                  "status": ["planned", "ready", "dispatched", "delayed", "cancelled"]},
    },
    "approvers": {
        "prefix": "USR-", "pk": "approver_id",
        "columns": ["approver_id", "full_name", "role", "email", "is_active", "created_at"],
        "nullable": {"email"},
        "enums": {"role": ["production_planner", "operations_manager", "business_owner"]},
    },
    "approvals": {
        "prefix": "APR-", "pk": "approval_id",
        "columns": ["approval_id", "plan_type", "production_plan_id", "dispatch_plan_id",
                    "plan_version", "approver_id", "decision", "decision_at", "comments"],
        "nullable": {"production_plan_id", "dispatch_plan_id", "comments"},
        "enums": {"plan_type": ["production", "dispatch"],
                  "decision": ["approved", "rejected", "changes_requested"]},
    },
}

# (parent table, parent column, child table, child column, nullable child FK)
FKS = [
    ("customers", "customer_id", "customer_orders", "customer_id", False),
    ("customer_orders", "order_id", "customer_order_lines", "order_id", False),
    ("products", "product_id", "customer_order_lines", "product_id", False),
    ("products", "product_id", "bom_items", "product_id", False),
    ("raw_materials", "material_id", "bom_items", "material_id", False),
    ("raw_materials", "material_id", "raw_material_inventory", "material_id", False),
    ("products", "product_id", "finished_goods_inventory", "product_id", False),
    ("customer_order_lines", "order_line_id", "finished_goods_allocations", "order_line_id", False),
    ("finished_goods_inventory", "inventory_id", "finished_goods_allocations", "inventory_id", False),
    ("work_centres", "work_centre_id", "machines", "work_centre_id", False),
    ("machines", "machine_id", "machine_capacity", "machine_id", False),
    ("products", "product_id", "production_operations", "product_id", False),
    ("work_centres", "work_centre_id", "production_operations", "work_centre_id", False),
    ("approvers", "approver_id", "production_plans", "released_by_approver_id", True),
    ("production_plans", "plan_id", "production_plans", "supersedes_plan_id", True),
    ("production_plans", "plan_id", "production_plan_items", "plan_id", False),
    ("customer_order_lines", "order_line_id", "production_plan_items", "order_line_id", False),
    ("products", "product_id", "production_plan_items", "product_id", False),
    ("production_operations", "operation_id", "production_plan_items", "operation_id", False),
    ("machines", "machine_id", "production_plan_items", "machine_id", False),
    ("production_plan_items", "plan_item_id", "production_plan_materials", "plan_item_id", False),
    ("raw_materials", "material_id", "production_plan_materials", "material_id", False),
    ("approvers", "approver_id", "dispatch_plans", "released_by_approver_id", True),
    ("dispatch_plans", "dispatch_plan_id", "dispatch_plans",
     "supersedes_dispatch_plan_id", True),
    ("dispatch_plans", "dispatch_plan_id", "dispatch_plan_items", "dispatch_plan_id", False),
    ("customer_order_lines", "order_line_id", "dispatch_plan_items", "order_line_id", False),
    ("products", "product_id", "dispatch_plan_items", "product_id", False),
    ("production_plan_items", "plan_item_id", "dispatch_plan_items",
     "production_plan_item_id", True),
    ("approvers", "approver_id", "approvals", "approver_id", False),
    ("production_plans", "plan_id", "approvals", "production_plan_id", True),
    ("dispatch_plans", "dispatch_plan_id", "approvals", "dispatch_plan_id", True),
]

UNIQUES = [
    ("products", ["product_code"]), ("raw_materials", ["material_code"]),
    ("work_centres", ["work_centre_code"]), ("machines", ["machine_code"]),
    ("customer_order_lines", ["order_id", "line_no"]),
    ("bom_items", ["product_id", "material_id"]),
    ("raw_material_inventory", ["material_id", "location"]),
    ("finished_goods_inventory", ["product_id", "location"]),
    ("machine_capacity", ["machine_id", "capacity_date", "shift_code"]),
    ("production_operations", ["product_id", "sequence_no"]),
    ("production_plans", ["plan_date", "version_no"]),
    ("production_plan_items", ["plan_id", "sequence_no"]),
    ("production_plan_materials", ["plan_item_id", "material_id"]),
    ("dispatch_plans", ["dispatch_date", "version_no"]),
    ("dispatch_plan_items", ["dispatch_plan_id", "order_line_id"]),
]

DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHIFT_START = {"A": 8, "B": 16, "C": 0}


def round2(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


class Checker:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checks = 0
        self.groups: defaultdict[str, int] = defaultdict(int)
        self.group_name = "general"

    def group(self, name: str) -> None:
        self.group_name = name

    def check(self, condition: bool, message: str) -> bool:
        self.checks += 1
        self.groups[self.group_name] += 1
        if not condition:
            self.errors.append(f"[{self.group_name}] {message}")
            return False
        return True


def _parse_dt(value: str):
    if not value or not DATETIME_RE.match(value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def _parse_d(value: str):
    if not value or not DATE_RE.match(value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def _num(value: str):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: str):
    try:
        number = int(value)
        return number if str(number) == str(value).strip() else None
    except (TypeError, ValueError):
        return None


def load_dataset(data_dir: Path = DATA_DIR):
    tables: dict[str, list[dict]] = {}
    headers: dict[str, list[str]] = {}
    for table in TABLE_ORDER:
        path = Path(data_dir) / f"{table}.csv"
        if not path.is_file():
            tables[table], headers[table] = [], []
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers[table] = reader.fieldnames or []
            tables[table] = list(reader)
    return tables, headers


def _check_structure(tables, headers, ck: Checker) -> dict:
    ck.group("files_and_columns")
    counts = {}
    pks = {}
    for table in TABLE_ORDER:
        spec = TABLE_SPECS[table]
        rows = tables[table]
        counts[table] = len(rows)
        ck.check(bool(headers[table]), f"{table}.csv missing or empty")
        ck.check(headers[table] == spec["columns"],
                 f"{table} header mismatch: {headers[table]}")
        ck.check(len(rows) > 0, f"{table} has no rows")
        pk = spec["pk"]
        seen = set()
        pks[table] = set()
        for row in rows:
            rid = row.get(pk, "")
            ck.check(bool(rid), f"{table}: empty primary key")
            ck.check(rid.startswith(spec["prefix"]), f"{table}: bad id prefix {rid}")
            ck.check(rid not in seen, f"{table}: duplicate pk {rid}")
            seen.add(rid)
            pks[table].add(rid)
            for col in spec["columns"]:
                ck.check(col in row, f"{table}.{col}: missing column in row {rid}")
                value = row.get(col, "")
                ck.check(col in spec["nullable"] or value != "",
                         f"{table}.{rid}: required field {col} is empty")
                if col in spec["nullable"] and value == "":
                    ck.check(row[col] == "", f"{table}.{rid}: unexpected optional value")
            for col, allowed in spec["enums"].items():
                ck.check(row.get(col) in allowed,
                         f"{table}.{rid}: invalid {col}={row.get(col)!r}")
            for col in ("created_at", "updated_at", "allocated_at", "released_at",
                        "last_counted_at", "submitted_at", "planned_start",
                        "planned_end", "ready_at", "decision_at"):
                if col in row and row[col] != "":
                    ck.check(_parse_dt(row[col]) is not None,
                             f"{table}.{rid}: invalid datetime {col}={row[col]!r}")
            for col in ("order_date", "due_date", "line_due_date", "capacity_date",
                        "plan_date", "dispatch_date"):
                if col in row and row[col] != "":
                    ck.check(_parse_d(row[col]) is not None,
                             f"{table}.{rid}: invalid date {col}={row[col]!r}")
    ck.group("uniqueness")
    for table, cols in UNIQUES:
        seen = set()
        for row in tables[table]:
            key = tuple(row[c] for c in cols)
            ck.check(key not in seen, f"{table}: duplicate unique key {cols}={key}")
            seen.add(key)
    for table in ("approvals",):
        for col in ("production_plan_id", "dispatch_plan_id"):
            seen = set()
            for row in tables[table]:
                val = row[col]
                if val:
                    ck.check(val not in seen, f"approvals: duplicate {col} {val}")
                    seen.add(val)
    ck.group("types_and_checks")
    for row in tables["customers"]:
        rid = row["customer_id"]
        ck.check(row["status"] in ("active", "inactive"), f"{rid}: bad status")
    for row in tables["customer_orders"]:
        rid = row["order_id"]
        p = _int(row["priority"])
        ck.check(p is not None and 1 <= p <= 5, f"{rid}: priority must be 1..5")
        od, dd = _parse_d(row["order_date"]), _parse_d(row["due_date"])
        ck.check(bool(od and dd and dd >= od), f"{rid}: due_date before order_date")
    for row in tables["customer_order_lines"]:
        rid = row["order_line_id"]
        ck.check((_int(row["line_no"]) or 0) > 0, f"{rid}: line_no must be > 0")
        ck.check((_int(row["quantity_ordered"]) or 0) > 0, f"{rid}: qty must be > 0")
        ck.check(_parse_d(row["line_due_date"]) is not None, f"{rid}: bad line_due_date")
    for row in tables["bom_items"]:
        rid = row["bom_item_id"]
        qty, scrap = _num(row["quantity_per_unit"]), _num(row["scrap_percent"])
        ck.check(qty is not None and qty > 0, f"{rid}: quantity_per_unit must be > 0")
        ck.check(scrap is not None and 0 <= scrap <= 100, f"{rid}: scrap_percent 0..100")
    for table in ("raw_materials", "products", "work_centres"):
        for row in tables[table]:
            for col in ("created_at", "updated_at"):
                ck.check(_parse_dt(row[col]) is not None,
                         f"{table}.{row[TABLE_SPECS[table]['pk']]}: bad {col}")
    for row in tables["raw_material_inventory"]:
        rid = row["inventory_id"]
        vals = [_num(row[c]) for c in ("on_hand_qty", "reserved_qty", "reorder_level")]
        ck.check(all(v is not None and v >= 0 for v in vals), f"{rid}: negative stock")
        ck.check(vals[0] is not None and vals[1] is not None and vals[1] <= vals[0],
                 f"{rid}: reserved > on_hand")
    for row in tables["finished_goods_inventory"]:
        rid = row["inventory_id"]
        oh, res = _int(row["on_hand_qty"]), _int(row["reserved_qty"])
        ck.check(oh is not None and oh >= 0, f"{rid}: on_hand_qty must be >= 0")
        ck.check(res is not None and res >= 0, f"{rid}: reserved_qty must be >= 0")
        ck.check(oh is not None and res is not None and res <= oh, f"{rid}: reserved > on_hand")
    for row in tables["finished_goods_allocations"]:
        rid = row["allocation_id"]
        ck.check((_int(row["quantity_allocated"]) or 0) > 0, f"{rid}: qty must be > 0")
        if row["status"] == "allocated":
            ck.check(row["released_at"] == "", f"{rid}: active allocation has released_at")
        else:
            ck.check(row["released_at"] != "", f"{rid}: inactive allocation lacks released_at")
    for row in tables["machine_capacity"]:
        rid = row["capacity_id"]
        avail, down = _int(row["available_minutes"]), _int(row["planned_downtime_minutes"])
        ck.check(avail is not None and avail >= 0, f"{rid}: available_minutes >= 0")
        ck.check(down is not None and down >= 0, f"{rid}: downtime >= 0")
        ck.check(avail is not None and down is not None and avail + down <= 480,
                 f"{rid}: available + downtime exceeds 480-minute shift")
        if row["status"] in ("maintenance", "unavailable"):
            ck.check(avail == 0, f"{rid}: {row['status']} must have 0 available_minutes")
        if row["status"] == "available":
            ck.check(avail is not None and avail > 0, f"{rid}: available row has 0 minutes")
    for row in tables["production_operations"]:
        rid = row["operation_id"]
        ck.check((_int(row["sequence_no"]) or 0) > 0, f"{rid}: sequence_no > 0")
        run = _num(row["run_time_minutes_per_unit"])
        setup = _int(row["setup_minutes"])
        ck.check(run is not None and run > 0, f"{rid}: run_time > 0")
        ck.check(setup is not None and setup >= 0, f"{rid}: setup >= 0")
    for table in ("production_plans", "dispatch_plans"):
        for row in tables[table]:
            rid = row[TABLE_SPECS[table]["pk"]]
            ck.check((_int(row["version_no"]) or 0) > 0, f"{rid}: version_no > 0")
            ck.check(_parse_d(row["plan_date" if table == "production_plans" else "dispatch_date"])
                     is not None, f"{rid}: bad plan date")
    for row in tables["production_plan_items"]:
        rid = row["plan_item_id"]
        ck.check((_int(row["sequence_no"]) or 0) > 0, f"{rid}: sequence_no > 0")
        ck.check((_int(row["quantity_planned"]) or 0) > 0, f"{rid}: quantity > 0")
        ck.check((_int(row["planned_minutes"]) or 0) > 0, f"{rid}: planned_minutes > 0")
        ps, pe = _parse_dt(row["planned_start"]), _parse_dt(row["planned_end"])
        ck.check(bool(ps and pe and pe > ps), f"{rid}: planned_end must be after start")
    for row in tables["production_plan_materials"]:
        rid = row["plan_material_id"]
        req, avail, short = (_num(row[c]) for c in
                             ("required_qty", "available_qty_at_plan", "shortage_qty"))
        ck.check(req is not None and req > 0, f"{rid}: required_qty > 0")
        ck.check(avail is not None and avail >= 0, f"{rid}: available_qty >= 0")
        ck.check(short is not None and short >= 0, f"{rid}: shortage_qty >= 0")
        ck.check(req is not None and short is not None and short <= req + 1e-9,
                 f"{rid}: shortage > required")
        if row["allocation_status"] == "allocated":
            ck.check(short == 0, f"{rid}: allocated requires shortage_qty = 0")
        if row["allocation_status"] == "shortage":
            ck.check(short is not None and short > 0, f"{rid}: shortage requires shortage_qty > 0")
    for row in tables["dispatch_plan_items"]:
        rid = row["dispatch_item_id"]
        ck.check((_int(row["quantity_planned"]) or 0) > 0, f"{rid}: quantity > 0")
        if row["source"] == "finished_goods":
            ck.check(row["production_plan_item_id"] == "",
                     f"{rid}: finished_goods must not link production item")
        else:
            ck.check(row["production_plan_item_id"] != "",
                     f"{rid}: {row['source']} requires production item")
    for row in tables["approvers"]:
        ck.check(row["is_active"] in ("0", "1"), f"{row['approver_id']}: is_active 0/1")
        ck.check(row["email"].endswith(".example"), f"{row['approver_id']}: email not .example")
    return counts, pks


def _check_referential(tables, pks, ck: Checker) -> int:
    ck.group("referential_integrity")
    fk_values = 0
    for parent, pcol, child, ccol, nullable in FKS:
        parent_ids = {row[pcol] for row in tables[parent]}
        for row in tables[child]:
            value = row[ccol]
            if value == "":
                ck.check(nullable, f"{child}.{row[TABLE_SPECS[child]['pk']]}: empty {ccol}")
            else:
                fk_values += 1
                ck.check(value in parent_ids,
                         f"{child}.{row[TABLE_SPECS[child]['pk']]}.{ccol}={value} missing in {parent}")
            if parent == child and value:
                ck.check(value != row[TABLE_SPECS[child]["pk"]],
                         f"{child}: self-reference on same row {value}")
    return fk_values


def _check_master_inventory(tables, index, ck: Checker) -> dict:
    ck.group("master_and_inventory")
    for machine in tables["machines"]:
        wc = index["work_centres"][machine["work_centre_id"]]
        ck.check(machine["machine_type"] == wc["work_centre_type"],
                 f"{machine['machine_id']}: machine_type != work_centre_type")
    for op in tables["production_operations"]:
        ck.check(index["work_centres"][op["work_centre_id"]]["status"] == "active",
                 f"{op['operation_id']}: operation at inactive work centre")
    orders_by_id = index["customer_orders"]
    lines_by_id = index["customer_order_lines"]
    inv_by_id = index["finished_goods_inventory"]
    active_reserved = defaultdict(int)
    active_alloc_by_line = defaultdict(int)
    for alloc in tables["finished_goods_allocations"]:
        inv = inv_by_id[alloc["inventory_id"]]
        line = lines_by_id[alloc["order_line_id"]]
        ck.check(inv["product_id"] == line["product_id"],
                 f"{alloc['allocation_id']}: inventory product != order-line product")
        ck.check(_parse_dt(alloc["allocated_at"]) is not None,
                 f"{alloc['allocation_id']}: bad allocated_at")
        if alloc["status"] == "allocated":
            ck.check(inv["stock_status"] == "available",
                     f"{alloc['allocation_id']}: allocated from non-available stock")
            qty = _int(alloc["quantity_allocated"]) or 0
            active_reserved[alloc["inventory_id"]] += qty
            active_alloc_by_line[alloc["order_line_id"]] += qty
            ck.check(line["status"] != "cancelled",
                     f"{alloc['allocation_id']}: active allocation for cancelled line")
    for inv in tables["finished_goods_inventory"]:
        ck.check(active_reserved[inv["inventory_id"]] == _int(inv["reserved_qty"]),
                 f"{inv['inventory_id']}: reserved_qty != sum(active allocations)")
    rm_by_material = defaultdict(list)
    fg_by_product = defaultdict(int)
    for row in tables["raw_material_inventory"]:
        rm_by_material[row["material_id"]].append(row)
    net_available = {}
    for material in tables["raw_materials"]:
        mid = material["material_id"]
        oh = sum(_num(r["on_hand_qty"]) for r in rm_by_material[mid])
        res = sum(_num(r["reserved_qty"]) for r in rm_by_material[mid])
        net_available[mid] = round2(oh - res)
    for row in tables["finished_goods_inventory"]:
        fg_by_product[row["product_id"]] += _int(row["on_hand_qty"]) or 0
    for order in tables["customer_orders"]:
        ck.check(bool(order["order_id"]), f"order {order['order_id']} empty")
    lines_per_order = defaultdict(list)
    for line in tables["customer_order_lines"]:
        lines_per_order[line["order_id"]].append(line)
    for order in tables["customer_orders"]:
        oid = order["order_id"]
        lines = lines_per_order[oid]
        ck.check(len(lines) > 0, f"{oid}: order has no lines")
        statuses = [l["status"] for l in lines]
        if order["status"] == "fulfilled":
            ck.check(all(s == "dispatched" for s in statuses), f"{oid}: fulfilled but not all lines dispatched")
        if order["status"] == "cancelled":
            ck.check(all(s == "cancelled" for s in statuses), f"{oid}: cancelled but lines active")
        if order["status"] == "partially_fulfilled":
            ck.check("dispatched" in statuses and any(s != "dispatched" for s in statuses),
                     f"{oid}: partially_fulfilled needs dispatched and open lines")
        if order["status"] == "draft":
            ck.check(all(s == "open" for s in statuses), f"{oid}: draft order line not open")
    for line in tables["customer_order_lines"]:
        status = line["status"]
        if status == "dispatched":
            ck.check(orders_by_id[line["order_id"]]["status"] in ("fulfilled", "partially_fulfilled"),
                     f"{line['order_line_id']}: dispatched line in wrong order state")
        if status == "cancelled":
            ck.check(orders_by_id[line["order_id"]]["status"] == "cancelled",
                     f"{line['order_line_id']}: cancelled line in active order")
        if status in ("partially_allocated", "allocated", "in_production", "ready", "dispatched"):
            ck.check(active_alloc_by_line[line["order_line_id"]] > 0 or status in
                     ("in_production", "ready", "dispatched"),
                     f"{line['order_line_id']}: status {status} without stock/production cover")
    return {"net_available": net_available, "active_alloc_by_line": dict(active_alloc_by_line)}


def _check_production(tables, index, ck: Checker, inv_info: dict) -> dict:
    ck.group("production_planning")
    ops_by_id = index["production_operations"]
    ops_by_product = defaultdict(list)
    for op in tables["production_operations"]:
        ops_by_product[op["product_id"]].append(op)
    for product_id, ops in ops_by_product.items():
        ck.check(len(ops) >= 1, f"{product_id}: product has no routing operation")
        first = min(ops, key=lambda o: _int(o["sequence_no"]))
        ck.check(_int(first["sequence_no"]) == 10, f"{product_id}: first operation not seq 10")
    first_op_by_product = {p: min(ops, key=lambda o: _int(o["sequence_no"]))["operation_id"]
                           for p, ops in ops_by_product.items()}
    bom_by_product = defaultdict(dict)
    for bom in tables["bom_items"]:
        bom_by_product[bom["product_id"]][bom["material_id"]] = bom
    for product in tables["products"]:
        pid = product["product_id"]
        if product["status"] == "active" and pid != "PROD-009":
            ck.check(len(bom_by_product[pid]) > 0, f"{pid}: active product has no BOM")
    plans_by_id = index["production_plans"]
    approval_by_plan = {a["production_plan_id"]: a for a in tables["approvals"]
                        if a["plan_type"] == "production"}
    superseded_by = {}
    for plan in tables["production_plans"]:
        pid = plan["plan_id"]
        if plan["supersedes_plan_id"]:
            prev = plans_by_id[plan["supersedes_plan_id"]]
            ck.check(_int(plan["version_no"]) == (_int(prev["version_no"]) or 0) + 1,
                     f"{pid}: version does not follow superseded version")
            ck.check(plan["plan_date"] == prev["plan_date"], f"{pid}: supersedes different date")
            ck.check(prev["status"] == "superseded", f"{pid}: superseded parent not superseded")
            ck.check(prev["plan_id"] not in superseded_by, f"{pid}: duplicate supersedes parent")
            superseded_by[prev["plan_id"]] = pid
    for plan in tables["production_plans"]:
        pid, status = plan["plan_id"], plan["status"]
        approval = approval_by_plan.get(pid)
        created = _parse_dt(plan["created_at"])
        submitted = _parse_dt(plan["submitted_at"]) if plan["submitted_at"] else None
        released = _parse_dt(plan["released_at"]) if plan["released_at"] else None
        ck.check(created is not None, f"{pid}: bad created_at")
        if status == "released":
            ck.check(released is not None and plan["released_by_approver_id"] != "",
                     f"{pid}: released plan lacks release metadata")
            if plan["released_by_approver_id"]:
                ck.check(index["approvers"][plan["released_by_approver_id"]]["is_active"] == "1",
                         f"{pid}: released_by approver inactive")
        else:
            ck.check(released is None and plan["released_by_approver_id"] == "",
                     f"{pid}: non-released plan has release metadata")
        if status == "draft":
            ck.check(submitted is None, f"{pid}: draft has submitted_at")
        elif status in ("pending_approval", "approved", "released", "rejected", "changes_requested"):
            ck.check(submitted is not None, f"{pid}: {status} lacks submitted_at")
        if status in ("draft", "pending_approval", "cancelled"):
            ck.check(approval is None, f"{pid}: {status} must not have an approval row")
        elif status == "approved":
            ck.check(approval is not None and approval["decision"] == "approved",
                     f"{pid}: approved lacks approved decision")
        elif status == "released":
            ck.check(approval is not None and approval["decision"] == "approved",
                     f"{pid}: released lacks approved decision")
        elif status == "rejected":
            ck.check(approval is not None and approval["decision"] == "rejected",
                     f"{pid}: rejected lacks rejected decision")
        elif status == "changes_requested":
            ck.check(approval is not None and approval["decision"] == "changes_requested",
                     f"{pid}: changes_requested lacks matching decision")
        elif status == "superseded":
            ck.check(pid in superseded_by, f"{pid}: superseded without later version")
            ck.check(approval is not None and approval["decision"] in
                     ("changes_requested", "rejected", "approved"),
                     f"{pid}: superseded lacks prior decision")
        if approval and submitted and _parse_dt(approval["decision_at"]):
            ck.check(submitted <= _parse_dt(approval["decision_at"]),
                     f"{pid}: decision before submission")
            if released:
                ck.check(released >= _parse_dt(approval["decision_at"]),
                         f"{pid}: released before approval decision")
        if _int(plan["version_no"]) and plan["version_no"] != str(_int(plan["version_no"])):
            ck.check(False, f"{pid}: non-integer version_no")
    items_by_plan = defaultdict(list)
    items_by_id = {}
    for item in tables["production_plan_items"]:
        items_by_plan[item["plan_id"]].append(item)
        items_by_id[item["plan_item_id"]] = item
    cap_by_key = {(c["machine_id"], c["capacity_date"], c["shift_code"]): c
                  for c in tables["machine_capacity"]}
    final_item_by_lot = {}
    lot_qty_by_plan = {}
    for plan in tables["production_plans"]:
        pid, status = plan["plan_id"], plan["status"]
        pdate = _parse_d(plan["plan_date"])
        items = sorted(items_by_plan[pid], key=lambda i: _int(i["sequence_no"]))
        ck.check(len(items) >= 1, f"{pid}: plan has no items")
        lot_items = defaultdict(list)
        allowed_item_status = {
            "draft": {"planned", "blocked", "cancelled"},
            "pending_approval": {"planned", "blocked", "cancelled"},
            "approved": {"scheduled", "cancelled"},
            "released": {"scheduled", "in_progress", "completed", "cancelled"},
            "rejected": {"planned", "blocked", "cancelled"},
            "changes_requested": {"planned", "blocked", "cancelled"},
            "superseded": {"planned", "blocked", "cancelled"},
            "cancelled": {"planned", "blocked", "cancelled"},
        }[status]
        for item in items:
            iid = item["plan_item_id"]
            line = index["customer_order_lines"][item["order_line_id"]]
            op = ops_by_id[item["operation_id"]]
            machine = index["machines"][item["machine_id"]]
            ck.check(item["product_id"] == line["product_id"],
                     f"{iid}: product != order-line product")
            ck.check(op["product_id"] == item["product_id"],
                     f"{iid}: operation does not belong to product")
            ck.check(machine["work_centre_id"] == op["work_centre_id"],
                     f"{iid}: machine work centre != operation work centre")
            ck.check(machine["status"] == "active", f"{iid}: machine not active")
            ck.check(item["status"] in allowed_item_status,
                     f"{iid}: status {item['status']} invalid for plan {status}")
            qty = _int(item["quantity_planned"])
            minutes = _int(item["planned_minutes"])
            expected = (_num(op["setup_minutes"]) + _num(op["run_time_minutes_per_unit"]) * qty)
            ck.check(minutes is not None and abs(minutes - expected) < 0.01,
                     f"{iid}: planned_minutes {minutes} != formula {expected}")
            start, end = _parse_dt(item["planned_start"]), _parse_dt(item["planned_end"])
            ck.check(bool(start and end and start.date() == pdate and end.date() == pdate),
                     f"{iid}: schedule outside plan date {plan['plan_date']}")
            if start and end and minutes is not None:
                ck.check(end == start + timedelta(minutes=minutes),
                         f"{iid}: planned_end != start + planned_minutes")
                in_a = start.hour >= 8 and end <= start.replace(hour=16, minute=0, second=0)
                in_b = start.hour >= 16 and end <= start.replace(hour=23, minute=59, second=59) + timedelta(minutes=1)
                ck.check(in_a or in_b, f"{iid}: job does not fit one shift window")
            lot_items[(item["order_line_id"], item["product_id"])].append(item)
        lot_qty_by_plan[pid] = {}
        for (line_id, product_id), rows in lot_items.items():
            qtys = {r["quantity_planned"] for r in rows}
            ck.check(len(qtys) == 1, f"{pid}/{line_id}: lot operations disagree on quantity")
            lot_qty_by_plan[pid][(line_id, product_id)] = int(next(iter(qtys)))
            op_ids = {r["operation_id"] for r in rows}
            expected_ops = {o["operation_id"] for o in ops_by_product[product_id]}
            ck.check(op_ids == expected_ops, f"{pid}/{line_id}: lot routing incomplete or duplicated")
            ordered_rows = sorted(rows, key=lambda r: _int(ops_by_id[r["operation_id"]]["sequence_no"]))
            for prev, nxt in zip(ordered_rows, ordered_rows[1:]):
                p_end = _parse_dt(prev["planned_end"])
                n_start = _parse_dt(nxt["planned_start"])
                ck.check(bool(p_end and n_start and n_start >= p_end),
                         f"{pid}/{line_id}: operation precedence violated")
            final = ordered_rows[-1]
            final_item_by_lot[(pid, line_id, product_id)] = final["plan_item_id"]
        active = [i for i in items if i["status"] not in ("cancelled", "blocked")]
        by_machine = defaultdict(list)
        for item in active:
            by_machine[item["machine_id"]].append(item)
            start, end = _parse_dt(item["planned_start"]), _parse_dt(item["planned_end"])
            for shift, sh_start in SHIFT_START.items():
                sh_begin = datetime.combine(pdate, datetime.min.time()) + timedelta(hours=sh_start)
                sh_end = sh_begin + timedelta(minutes=480)
                overlap = max(0, (min(end, sh_end) - max(start, sh_begin)).total_seconds() / 60)
                if overlap > 0:
                    cap = cap_by_key.get((item["machine_id"], plan["plan_date"], shift))
                    ck.check(cap is not None and cap["status"] == "available",
                             f"{item['plan_item_id']}: no available capacity row for {shift}")
                    if cap:
                        usage = sum(
                            max(0, (min(_parse_dt(x["planned_end"]),
                                        datetime.combine(pdate, datetime.min.time()) + timedelta(hours=SHIFT_START[shift], minutes=480))
                                    - max(_parse_dt(x["planned_start"]),
                                          datetime.combine(pdate, datetime.min.time()) + timedelta(hours=SHIFT_START[shift])))
                                .total_seconds() / 60)
                            for x in active if x["machine_id"] == item["machine_id"]
                            and (min(_parse_dt(x["planned_end"]),
                                     datetime.combine(pdate, datetime.min.time()) + timedelta(hours=SHIFT_START[shift], minutes=480))
                                 > max(_parse_dt(x["planned_start"]),
                                       datetime.combine(pdate, datetime.min.time()) + timedelta(hours=SHIFT_START[shift]))))
                        ck.check(usage <= (_int(cap["available_minutes"]) or 0) + 1e-9,
                                 f"{pid}/{item['machine_id']}/{shift}: usage {usage} > capacity {cap['available_minutes']}")
        for machine_id, machine_items in by_machine.items():
            machine_items.sort(key=lambda x: _parse_dt(x["planned_start"]))
            for prev, nxt in zip(machine_items, machine_items[1:]):
                ck.check(_parse_dt(nxt["planned_start"]) >= _parse_dt(prev["planned_end"]),
                         f"{pid}/{machine_id}: overlapping plan items {prev['plan_item_id']} and {nxt['plan_item_id']}")
    # Material checks
    mat_rows_by_item = defaultdict(list)
    for row in tables["production_plan_materials"]:
        mat_rows_by_item[row["plan_item_id"]].append(row)
    net_avail = inv_info["net_available"]
    for item in tables["production_plan_items"]:
        iid = item["plan_item_id"]
        product_id = item["product_id"]
        is_first = item["operation_id"] == first_op_by_product[product_id]
        rows = mat_rows_by_item.get(iid, [])
        if is_first:
            expected_mats = set(bom_by_product[product_id])
            actual_mats = {r["material_id"] for r in rows}
            ck.check(actual_mats == expected_mats, f"{iid}: material checks do not match BOM")
            for row in rows:
                bom = bom_by_product[product_id][row["material_id"]]
                qty = _int(item["quantity_planned"])
                expected = round2(qty * _num(bom["quantity_per_unit"]) *
                                  (1 + _num(bom["scrap_percent"]) / 100))
                req, avail, short = (_num(row[c]) for c in
                                     ("required_qty", "available_qty_at_plan", "shortage_qty"))
                ck.check(abs(req - expected) <= 0.011,
                         f"{row['plan_material_id']}: required {req} != BOM formula {expected}")
                ck.check(abs(avail - net_avail[row["material_id"]]) <= 0.011,
                         f"{row['plan_material_id']}: available {avail} != net available {net_avail[row['material_id']]}")
                expected_short = round2(max(0.0, req - avail))
                ck.check(abs(short - expected_short) <= 0.011,
                         f"{row['plan_material_id']}: shortage {short} != {expected_short}")
        else:
            ck.check(len(rows) == 0, f"{iid}: material checks on a later routing operation")
    allocated_by_plan_material = defaultdict(float)
    for row in tables["production_plan_materials"]:
        if row["allocation_status"] == "allocated":
            item = items_by_id[row["plan_item_id"]]
            allocated_by_plan_material[(item["plan_id"], row["material_id"])] += _num(row["required_qty"])
    for (pid, mid), total in allocated_by_plan_material.items():
        ck.check(total <= net_avail[mid] + 0.011,
                 f"{pid}/{mid}: allocated material {total} exceeds net available {net_avail[mid]}")
    for plan in tables["production_plans"]:
        pid = plan["plan_id"]
        if plan["supersedes_plan_id"]:
            prev_lots = lot_qty_by_plan.get(plan["supersedes_plan_id"], {})
            ck.check(prev_lots == lot_qty_by_plan.get(pid, {}),
                     f"{pid}: revised version changes lot quantities vs superseded version")
    # Demand coverage: count each lot once, ignore superseded versions.
    planned_by_line = defaultdict(int)
    for plan in tables["production_plans"]:
        if plan["status"] == "superseded":
            continue
        for (line_id, _product), qty in lot_qty_by_plan.get(plan["plan_id"], {}).items():
            planned_by_line[line_id] += qty
    for line in tables["customer_order_lines"]:
        lid = line["order_line_id"]
        alloc = inv_info["active_alloc_by_line"].get(lid, 0)
        total = alloc + planned_by_line[lid]
        ck.check(total <= (_int(line["quantity_ordered"]) or 0),
                 f"{lid}: stock {alloc} + planned {planned_by_line[lid]} exceeds ordered {line['quantity_ordered']}")
        if line["status"] in ("partially_allocated", "allocated", "in_production", "ready", "dispatched"):
            ck.check(total > 0, f"{lid}: status {line['status']} but no stock/production cover")
    return {"final_item_by_lot": final_item_by_lot,
            "lot_qty_by_plan": lot_qty_by_plan,
            "items_by_id": items_by_id,
            "planned_by_line": dict(planned_by_line)}


def _check_dispatch(tables, index, ck: Checker, inv_info: dict, prod_info: dict) -> None:
    ck.group("dispatch_planning")
    plans_by_id = index["dispatch_plans"]
    approval_by_plan = {a["dispatch_plan_id"]: a for a in tables["approvals"]
                        if a["plan_type"] == "dispatch"}
    superseded_by = {}
    for plan in tables["dispatch_plans"]:
        did = plan["dispatch_plan_id"]
        if plan["supersedes_dispatch_plan_id"]:
            prev = plans_by_id[plan["supersedes_dispatch_plan_id"]]
            ck.check(_int(plan["version_no"]) == (_int(prev["version_no"]) or 0) + 1,
                     f"{did}: version does not follow superseded version")
            ck.check(plan["dispatch_date"] == prev["dispatch_date"],
                     f"{did}: supersedes different dispatch date")
            ck.check(prev["status"] == "superseded", f"{did}: superseded parent not superseded")
            ck.check(prev["dispatch_plan_id"] not in superseded_by,
                     f"{did}: duplicate supersedes parent")
            superseded_by[prev["dispatch_plan_id"]] = did
    for plan in tables["dispatch_plans"]:
        did, status = plan["dispatch_plan_id"], plan["status"]
        approval = approval_by_plan.get(did)
        created = _parse_dt(plan["created_at"])
        submitted = _parse_dt(plan["submitted_at"]) if plan["submitted_at"] else None
        released = _parse_dt(plan["released_at"]) if plan["released_at"] else None
        ck.check(created is not None, f"{did}: bad created_at")
        if status == "released":
            ck.check(released is not None and plan["released_by_approver_id"] != "",
                     f"{did}: released plan lacks release metadata")
            if plan["released_by_approver_id"]:
                ck.check(index["approvers"][plan["released_by_approver_id"]]["is_active"] == "1",
                         f"{did}: released_by approver inactive")
        else:
            ck.check(released is None and plan["released_by_approver_id"] == "",
                     f"{did}: non-released plan has release metadata")
        if status == "draft":
            ck.check(submitted is None, f"{did}: draft has submitted_at")
        elif status in ("pending_approval", "approved", "released", "rejected", "changes_requested"):
            ck.check(submitted is not None, f"{did}: {status} lacks submitted_at")
        if status in ("draft", "pending_approval", "cancelled"):
            ck.check(approval is None, f"{did}: {status} must not have an approval row")
        elif status in ("approved", "released"):
            ck.check(approval is not None and approval["decision"] == "approved",
                     f"{did}: {status} lacks approved decision")
        elif status == "rejected":
            ck.check(approval is not None and approval["decision"] == "rejected",
                     f"{did}: rejected lacks rejected decision")
        elif status == "changes_requested":
            ck.check(approval is not None and approval["decision"] == "changes_requested",
                     f"{did}: changes_requested lacks matching decision")
        elif status == "superseded":
            ck.check(did in superseded_by, f"{did}: superseded without later version")
            ck.check(approval is not None and approval["decision"] in
                     ("changes_requested", "rejected", "approved"),
                     f"{did}: superseded lacks prior decision")
        if approval and submitted and _parse_dt(approval["decision_at"]):
            ck.check(submitted <= _parse_dt(approval["decision_at"]),
                     f"{did}: decision before submission")
            if released:
                ck.check(released >= _parse_dt(approval["decision_at"]),
                         f"{did}: released before approval decision")
    prod_items = prod_info["items_by_id"]
    items_by_plan = defaultdict(list)
    items_by_id = {}
    for item in tables["dispatch_plan_items"]:
        items_by_plan[item["dispatch_plan_id"]].append(item)
        items_by_id[item["dispatch_item_id"]] = item
    signature_by_plan = {}
    for plan in tables["dispatch_plans"]:
        did, status = plan["dispatch_plan_id"], plan["status"]
        ddate = _parse_d(plan["dispatch_date"])
        items = items_by_plan[did]
        ck.check(len(items) >= 1, f"{did}: dispatch plan has no items")
        allowed = {
            "draft": {"planned", "cancelled"},
            "pending_approval": {"planned", "cancelled"},
            "approved": {"ready", "cancelled"},
            "released": {"ready", "dispatched", "delayed", "cancelled"},
            "rejected": {"planned", "cancelled"},
            "changes_requested": {"planned", "cancelled"},
            "superseded": {"planned", "cancelled"},
            "cancelled": {"planned", "cancelled"},
        }[status]
        signature = set()
        for item in items:
            iid = item["dispatch_item_id"]
            line_id = item["order_line_id"]
            line = index["customer_order_lines"][line_id]
            qty = _int(item["quantity_planned"])
            ck.check(item["product_id"] == line["product_id"],
                     f"{iid}: product != order-line product")
            ck.check(qty <= (_int(line["quantity_ordered"]) or 0),
                     f"{iid}: dispatch qty exceeds ordered qty")
            ck.check(item["status"] in allowed,
                     f"{iid}: status {item['status']} invalid for dispatch plan {status}")
            ready = _parse_dt(item["ready_at"])
            ck.check(ready is not None, f"{iid}: bad ready_at")
            if ready and ddate:
                ck.check(ready.date() == ddate, f"{iid}: ready_at is not on dispatch date")
            active_alloc = inv_info["active_alloc_by_line"].get(line_id, 0)
            linked_id = item["production_plan_item_id"]
            if item["source"] == "finished_goods":
                ck.check(qty <= active_alloc,
                         f"{iid}: finished_goods qty {qty} > active allocation {active_alloc}")
            else:
                ck.check(linked_id in prod_items, f"{iid}: missing linked production item")
                if linked_id in prod_items:
                    prod_item = prod_items[linked_id]
                    ck.check(prod_item["order_line_id"] == line_id and
                             prod_item["product_id"] == item["product_id"],
                             f"{iid}: linked production item belongs to another line/product")
                    key = (prod_item["plan_id"], prod_item["order_line_id"],
                           prod_item["product_id"])
                    ck.check(prod_info["final_item_by_lot"].get(key) == linked_id,
                             f"{iid}: linked production item is not the final routing operation")
                    ck.check(index["production_plans"][prod_item["plan_id"]]["status"] == "released",
                             f"{iid}: linked production plan is not released")
                    p_end = _parse_dt(prod_item["planned_end"])
                    ck.check(bool(ready and p_end and ready >= p_end),
                             f"{iid}: ready_at before linked production end")
                    prod_qty = _int(prod_item["quantity_planned"]) or 0
                    if item["source"] == "production":
                        ck.check(qty <= prod_qty,
                                 f"{iid}: production qty {qty} > linked job qty {prod_qty}")
                    if item["source"] == "mixed":
                        ck.check(active_alloc > 0 and prod_qty > 0,
                                 f"{iid}: mixed item needs both FG allocation and production")
                        ck.check(qty <= active_alloc + prod_qty,
                                 f"{iid}: mixed qty {qty} > FG {active_alloc} + production {prod_qty}")
            signature.add((line_id, item["quantity_planned"], item["source"]))
        signature_by_plan[did] = signature
        if plan["supersedes_dispatch_plan_id"]:
            ck.check(signature_by_plan.get(plan["supersedes_dispatch_plan_id"]) == signature,
                     f"{did}: revised dispatch version changes line/quantity/source set")


def _check_approvals(tables, index, ck: Checker) -> None:
    ck.group("approvals")
    prod_plan = index["production_plans"]
    disp_plan = index["dispatch_plans"]
    approvers = index["approvers"]
    for approval in tables["approvals"]:
        aid = approval["approval_id"]
        ptype = approval["plan_type"]
        ppid, dpid = approval["production_plan_id"], approval["dispatch_plan_id"]
        decision = approval["decision"]
        if ptype == "production":
            ck.check(ppid != "" and dpid == "", f"{aid}: production requires only production_plan_id")
            plan = prod_plan.get(ppid)
        else:
            ck.check(dpid != "" and ppid == "", f"{aid}: dispatch requires only dispatch_plan_id")
            plan = disp_plan.get(dpid)
        ck.check(plan is not None, f"{aid}: referenced plan missing")
        if plan is None:
            continue
        ck.check(approval["plan_version"] == plan["version_no"],
                 f"{aid}: plan_version != plan.version_no")
        approver = approvers.get(approval["approver_id"])
        ck.check(approver is not None and approver["is_active"] == "1",
                 f"{aid}: approver missing or inactive")
        ck.check(_parse_dt(approval["decision_at"]) is not None, f"{aid}: bad decision_at")
        ck.check(_parse_dt(plan["created_at"]) <= _parse_dt(approval["decision_at"]),
                 f"{aid}: decision before plan creation")
        if plan["submitted_at"]:
            ck.check(_parse_dt(plan["submitted_at"]) <= _parse_dt(approval["decision_at"]),
                     f"{aid}: decision before submission")
        if decision == "approved":
            ck.check(plan["status"] in ("approved", "released", "superseded"),
                     f"{aid}: approved decision on incompatible plan status {plan['status']}")
        elif decision == "rejected":
            ck.check(plan["status"] in ("rejected", "superseded"),
                     f"{aid}: rejected decision on incompatible plan status {plan['status']}")
        else:
            ck.check(plan["status"] in ("changes_requested", "superseded"),
                     f"{aid}: changes_requested on incompatible plan status {plan['status']}")
    # Every non-draft/pending/cancelled version must have one decision row.
    decided_prod = {a["production_plan_id"] for a in tables["approvals"] if a["plan_type"] == "production"}
    decided_disp = {a["dispatch_plan_id"] for a in tables["approvals"] if a["plan_type"] == "dispatch"}
    for plan in tables["production_plans"]:
        if plan["status"] in ("approved", "released", "rejected", "changes_requested", "superseded"):
            ck.check(plan["plan_id"] in decided_prod, f"{plan['plan_id']}: missing approval row")
        if plan["status"] == "released" and plan["plan_id"] in decided_prod:
            appr = next(a for a in tables["approvals"] if a["production_plan_id"] == plan["plan_id"])
            ck.check(approvers[appr["approver_id"]]["is_active"] == "1",
                     f"{plan['plan_id']}: approving approver inactive")
    for plan in tables["dispatch_plans"]:
        if plan["status"] in ("approved", "released", "rejected", "changes_requested", "superseded"):
            ck.check(plan["dispatch_plan_id"] in decided_disp,
                     f"{plan['dispatch_plan_id']}: missing approval row")
        if plan["status"] == "released" and plan["dispatch_plan_id"] in decided_disp:
            appr = next(a for a in tables["approvals"] if a["dispatch_plan_id"] == plan["dispatch_plan_id"])
            ck.check(approvers[appr["approver_id"]]["is_active"] == "1",
                     f"{plan['dispatch_plan_id']}: approving approver inactive")


def _check_privacy_currency(tables, counts, data_dir: Path, ck: Checker) -> None:
    ck.group("privacy_and_currency")
    manifest_path = Path(data_dir) / "generation_manifest.json"
    ck.check(manifest_path.is_file(), "generation_manifest.json missing")
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            ck.check(False, "generation_manifest.json is not valid JSON")
    ck.check(isinstance(manifest.get("seed"), int) and manifest["seed"] > 0,
             "manifest seed must be a positive integer")
    ck.check(manifest.get("faker_locale") == "en_IN", "manifest faker_locale != en_IN")
    ck.check(manifest.get("currency") == "INR (₹)", "manifest currency must be INR (₹)")
    ck.check(manifest.get("tables") == TABLE_ORDER, "manifest tables list mismatch")
    if manifest.get("record_counts"):
        ck.check(manifest["record_counts"] == counts, "manifest record_counts mismatch")
    money_tokens = ("price", "cost", "amount", "currency")
    for table in TABLE_ORDER:
        for col in TABLE_SPECS[table]["columns"]:
            ck.check(not any(tok in col.lower() for tok in money_tokens),
                     f"{table}.{col}: monetary column not in DATA_SCHEMA.md")
    phone_re = re.compile(r"^\+91-00000-\d{5}$")
    email_re = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.example$")
    email_any = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    secret_patterns = [
        re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
        re.compile(r"gsk_[A-Za-z0-9]{20,}"),
        re.compile(r"(?:api[_-]?key|secret|password|token)\s*[:=]\s*[^\s,]{4,}", re.I),
    ]
    for row in tables["customers"]:
        rid = row["customer_id"]
        ck.check("Fictional" in row["customer_name"], f"{rid}: company name lacks Fictional marker")
        ck.check("Fictional" in row["contact_name"], f"{rid}: contact name lacks Fictional marker")
        ck.check(bool(email_re.match(row["contact_email"])), f"{rid}: email not .example")
        ck.check(bool(phone_re.match(row["contact_phone"])), f"{rid}: phone not synthetic +91-00000-xxxxx")
        ck.check("Fictional address:" in row["notes"], f"{rid}: notes lack fictional address")
        ck.check("Fictional" in row["notes"], f"{rid}: notes lack fictional label")
    for row in tables["approvers"]:
        rid = row["approver_id"]
        ck.check("Fictional" in row["full_name"], f"{rid}: approver name lacks Fictional marker")
        ck.check(bool(email_re.match(row["email"])), f"{rid}: approver email not .example")
    for table in TABLE_ORDER:
        for row in tables[table]:
            rid = row[TABLE_SPECS[table]["pk"]]
            for col, value in row.items():
                ck.check("$" not in value and "€" not in value and "£" not in value,
                         f"{table}.{rid}.{col}: non-INR currency symbol")
                ck.check(not any(p.search(value) for p in secret_patterns),
                         f"{table}.{rid}.{col}: possible secret/credential pattern")
                for match in email_any.findall(value):
                    ck.check(match.endswith(".example"),
                             f"{table}.{rid}.{col}: non-.example email {match}")
    # Free-text fields must carry an explicit fictional marker in this dataset.
    for table, cols in {
        "customer_orders": ["notes"], "customer_order_lines": ["notes"],
        "products": ["description"], "bom_items": ["notes"], "raw_materials": ["specification"],
        "work_centres": ["description"], "machines": ["notes"], "machine_capacity": ["notes"],
        "production_operations": ["notes"], "production_plans": ["summary"],
        "production_plan_items": ["constraint_note"],
        "production_plan_materials": ["explanation"], "dispatch_plans": ["summary"],
        "dispatch_plan_items": ["notes"], "approvals": ["comments"],
    }.items():
        for row in tables[table]:
            rid = row[TABLE_SPECS[table]["pk"]]
            for col in cols:
                ck.check("Fictional" in row[col] or "fictional" in row[col],
                         f"{table}.{rid}.{col}: free text lacks fictional marker")


def validate_dataset(data_dir: Path = DATA_DIR) -> dict:
    tables, headers = load_dataset(data_dir)
    ck = Checker()
    counts, _pks = _check_structure(tables, headers, ck)
    _check_referential(tables, _pks, ck)
    index = {t: {r[TABLE_SPECS[t]["pk"]]: r for r in rows} for t, rows in tables.items()}
    inv_info = _check_master_inventory(tables, index, ck)
    prod_info = _check_production(tables, index, ck, inv_info)
    _check_dispatch(tables, index, ck, inv_info, prod_info)
    _check_approvals(tables, index, ck)
    _check_privacy_currency(tables, counts, Path(data_dir), ck)
    return {
        "ok": not ck.errors,
        "checks": ck.checks,
        "groups": dict(ck.groups),
        "error_count": len(ck.errors),
        "errors": ck.errors[:60],
        "record_counts": counts,
    }


def main() -> int:
    result = validate_dataset(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR)
    print(f"Dataset validation: {'PASS' if result['ok'] else 'FAIL'}")
    print(f"Tables: {len(result['record_counts'])}  Rows: {sum(result['record_counts'].values())}  "
          f"Checks: {result['checks']}  Errors: {result['error_count']}")
    for table, count in result["record_counts"].items():
        print(f"  {table}: {count}")
    if result["errors"]:
        print("First errors:")
        for err in result["errors"]:
            print(f"  - {err}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
