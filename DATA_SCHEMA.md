# Data Schema — SMB-19 Production & Dispatch Planning Agent

> **Day 3 deliverable — Ziro.digital 20-Day Agent Internship**
> Status: design for review. The SMB-19 agent is under development. This
> document defines the synthetic data model for the project; it does not
> implement application features.

---

## 1. Overview

This document defines the synthetic data model for the **SMB-19 Production &
Dispatch Planning Agent**. It turns the five planning inputs described in
[`PROBLEM.md`](PROBLEM.md) into concrete tables, relationships, constraints and
fictional sample rows:

1. customer orders,
2. finished-goods (FG) inventory,
3. raw-material (RM) inventory,
4. Bills of Materials (BOM), and
5. CNC and assembly machine capacity.

It also covers the planning outputs and the human approval step: production
plans, dispatch plans, plan versions and approval decisions.

The schema is designed to be:

- **SQLite-friendly** — uses SQLite storage classes (`TEXT`, `INTEGER`, `REAL`)
  with ISO 8601 dates and timestamps stored as text.
- **Python / FastAPI-friendly** — table and field names map directly to
  Pydantic models and API payloads, with simple foreign keys and explicit
  statuses.
- **Agent-ready** — supports a future LangGraph agent that reads orders,
  checks stock and BOM, checks capacity, drafts plans, explains constraints and
  waits for human approval.

Nothing in this document is implemented yet. It is the Day 3 design reference
for Day 4 synthetic data generation and later application work.

### 1.1 Business areas and tables

| # | Business area | Tables |
|---|---|---|
| 1 | Customers | `customers` |
| 2 | Customer orders | `customer_orders`, `customer_order_lines` |
| 3 | Products | `products` |
| 4 | Bills of Materials (BOM) | `bom_items` |
| 5 | Raw material inventory | `raw_materials`, `raw_material_inventory` |
| 6 | Finished goods inventory | `finished_goods_inventory`, `finished_goods_allocations` |
| 7 | Machines and work centres | `work_centres`, `machines` |
| 8 | Machine capacity and availability | `machine_capacity` |
| 9 | Production operations | `production_operations` |
| 10 | Production planning and scheduling | `production_plans`, `production_plan_items`, `production_plan_materials` |
| 11 | Dispatch planning | `dispatch_plans`, `dispatch_plan_items` |
| 12 | Human approval of generated plans | `approvers`, `approvals` |

Supporting tables are included where the workflow needs them:
`customer_order_lines` gives an order its products and quantities;
`finished_goods_allocations` records stock reserved against order lines;
`production_plan_materials` records the BOM and RM check for each planned job;
and `approvers` gives approval decisions an attributable person.

### 1.2 Core data flow

```
Master data                         Transaction data
-----------                         ----------------
customers                           customer_orders + customer_order_lines
products + bom_items                finished_goods_inventory
raw_materials + inventory           raw_material_inventory
work_centres + machines             machine_capacity
production_operations               approvers
        |                                   |
        +----------------+------------------+
                         v
              Draft production plan
       production_plans + production_plan_items
                  + production_plan_materials
                         |
                         v
              Draft dispatch plan
          dispatch_plans + dispatch_plan_items
                         |
                         v
        Human approval (approvals) ---> release only if approved
```

### 1.3 What the schema must make traceable

- Which customer placed which order and which product/quantity is due when.
- How much finished-goods stock is available and which order line reserved it.
- Which raw materials each product needs, and whether enough stock exists.
- Which machine and shift have capacity, and which operation consumes it.
- Which order line, product, operation and machine each production plan item
  belongs to.
- Which order line, ready time and production job (if any) each dispatch plan
  item depends on.
- Which human approved or rejected which exact plan version, when and why.

## 2. Design assumptions

### 2.1 Scope assumptions

These assumptions follow [`PROBLEM.md`](PROBLEM.md) and do not expand the
project scope:

- The first version covers a **single plant** and a **single planning day**.
- Products are finished goods sold to customers. Raw materials are purchased
  inputs. The first version uses a **single-level BOM** (no subassemblies or
  multi-level BOM explosion).
- Planning uses the five inputs listed in section 1. It does not replace an ERP,
  create purchase orders, control machines or set prices.
- A production plan and a dispatch plan are versioned. A material change creates
  a new plan version that supersedes the earlier one.
- A plan is **released only after explicit human approval**. Pending approval is
  represented by the plan's status; an approval row records the human decision.
- The agent may draft and explain plans. It may not release plans, send external
  commitments or mutate source systems without human approval.
- The numeric priority scale (`1` = highest, `5` = lowest) and the shift model
  below are **schema conventions for the synthetic dataset**, not final client
  planning rules. As noted in `PROBLEM.md`, prioritisation rules, the capacity
  representation and the approval role matrix will be confirmed with the
  mentor/client; later design can adjust the values without changing the table
  relationships.

### 2.2 Technology conventions

| Convention | Choice |
|---|---|
| Database | SQLite for development and synthetic data; SQL is portable to PostgreSQL later. |
| Python mapping | Table names are plural snake_case; columns are snake_case; IDs are prefixed text values. |
| Primary keys | Single-column `TEXT` IDs (for example `ORD-2026-001`). |
| Foreign keys | Enforced with `FOREIGN KEY` constraints; `PRAGMA foreign_keys = ON` must be enabled in SQLite. |
| Booleans | `INTEGER` with `0` (false) or `1` (true), plus a `CHECK` constraint. |
| Dates | `TEXT` in ISO 8601 `YYYY-MM-DD` format. |
| Date-times | `TEXT` in ISO 8601 `YYYY-MM-DDTHH:MM:SS` format, plant local time (`Asia/Kolkata`). |
| Quantities | `INTEGER` for discrete units (products, order quantities, FG stock); `REAL` for BOM and raw-material quantities where fractions are normal. |
| Times | Minutes are `INTEGER`; per-unit run times are `REAL`. |
| Money / prices | **Not modelled** in the first version (pricing and costing are out of scope). |

### 2.3 Time, shifts and capacity

- Planning date in the sample data: **2026-12-22**.
- Shift windows used by `machine_capacity.shift_code` in the synthetic model:
  - `A` = 08:00-16:00 (480 minutes)
  - `B` = 16:00-00:00 (480 minutes)
  - `C` = 00:00-08:00 (480 minutes)
- These are modelling conventions for the synthetic dataset; the final client
  shift/calendar representation is still open in `PROBLEM.md`.
- `machine_capacity.available_minutes` is the **net usable** capacity after
  `planned_downtime_minutes`. Partial shifts (for example, 240 or 300 minutes)
  are allowed and explained in `notes`.
- A machine with `status = 'maintenance'` has `available_minutes = 0` and is
  not available for planning.

### 2.4 Status and inventory conventions

- Both inventory tables and all allocation/material-check rows are **SMB-19
  planning-store records** loaded from stock snapshots. Updating them does not
  write back to a live ERP or change source inventory records, matching the
  system boundary in `PROBLEM.md`.
- **FG available quantity** = `finished_goods_inventory.on_hand_qty` minus
  `finished_goods_inventory.reserved_qty`. Active rows in
  `finished_goods_allocations` are the planning reservations that make up
  `reserved_qty`.
- **RM available quantity** = `raw_material_inventory.on_hand_qty` minus
  `raw_material_inventory.reserved_qty`. In the first version the agent records
  material checks as snapshots in `production_plan_materials`; it does not write
  back reservations to a live inventory system. `reserved_qty` exists for
  pre-existing holds and future integration.
- `production_plan_materials.available_qty_at_plan` records the on-hand RM
  quantity observed when the plan was prepared. Totals for a material across a
  plan must not exceed on-hand stock unless the affected rows are marked as a
  shortage.
- A plan's `status` is the workflow state. An `approvals` row is written only
  when an authorised human records a decision; a plan awaiting a decision has
  `status = 'pending_approval'` and no approval row for that plan version.

### 2.5 Synthetic data policy

- All names, companies, emails, phone numbers, products, quantities and dates
  in this document are **fictional** and created for documentation.
- Email addresses use the reserved `.example` domain. Phone numbers use
  obviously fictional sequences such as `+91-00000-00001`.
- No real customer, employee, supplier, production or pricing data may be added
  to the repository. Day 4 will generate the runnable synthetic dataset from
  this schema.

## 3. Entity relationship overview

```mermaid
erDiagram
    CUSTOMERS ||--o{ CUSTOMER_ORDERS : places
    CUSTOMER_ORDERS ||--|{ CUSTOMER_ORDER_LINES : contains
    PRODUCTS ||--o{ CUSTOMER_ORDER_LINES : ordered_as
    PRODUCTS ||--o{ BOM_ITEMS : has
    RAW_MATERIALS ||--o{ BOM_ITEMS : used_in
    RAW_MATERIALS ||--o{ RAW_MATERIAL_INVENTORY : stocked_as
    PRODUCTS ||--o{ FINISHED_GOODS_INVENTORY : stocked_as
    CUSTOMER_ORDER_LINES ||--o{ FINISHED_GOODS_ALLOCATIONS : reserved_by
    FINISHED_GOODS_INVENTORY ||--o{ FINISHED_GOODS_ALLOCATIONS : allocates
    WORK_CENTRES ||--o{ MACHINES : contains
    MACHINES ||--o{ MACHINE_CAPACITY : has
    PRODUCTS ||--o{ PRODUCTION_OPERATIONS : routed_by
    WORK_CENTRES ||--o{ PRODUCTION_OPERATIONS : performed_at
    PRODUCTION_PLANS ||--|{ PRODUCTION_PLAN_ITEMS : contains
    PRODUCTION_PLANS |o--o{ PRODUCTION_PLANS : supersedes
    CUSTOMER_ORDER_LINES ||--o{ PRODUCTION_PLAN_ITEMS : planned_for
    PRODUCTS ||--o{ PRODUCTION_PLAN_ITEMS : produced_as
    MACHINES ||--o{ PRODUCTION_PLAN_ITEMS : assigned_to
    PRODUCTION_OPERATIONS ||--o{ PRODUCTION_PLAN_ITEMS : executes
    PRODUCTION_PLAN_ITEMS ||--o{ PRODUCTION_PLAN_MATERIALS : requires
    RAW_MATERIALS ||--o{ PRODUCTION_PLAN_MATERIALS : checked_as
    DISPATCH_PLANS ||--|{ DISPATCH_PLAN_ITEMS : contains
    DISPATCH_PLANS |o--o{ DISPATCH_PLANS : supersedes
    CUSTOMER_ORDER_LINES ||--o{ DISPATCH_PLAN_ITEMS : shipped_in
    PRODUCTS ||--o{ DISPATCH_PLAN_ITEMS : dispatched_as
    PRODUCTION_PLAN_ITEMS |o--o{ DISPATCH_PLAN_ITEMS : supplies
    APPROVERS ||--o{ APPROVALS : decides
    APPROVALS |o--o| PRODUCTION_PLANS : may_review
    APPROVALS |o--o| DISPATCH_PLANS : may_review
    APPROVERS |o--o{ PRODUCTION_PLANS : releases
    APPROVERS |o--o{ DISPATCH_PLANS : releases
```

The diagram shows the main cardinalities. Section 5 lists every foreign key and
constraint, including the optional approval links to either plan type.

## 4. Table definitions

**Type legend:** `TEXT` = text / ID / ISO date or datetime; `INTEGER` = whole
number or 0/1 boolean; `REAL` = decimal number. **Required:** `Yes` means
`NOT NULL`; `No` means nullable. Unless stated otherwise, primary keys are
required and immutable after insert.

### 4.1 Customers

#### 4.1.1 `customers`

**Purpose:** Master list of fictional customers who place production orders.
**Primary key:** `customer_id`
**Foreign keys:** None.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `customer_id` | TEXT | Yes | PK | Unique customer ID, e.g. `CUST-001`. |
| `customer_name` | TEXT | Yes | | Fictional customer company name. |
| `city` | TEXT | Yes | | Customer city used for dispatch grouping. |
| `state` | TEXT | No | | Customer state/region. |
| `contact_name` | TEXT | No | | Fictional contact person. |
| `contact_email` | TEXT | No | | Fictional email using the `.example` domain. |
| `contact_phone` | TEXT | No | | Fictional phone number. |
| `status` | TEXT | Yes | CHECK: `active`, `inactive` | Whether the customer can place new orders. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `notes` | TEXT | No | | Free-text notes. |

### 4.2 Customer orders

#### 4.2.1 `customer_orders`

**Purpose:** Order header for a customer order, with dates, priority and order
status.
**Primary key:** `order_id`
**Foreign keys:** `customer_id` -> `customers.customer_id`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `order_id` | TEXT | Yes | PK | Unique order ID, e.g. `ORD-2026-001`. |
| `customer_id` | TEXT | Yes | FK -> `customers.customer_id` | Customer that placed the order. |
| `order_date` | TEXT | Yes | | Date the order was received (`YYYY-MM-DD`). |
| `due_date` | TEXT | Yes | | Order-level promised delivery date. |
| `priority` | INTEGER | Yes | CHECK: `1` to `5` | Planning priority; `1` = highest, `5` = lowest. |
| `status` | TEXT | Yes | CHECK: `draft`, `confirmed`, `in_planning`, `partially_fulfilled`, `fulfilled`, `cancelled`, `on_hold` | Order lifecycle state. |
| `notes` | TEXT | No | | Order-level notes or customer instructions. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

**Indexes:** `customer_id`, `due_date`, `status`.

#### 4.2.2 `customer_order_lines`

**Purpose:** Individual product lines within a customer order, with quantity
and line-level due date.
**Primary key:** `order_line_id`
**Foreign keys:** `order_id` -> `customer_orders.order_id`;
`product_id` -> `products.product_id`.
**Unique:** (`order_id`, `line_no`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `order_line_id` | TEXT | Yes | PK | Unique order-line ID, e.g. `ORDL-001`. |
| `order_id` | TEXT | Yes | FK -> `customer_orders.order_id` | Parent order. |
| `line_no` | INTEGER | Yes | | Line number within the order; unique per order. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Finished product ordered. |
| `quantity_ordered` | INTEGER | Yes | CHECK: `> 0` | Number of product units ordered. |
| `line_due_date` | TEXT | Yes | | Due date for this line (may equal the order due date). |
| `status` | TEXT | Yes | CHECK: `open`, `partially_allocated`, `allocated`, `in_production`, `ready`, `dispatched`, `cancelled` | Line fulfilment state. |
| `notes` | TEXT | No | | Line-specific notes. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

**Indexes:** `order_id`, `product_id`, `line_due_date`, `status`.

### 4.3 Products

#### 4.3.1 `products`

**Purpose:** Master list of finished goods that the business manufactures and
dispatches.
**Primary key:** `product_id`
**Foreign keys:** None.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `product_id` | TEXT | Yes | PK | Unique product ID, e.g. `PROD-001`. |
| `product_code` | TEXT | Yes | UNIQUE | Human-readable product code, e.g. `FG-BRK-A`. |
| `product_name` | TEXT | Yes | | Product name. |
| `description` | TEXT | No | | Short product description. |
| `unit_of_measure` | TEXT | Yes | | Sales/production unit, e.g. `pcs` or `set`. |
| `status` | TEXT | Yes | CHECK: `active`, `inactive` | Whether the product is currently planned. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

### 4.4 Bills of Materials (BOM)

#### 4.4.1 `bom_items`

**Purpose:** Single-level BOM lines. Each row states how much of one raw
material is required to make one unit of one product.
**Primary key:** `bom_item_id`
**Foreign keys:** `product_id` -> `products.product_id`;
`material_id` -> `raw_materials.material_id`.
**Unique:** (`product_id`, `material_id`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `bom_item_id` | TEXT | Yes | PK | Unique BOM line ID, e.g. `BOM-001`. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Finished product that uses the material. |
| `material_id` | TEXT | Yes | FK -> `raw_materials.material_id` | Raw material consumed. |
| `quantity_per_unit` | REAL | Yes | CHECK: `> 0` | Material quantity required per one product unit, in the material's unit of measure. |
| `scrap_percent` | REAL | Yes | CHECK: `0` to `100`; default `0` | Extra allowance for scrap/waste. The base requirement is `quantity_planned * quantity_per_unit * (1 + scrap_percent / 100)`. |
| `notes` | TEXT | No | | BOM notes. |

### 4.5 Raw material inventory

#### 4.5.1 `raw_materials`

**Purpose:** Master list of raw materials consumed by production.
**Primary key:** `material_id`
**Foreign keys:** None.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `material_id` | TEXT | Yes | PK | Unique material ID, e.g. `RM-001`. |
| `material_code` | TEXT | Yes | UNIQUE | Human-readable material code, e.g. `AL-6061-BAR`. |
| `material_name` | TEXT | Yes | | Material name. |
| `specification` | TEXT | No | | Grade, size or other specification. |
| `unit_of_measure` | TEXT | Yes | | Stock unit, e.g. `kg` or `pcs`. |
| `status` | TEXT | Yes | CHECK: `active`, `inactive` | Whether the material is currently usable in planning. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

#### 4.5.2 `raw_material_inventory`

**Purpose:** Raw-material stock balance by material and storage location.
**Primary key:** `inventory_id`
**Foreign keys:** `material_id` -> `raw_materials.material_id`.
**Unique:** (`material_id`, `location`).
**Table check:** `reserved_qty <= on_hand_qty`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `inventory_id` | TEXT | Yes | PK | Unique RM stock record ID, e.g. `RMI-001`. |
| `material_id` | TEXT | Yes | FK -> `raw_materials.material_id` | Material being stocked. |
| `location` | TEXT | Yes | | Store/bin location, e.g. `RM Store A`. |
| `on_hand_qty` | REAL | Yes | CHECK: `>= 0` | Physical quantity recorded on hand, in the material's unit. |
| `reserved_qty` | REAL | Yes | CHECK: `>= 0`; default `0` | Quantity already held for existing commitments. Derived available = `on_hand_qty - reserved_qty`. |
| `reorder_level` | REAL | Yes | CHECK: `>= 0`; default `0` | Reference level below which a shortage warning is useful. |
| `last_counted_at` | TEXT | Yes | | Datetime of the last physical count. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

### 4.6 Finished goods inventory

#### 4.6.1 `finished_goods_inventory`

**Purpose:** Finished-goods stock balance by product and storage location.
**Primary key:** `inventory_id`
**Foreign keys:** `product_id` -> `products.product_id`.
**Unique:** (`product_id`, `location`).
**Table check:** `reserved_qty <= on_hand_qty`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `inventory_id` | TEXT | Yes | PK | Unique FG stock record ID, e.g. `FGI-001`. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Finished product stocked. |
| `location` | TEXT | Yes | | Warehouse/store location, e.g. `FG Store A`. |
| `on_hand_qty` | INTEGER | Yes | CHECK: `>= 0` | Physical finished units on hand. |
| `reserved_qty` | INTEGER | Yes | CHECK: `>= 0`; default `0` | Units reserved by active `finished_goods_allocations`. Available = `on_hand_qty - reserved_qty`. |
| `stock_status` | TEXT | Yes | CHECK: `available`, `hold`, `quarantine`; default `available` | Whether stock can be allocated (`hold` and `quarantine` cannot). |
| `last_counted_at` | TEXT | Yes | | Datetime of the last physical count. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

#### 4.6.2 `finished_goods_allocations`

**Purpose:** Reserves finished-goods stock for a specific customer order line.
This is how the planner records that some or all of an order can be met from
existing stock.
**Primary key:** `allocation_id`
**Foreign keys:** `order_line_id` -> `customer_order_lines.order_line_id`;
`inventory_id` -> `finished_goods_inventory.inventory_id`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `allocation_id` | TEXT | Yes | PK | Unique allocation ID, e.g. `FGA-001`. |
| `order_line_id` | TEXT | Yes | FK -> `customer_order_lines.order_line_id` | Order line being fulfilled from stock. |
| `inventory_id` | TEXT | Yes | FK -> `finished_goods_inventory.inventory_id` | FG stock record being reserved. |
| `quantity_allocated` | INTEGER | Yes | CHECK: `> 0` | Units reserved for the order line. |
| `status` | TEXT | Yes | CHECK: `allocated`, `released`, `cancelled` | `allocated` counts toward `reserved_qty`; `released` and `cancelled` do not. |
| `allocated_at` | TEXT | Yes | | Datetime the reservation was created. |
| `released_at` | TEXT | No | | Datetime the reservation was released or cancelled. |
| `notes` | TEXT | No | | Allocation notes. |

**Application rule:** the product of the referenced `inventory_id` must match
the product of the referenced order line. This is checked in the service layer
because it spans two parent tables.

### 4.7 Machines and work centres

#### 4.7.1 `work_centres`

**Purpose:** Broad production areas that group machines with the same process
type, such as CNC machining or assembly.
**Primary key:** `work_centre_id`
**Foreign keys:** None.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `work_centre_id` | TEXT | Yes | PK | Unique work-centre ID, e.g. `WC-001`. |
| `work_centre_code` | TEXT | Yes | UNIQUE | Short code, e.g. `CNC`. |
| `work_centre_name` | TEXT | Yes | | Display name, e.g. `CNC Machining`. |
| `work_centre_type` | TEXT | Yes | CHECK: `cnc`, `assembly` | Process category used for capacity and routing checks. |
| `status` | TEXT | Yes | CHECK: `active`, `inactive` | Whether the work centre is currently in use. |
| `description` | TEXT | No | | Short description. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

#### 4.7.2 `machines`

**Purpose:** Individual machines or assembly benches belonging to a work centre.
**Primary key:** `machine_id`
**Foreign keys:** `work_centre_id` -> `work_centres.work_centre_id`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `machine_id` | TEXT | Yes | PK | Unique machine ID, e.g. `MCH-001`. |
| `machine_code` | TEXT | Yes | UNIQUE | Short machine code, e.g. `CNC-LATHE-01`. |
| `machine_name` | TEXT | Yes | | Machine or bench name. |
| `work_centre_id` | TEXT | Yes | FK -> `work_centres.work_centre_id` | Work centre the machine belongs to. |
| `machine_type` | TEXT | Yes | CHECK: `cnc`, `assembly` | Must match the `work_centre_type` of its work centre (application rule). |
| `status` | TEXT | Yes | CHECK: `active`, `maintenance`, `retired` | Current machine state. `retired` machines must not be scheduled. |
| `notes` | TEXT | No | | Maintenance or operating notes. |
| `created_at` | TEXT | Yes | | Row creation datetime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

### 4.8 Machine capacity and availability

#### 4.8.1 `machine_capacity`

**Purpose:** Net available capacity and availability status for each machine,
date and shift. This is the authoritative capacity input for planning.
**Primary key:** `capacity_id`
**Foreign keys:** `machine_id` -> `machines.machine_id`.
**Unique:** (`machine_id`, `capacity_date`, `shift_code`).
**Table check:** `planned_downtime_minutes >= 0`, `available_minutes >= 0`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `capacity_id` | TEXT | Yes | PK | Unique capacity record ID, e.g. `CAP-001`. |
| `machine_id` | TEXT | Yes | FK -> `machines.machine_id` | Machine whose capacity is described. |
| `capacity_date` | TEXT | Yes | | Calendar date (`YYYY-MM-DD`). |
| `shift_code` | TEXT | Yes | CHECK: `A`, `B`, `C` | Shift: `A` 08:00-16:00, `B` 16:00-00:00, `C` 00:00-08:00. |
| `available_minutes` | INTEGER | Yes | CHECK: `>= 0` | Net usable minutes after planned downtime. `0` when unavailable. |
| `planned_downtime_minutes` | INTEGER | Yes | CHECK: `>= 0`; default `0` | Minutes lost to maintenance or other planned unavailability. |
| `status` | TEXT | Yes | CHECK: `available`, `maintenance`, `unavailable` | Availability state. `maintenance` and `unavailable` rows must have `available_minutes = 0`. |
| `notes` | TEXT | No | | Reason for partial capacity or downtime. |
| `updated_at` | TEXT | Yes | | Last update datetime. |

### 4.9 Production operations

#### 4.9.1 `production_operations`

**Purpose:** Single-level routing operations required to make one unit of a
product at a work centre. Each row supplies estimated run time and setup time
used for capacity checks.
**Primary key:** `operation_id`
**Foreign keys:** `product_id` -> `products.product_id`;
`work_centre_id` -> `work_centres.work_centre_id`.
**Unique:** (`product_id`, `sequence_no`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `operation_id` | TEXT | Yes | PK | Unique operation ID, e.g. `OP-001`. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Product this operation belongs to. |
| `sequence_no` | INTEGER | Yes | CHECK: `> 0` | Order of the operation within the product routing (`10`, `20`, ...). |
| `operation_name` | TEXT | Yes | | Operation name, e.g. `CNC machining`, `Assembly and inspection`. |
| `work_centre_id` | TEXT | Yes | FK -> `work_centres.work_centre_id` | Work centre where the operation is performed. |
| `run_time_minutes_per_unit` | REAL | Yes | CHECK: `> 0` | Estimated run time for one product unit. |
| `setup_minutes` | INTEGER | Yes | CHECK: `>= 0`; default `0` | Fixed setup time per production job/lot. |
| `notes` | TEXT | No | | Operation notes. |

**Time formula:** for a planned quantity `Q`, estimated job minutes =
`setup_minutes + (run_time_minutes_per_unit * Q)`.

### 4.10 Production planning and scheduling

#### 4.10.1 `production_plans`

**Purpose:** Versioned header of a daily production plan. One row represents one
complete plan version prepared for a planning date.
**Primary key:** `plan_id`
**Foreign keys:** `released_by_approver_id` -> `approvers.approver_id`;
`supersedes_plan_id` -> `production_plans.plan_id` (self-reference).
**Unique:** (`plan_date`, `version_no`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `plan_id` | TEXT | Yes | PK | Unique plan-version ID, e.g. `PP-2026-12-22-001`. |
| `plan_date` | TEXT | Yes | | Planning day covered by the plan (`YYYY-MM-DD`). |
| `version_no` | INTEGER | Yes | CHECK: `> 0` | Version number within the planning date (`1`, `2`, ...). |
| `status` | TEXT | Yes | CHECK: `draft`, `pending_approval`, `approved`, `rejected`, `changes_requested`, `released`, `superseded`, `cancelled` | Plan workflow state (section 5.3). |
| `generated_by` | TEXT | Yes | CHECK: `agent`, `human`; default `agent` | Who prepared this version. |
| `created_at` | TEXT | Yes | | Datetime the version was created. |
| `submitted_at` | TEXT | No | | Datetime the version was submitted for human approval. |
| `released_at` | TEXT | No | | Datetime the approved plan was released. |
| `released_by_approver_id` | TEXT | No | FK -> `approvers.approver_id` | Authorised approver who released the plan. |
| `supersedes_plan_id` | TEXT | No | FK -> `production_plans.plan_id` | Earlier plan version replaced by this one. |
| `summary` | TEXT | No | | Short summary of scope, outputs or exceptions. |

#### 4.10.2 `production_plan_items`

**Purpose:** Operation-level scheduled production jobs inside a production
plan. Each row connects an order line and product to one routing operation, a
machine, a time window and a planned quantity.
**Primary key:** `plan_item_id`
**Foreign keys:** `plan_id` -> `production_plans.plan_id`;
`order_line_id` -> `customer_order_lines.order_line_id`;
`product_id` -> `products.product_id`;
`operation_id` -> `production_operations.operation_id`;
`machine_id` -> `machines.machine_id`.
**Unique:** (`plan_id`, `sequence_no`).
**Table check:** `planned_end > planned_start`; `planned_minutes > 0`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `plan_item_id` | TEXT | Yes | PK | Unique plan-item ID, e.g. `PPI-001`. |
| `plan_id` | TEXT | Yes | FK -> `production_plans.plan_id` | Parent production plan version. |
| `order_line_id` | TEXT | Yes | FK -> `customer_order_lines.order_line_id` | Order line this production quantity is for. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Product being produced; must match the order line product (application rule). |
| `operation_id` | TEXT | Yes | FK -> `production_operations.operation_id` | Routing operation being performed; must belong to `product_id`. |
| `machine_id` | TEXT | Yes | FK -> `machines.machine_id` | Machine/bench assigned; its work centre must match the operation's work centre. |
| `sequence_no` | INTEGER | Yes | CHECK: `> 0` | Global sequence of the item within this plan. |
| `quantity_planned` | INTEGER | Yes | CHECK: `> 0` | Units planned for this job. |
| `planned_start` | TEXT | Yes | | Planned start datetime. |
| `planned_end` | TEXT | Yes | | Planned end datetime. |
| `planned_minutes` | INTEGER | Yes | CHECK: `> 0` | Minutes reserved on the machine, normally `setup_minutes + run_time_minutes_per_unit * quantity_planned`. |
| `status` | TEXT | Yes | CHECK: `planned`, `scheduled`, `in_progress`, `completed`, `blocked`, `cancelled` | Job execution state (section 5.3). |
| `constraint_note` | TEXT | No | | Plain-language reason for the schedule or any exception. |

**Operation-level rows:** one order-line/product quantity flows through several
routing operations, so it appears as one row per operation and the same
`quantity_planned` is repeated on each of those rows. Do not sum
`quantity_planned` across operations to measure units produced. Count the lot
once — normally at its first routing operation for material demand and at its
final routing operation for output/readiness. Rows for the same order line and
product must carry the same `quantity_planned`, and a later operation must not
start before the preceding operation for that lot has ended.

#### 4.10.3 `production_plan_materials`

**Purpose:** Records the BOM-derived raw-material requirement check for the
first (material-consuming) routing operation of each production lot, including
the stock snapshot and any shortage. This is the explainability record behind
material feasibility.
**Primary key:** `plan_material_id`
**Foreign keys:** `plan_item_id` -> `production_plan_items.plan_item_id`;
`material_id` -> `raw_materials.material_id`.
**Unique:** (`plan_item_id`, `material_id`).
**Table check:** `shortage_qty >= 0`; `shortage_qty <= required_qty`.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `plan_material_id` | TEXT | Yes | PK | Unique material-check ID, e.g. `PPM-001`. |
| `plan_item_id` | TEXT | Yes | FK -> `production_plan_items.plan_item_id` | First-operation production job whose material requirement is checked. |
| `material_id` | TEXT | Yes | FK -> `raw_materials.material_id` | Raw material required by the product BOM. |
| `required_qty` | REAL | Yes | CHECK: `> 0` | Required quantity in the material's unit, normally `quantity_planned * quantity_per_unit * (1 + scrap_percent / 100)`. |
| `available_qty_at_plan` | REAL | Yes | CHECK: `>= 0` | On-hand RM quantity observed when the plan was prepared (before this plan's allocation). |
| `shortage_qty` | REAL | Yes | CHECK: `>= 0`; default `0` | Shortfall to resolve before the job can proceed; `0` when stock covers the requirement. |
| `allocation_status` | TEXT | Yes | CHECK: `allocated`, `shortage`, `pending`, `not_required` | Material-check outcome. `allocated` = covered by stock; `shortage` = `shortage_qty > 0`. |
| `explanation` | TEXT | No | | Explanation shown to the planner, e.g. stock coverage or shortage reason. |

**Rules:**
- Material rows are recorded only for the first routing operation of each
  order-line/product lot (the operation with the lowest `sequence_no` for that
  product); later operations carry the same issued material forward and must
  not repeat BOM rows. If a product has one routing operation, that operation
  is the material-consuming one.
- When `allocation_status = 'shortage'`, `shortage_qty > 0`; when
  `allocation_status = 'allocated'`, `shortage_qty = 0`.

### 4.11 Dispatch planning

#### 4.11.1 `dispatch_plans`

**Purpose:** Versioned header of a daily dispatch plan. One row represents one
complete dispatch plan version prepared for a dispatch date.
**Primary key:** `dispatch_plan_id`
**Foreign keys:** `released_by_approver_id` -> `approvers.approver_id`;
`supersedes_dispatch_plan_id` -> `dispatch_plans.dispatch_plan_id`
(self-reference).
**Unique:** (`dispatch_date`, `version_no`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `dispatch_plan_id` | TEXT | Yes | PK | Unique dispatch-plan-version ID, e.g. `DP-2026-12-22-001`. |
| `dispatch_date` | TEXT | Yes | | Date the dispatch is planned for (`YYYY-MM-DD`). |
| `version_no` | INTEGER | Yes | CHECK: `> 0` | Version number within the dispatch date. |
| `status` | TEXT | Yes | CHECK: `draft`, `pending_approval`, `approved`, `rejected`, `changes_requested`, `released`, `superseded`, `cancelled` | Dispatch plan workflow state (section 5.3). |
| `route_name` | TEXT | No | | Optional dispatch route or run label, e.g. `Pune City Route`. |
| `generated_by` | TEXT | Yes | CHECK: `agent`, `human`; default `agent` | Who prepared this version. |
| `created_at` | TEXT | Yes | | Datetime the version was created. |
| `submitted_at` | TEXT | No | | Datetime the version was submitted for human approval. |
| `released_at` | TEXT | No | | Datetime the approved plan was released. |
| `released_by_approver_id` | TEXT | No | FK -> `approvers.approver_id` | Authorised approver who released the dispatch plan. |
| `supersedes_dispatch_plan_id` | TEXT | No | FK -> `dispatch_plans.dispatch_plan_id` | Earlier dispatch plan version replaced by this one. |
| `summary` | TEXT | No | | Short summary of scope, routes or exceptions. |

#### 4.11.2 `dispatch_plan_items`

**Purpose:** Individual order-line quantities planned for dispatch, including
whether they come from finished-goods stock, completed production or both, and
when they are expected to be ready.
**Primary key:** `dispatch_item_id`
**Foreign keys:** `dispatch_plan_id` -> `dispatch_plans.dispatch_plan_id`;
`order_line_id` -> `customer_order_lines.order_line_id`;
`product_id` -> `products.product_id`;
`production_plan_item_id` -> `production_plan_items.plan_item_id` (optional).
**Unique:** (`dispatch_plan_id`, `order_line_id`).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `dispatch_item_id` | TEXT | Yes | PK | Unique dispatch-item ID, e.g. `DPI-001`. |
| `dispatch_plan_id` | TEXT | Yes | FK -> `dispatch_plans.dispatch_plan_id` | Parent dispatch plan version. |
| `order_line_id` | TEXT | Yes | FK -> `customer_order_lines.order_line_id` | Order line being dispatched. |
| `product_id` | TEXT | Yes | FK -> `products.product_id` | Product being dispatched; must match the order line product (application rule). |
| `quantity_planned` | INTEGER | Yes | CHECK: `> 0` | Units planned for this dispatch item. |
| `source` | TEXT | Yes | CHECK: `finished_goods`, `production`, `mixed` | Where the dispatched quantity comes from. |
| `production_plan_item_id` | TEXT | No | FK -> `production_plan_items.plan_item_id` | Producing job supplying the quantity when `source` is `production` or `mixed`, normally the final routing operation for that lot; `NULL` for `finished_goods`. |
| `ready_at` | TEXT | Yes | | Expected datetime when the full quantity is ready for dispatch. |
| `status` | TEXT | Yes | CHECK: `planned`, `ready`, `dispatched`, `delayed`, `cancelled` | Dispatch execution state (section 5.3). |
| `notes` | TEXT | No | | Readiness note, e.g. stock allocation or production dependency. |

**Rule:** `source = 'finished_goods'` requires
`production_plan_item_id IS NULL`; `source = 'production'` or `'mixed'`
requires `production_plan_item_id IS NOT NULL`. `ready_at` for mixed or
production items must not be earlier than the linked production item's
`planned_end` (application rule).

### 4.12 Human approval of generated plans

#### 4.12.1 `approvers`

**Purpose:** Authorised humans who can review, approve, reject or release
plans. No authentication or password data is stored in this synthetic model.
**Primary key:** `approver_id`
**Foreign keys:** None.

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `approver_id` | TEXT | Yes | PK | Unique approver ID, e.g. `USR-001`. |
| `full_name` | TEXT | Yes | | Fictional approver name. |
| `role` | TEXT | Yes | CHECK: `production_planner`, `operations_manager`, `business_owner` | Role aligned with the users in `PROBLEM.md`. |
| `email` | TEXT | No | | Fictional email using `.example`. |
| `is_active` | INTEGER | Yes | CHECK: `0` or `1`; default `1` | Only active approvers may record decisions. |
| `created_at` | TEXT | Yes | | Row creation datetime. |

#### 4.12.2 `approvals`

**Purpose:** Append-only human decision record for a production plan or
dispatch plan version. A pending plan has no row here; it has
`status = 'pending_approval'`.
**Primary key:** `approval_id`
**Foreign keys:** `production_plan_id` -> `production_plans.plan_id` (optional);
`dispatch_plan_id` -> `dispatch_plans.dispatch_plan_id` (optional);
`approver_id` -> `approvers.approver_id`.
**Table check:** exactly one of `production_plan_id` or `dispatch_plan_id` is
present and matches `plan_type`.
**Unique:** at most one decision row per plan version
(`UNIQUE(production_plan_id)`, `UNIQUE(dispatch_plan_id)`; both allow multiple
`NULL` values in SQLite).

| Column | Type | Required | Key / reference | Description |
|---|---|---|---|---|
| `approval_id` | TEXT | Yes | PK | Unique approval ID, e.g. `APR-001`. |
| `plan_type` | TEXT | Yes | CHECK: `production`, `dispatch` | Which plan family is being decided. |
| `production_plan_id` | TEXT | No | FK -> `production_plans.plan_id` | Required when `plan_type = 'production'`; otherwise `NULL`. |
| `dispatch_plan_id` | TEXT | No | FK -> `dispatch_plans.dispatch_plan_id` | Required when `plan_type = 'dispatch'`; otherwise `NULL`. |
| `plan_version` | INTEGER | Yes | CHECK: `> 0` | Version number of the referenced plan; must equal the plan row's `version_no`. |
| `approver_id` | TEXT | Yes | FK -> `approvers.approver_id` | Human who made the decision. |
| `decision` | TEXT | Yes | CHECK: `approved`, `rejected`, `changes_requested` | Human decision. `changes_requested` and `rejected` do not permit release. |
| `decision_at` | TEXT | Yes | | Datetime the decision was recorded. |
| `comments` | TEXT | No | | Reviewer comments or reasons. |

## 5. Relationships and constraints

### 5.1 Relationship matrix

All foreign keys use `ON DELETE RESTRICT` and `ON UPDATE RESTRICT`. The model is
append-oriented: records are cancelled, released or superseded through status
and version columns rather than hard-deleted. `RESTRICT` protects history and
prevents a parent row from disappearing while children still reference it.

| Parent table.column | Child table.column | Cardinality | Nullable? | Meaning |
|---|---|---|---|---|
| `customers.customer_id` | `customer_orders.customer_id` | 1 : N | No | A customer places many orders. |
| `customer_orders.order_id` | `customer_order_lines.order_id` | 1 : N | No | An order contains one or more lines. |
| `products.product_id` | `customer_order_lines.product_id` | 1 : N | No | A product appears on many order lines. |
| `products.product_id` | `bom_items.product_id` | 1 : N | No | A product has zero or more BOM lines. |
| `raw_materials.material_id` | `bom_items.material_id` | 1 : N | No | A raw material can be used in many BOM lines. |
| `raw_materials.material_id` | `raw_material_inventory.material_id` | 1 : N | No | A material can be stocked in several locations. |
| `products.product_id` | `finished_goods_inventory.product_id` | 1 : N | No | A product can be stocked in several locations. |
| `customer_order_lines.order_line_id` | `finished_goods_allocations.order_line_id` | 1 : N | No | An order line can have several FG allocations. |
| `finished_goods_inventory.inventory_id` | `finished_goods_allocations.inventory_id` | 1 : N | No | An FG stock record can be allocated to several order lines. |
| `work_centres.work_centre_id` | `machines.work_centre_id` | 1 : N | No | A work centre contains one or more machines/benches. |
| `machines.machine_id` | `machine_capacity.machine_id` | 1 : N | No | A machine has capacity rows per date and shift. |
| `products.product_id` | `production_operations.product_id` | 1 : N | No | A product has one or more routing operations. |
| `work_centres.work_centre_id` | `production_operations.work_centre_id` | 1 : N | No | An operation is performed at one work centre. |
| `approvers.approver_id` | `production_plans.released_by_approver_id` | 1 : N | Yes | An approver may release many production plans. |
| `production_plans.plan_id` | `production_plans.supersedes_plan_id` | 1 : N | Yes | A plan version may supersede one earlier plan version. |
| `production_plans.plan_id` | `production_plan_items.plan_id` | 1 : N | No | A production plan contains one or more plan items. |
| `customer_order_lines.order_line_id` | `production_plan_items.order_line_id` | 1 : N | No | A line can be covered by several production jobs. |
| `products.product_id` | `production_plan_items.product_id` | 1 : N | No | A product can appear in many production plan items. |
| `production_operations.operation_id` | `production_plan_items.operation_id` | 1 : N | No | An operation can be scheduled in many production plan items. |
| `machines.machine_id` | `production_plan_items.machine_id` | 1 : N | No | A machine can be assigned many production plan items. |
| `production_plan_items.plan_item_id` | `production_plan_materials.plan_item_id` | 1 : N | No | A production job has one material-check row per BOM material. |
| `raw_materials.material_id` | `production_plan_materials.material_id` | 1 : N | No | A raw material can appear in many material-check rows. |
| `approvers.approver_id` | `dispatch_plans.released_by_approver_id` | 1 : N | Yes | An approver may release many dispatch plans. |
| `dispatch_plans.dispatch_plan_id` | `dispatch_plans.supersedes_dispatch_plan_id` | 1 : N | Yes | A dispatch plan version may supersede one earlier version. |
| `dispatch_plans.dispatch_plan_id` | `dispatch_plan_items.dispatch_plan_id` | 1 : N | No | A dispatch plan contains one or more dispatch items. |
| `customer_order_lines.order_line_id` | `dispatch_plan_items.order_line_id` | 1 : N | No | An order line can be covered by several dispatch items/versions. |
| `products.product_id` | `dispatch_plan_items.product_id` | 1 : N | No | A product can appear in many dispatch items. |
| `production_plan_items.plan_item_id` | `dispatch_plan_items.production_plan_item_id` | 1 : N | Yes | A production job may supply one or more dispatch items. |
| `approvers.approver_id` | `approvals.approver_id` | 1 : N | No | An approver records many decisions. |
| `production_plans.plan_id` | `approvals.production_plan_id` | 1 : 0..1 | Yes | A production plan version has at most one decision row. |
| `dispatch_plans.dispatch_plan_id` | `approvals.dispatch_plan_id` | 1 : 0..1 | Yes | A dispatch plan version has at most one decision row. |

**Exactly-one-plan check on `approvals`:**

```sql
CHECK (
  (plan_type = 'production'
   AND production_plan_id IS NOT NULL
   AND dispatch_plan_id IS NULL)
  OR
  (plan_type = 'dispatch'
   AND dispatch_plan_id IS NOT NULL
   AND production_plan_id IS NULL)
)
```

### 5.2 Keys and uniqueness

| Table | Primary key | Additional unique constraints |
|---|---|---|
| `customers` | `customer_id` | None. |
| `customer_orders` | `order_id` | None. |
| `customer_order_lines` | `order_line_id` | (`order_id`, `line_no`). |
| `products` | `product_id` | `product_code`. |
| `bom_items` | `bom_item_id` | (`product_id`, `material_id`). |
| `raw_materials` | `material_id` | `material_code`. |
| `raw_material_inventory` | `inventory_id` | (`material_id`, `location`). |
| `finished_goods_inventory` | `inventory_id` | (`product_id`, `location`). |
| `finished_goods_allocations` | `allocation_id` | None. |
| `work_centres` | `work_centre_id` | `work_centre_code`. |
| `machines` | `machine_id` | `machine_code`. |
| `machine_capacity` | `capacity_id` | (`machine_id`, `capacity_date`, `shift_code`). |
| `production_operations` | `operation_id` | (`product_id`, `sequence_no`). |
| `production_plans` | `plan_id` | (`plan_date`, `version_no`). |
| `production_plan_items` | `plan_item_id` | (`plan_id`, `sequence_no`). |
| `production_plan_materials` | `plan_material_id` | (`plan_item_id`, `material_id`). |
| `dispatch_plans` | `dispatch_plan_id` | (`dispatch_date`, `version_no`). |
| `dispatch_plan_items` | `dispatch_item_id` | (`dispatch_plan_id`, `order_line_id`). |
| `approvers` | `approver_id` | None. |
| `approvals` | `approval_id` | `production_plan_id`; `dispatch_plan_id` (each allows multiple `NULL`s). |

### 5.3 Status definitions and allowed transitions

#### Order and order-line statuses

| Entity | Status | Meaning |
|---|---|---|
| `customer_orders.status` | `draft` | Order is being captured and is not yet confirmed for planning. |
| | `confirmed` | Order is confirmed and available to the planner. |
| | `in_planning` | Planner/agent has started working on the order. |
| | `partially_fulfilled` | Some lines or quantities are dispatched; the rest is still open. |
| | `fulfilled` | All order lines are dispatched. |
| | `cancelled` | Customer or business cancelled the order. |
| | `on_hold` | Order is paused pending a customer or planning decision. |
| `customer_order_lines.status` | `open` | Nothing allocated or planned for this line yet. |
| | `partially_allocated` | Some quantity is covered; a balance remains open. |
| | `allocated` | Full quantity is covered by FG allocation and/or released production plan, but not yet in production/ready. |
| | `in_production` | Production for the open balance has been released and is not yet complete. |
| | `ready` | Full ordered quantity is physically ready for dispatch. |
| | `dispatched` | Full ordered quantity has been dispatched. |
| | `cancelled` | Line was cancelled. |

Allowed order progression:
`draft -> confirmed -> in_planning -> partially_fulfilled -> fulfilled`.
While work is active, `in_planning` covers orders being planned, in production
or awaiting dispatch; an order moves to `partially_fulfilled` only after some
quantity has actually been dispatched.

Allowed order-line progression:
`open -> partially_allocated -> allocated -> in_production -> ready -> dispatched`;
`open/partially_allocated/allocated/in_production/ready -> cancelled`; an order
or line may move to `on_hold` or `cancelled` from an active state.

#### Production and dispatch plan statuses

The same lifecycle applies to `production_plans.status` and
`dispatch_plans.status`:

| Status | Meaning | Allowed next states |
|---|---|---|
| `draft` | Being prepared; editable; not submitted; cannot be released. | `pending_approval`, `cancelled` |
| `pending_approval` | Submitted and waiting for a human decision; no final approval row exists yet. | `approved`, `rejected`, `changes_requested`, `cancelled` |
| `approved` | An `approvals` row with `decision = 'approved'` exists for this exact plan version; ready to release. | `released` |
| `rejected` | Human rejected the plan version; cannot be released. A revised plan needs a new version. | `superseded` (only when a later version references it); otherwise terminal. |
| `changes_requested` | Human requested changes; cannot be released. A revised plan needs a new version. | `superseded` (only when a later version references it); otherwise terminal. |
| `released` | Approved plan was published; `released_at` and `released_by_approver_id` are set; plan is immutable. | `superseded` |
| `superseded` | Replaced by a later plan version; read-only. | Terminal. |
| `cancelled` | Abandoned before release; read-only. | Terminal. |

#### Plan-item and dispatch-item statuses

| Entity | Status | Meaning |
|---|---|---|
| `production_plan_items.status` | `planned` | Job is in a draft or pending-approval plan; not yet scheduled for execution. |
| | `scheduled` | Job belongs to an approved or released plan and is queued. |
| | `in_progress` | Job is being executed on the shop floor. |
| | `completed` | Job finished; output quantity is available (or awaiting inspection). |
| | `blocked` | Job cannot proceed because of a material, machine or approval issue; reason should be in `constraint_note`. |
| | `cancelled` | Job will not be executed. |
| `dispatch_plan_items.status` | `planned` | Dispatch item is in a draft or pending-approval plan. |
| | `ready` | Quantity is physically ready and awaiting dispatch release. |
| | `dispatched` | Quantity left the plant. |
| | `delayed` | Dispatch is delayed; reason should be in `notes`. |
| | `cancelled` | Dispatch item will not be shipped. |

#### Approval decision values

| `approvals.decision` | Resulting plan status | Release allowed? |
|---|---|---|
| `approved` | `approved` (then `released` when published) | Yes, after explicit release step. |
| `rejected` | `rejected` | No. |
| `changes_requested` | `changes_requested` | No; prepare a new plan version. |

### 5.4 Approval invariants

These rules are mandatory for application logic, API handlers and future agent
tools:

1. **No release without approval.** A plan may move to `released` only if an
   `approvals` row exists for that exact plan ID and `plan_version`, with
   `decision = 'approved'`.
2. **Version match.** `approvals.plan_version` must equal the referenced plan
   row's `version_no`.
3. **One decision per version.** At most one `approvals` row may reference a
   given `production_plan_id` or `dispatch_plan_id`. A revised plan must be a new
   `production_plans` or `dispatch_plans` row with `version_no = previous + 1`
   and `supersedes_*_id` pointing to the previous row.
4. **Pending means no decision.** A `draft` or `pending_approval` plan must not
   have an `approvals` row. A `pending_approval` plan is submitted through
   `submitted_at` and waits for a human.
5. **Rejected and changes-requested plans cannot be released.** Neither status
   may set `released_at` or `released_by_approver_id`.
6. **Release metadata.** A `released` plan must have both `released_at` and
   `released_by_approver_id`; a non-released plan must have both `NULL`.
7. **Active approver only.** `approvals.approver_id` and
   `released_by_approver_id` must reference an `approvers` row with
   `is_active = 1`. The approver's role must be one of the authorised roles
   defined for the client; the exact role matrix is configurable.
8. **Immutable released versions.** A released plan version is read-only.
   Material changes create a new version and require fresh approval.
9. **No automatic approval.** Silence, timeout, an agent message or a draft
   status must never be treated as approval. Only an explicit human decision
   row changes the state.
10. **No external release by the agent.** The agent may prepare a draft and
    request approval, but it may not create an `approved` decision or release a
    plan on its own.

### 5.5 Referential and application-level checks

SQLite enforces single-table foreign keys and `CHECK` constraints. Some rules
span tables and must be enforced in FastAPI/Pydantic services and tested:

- `machines.machine_type` must equal the `work_centre_type` of its work centre.
- `finished_goods_allocations`: the product of `inventory_id` must equal the
  product of `order_line_id`.
- `production_plan_items`: `product_id` must equal the order line's product;
  `operation_id` must belong to `product_id`; the machine's work centre must
  equal the operation's work centre; operation rows for the same
  order-line/product lot must share one `quantity_planned`; and a later
  operation must start on or after the preceding operation for that lot ends.
- `dispatch_plan_items`: `product_id` must equal the order line's product;
  `production_plan_item_id` must be `NULL` for `finished_goods` and non-`NULL`
  for `production`/`mixed`; it should reference the final routing operation
  that produces the dispatched quantity.
- `production_plan_materials`: every BOM material for the item's product should
  have a row for the first routing operation of each order-line/product lot;
  later routing operations must not repeat those BOM rows; `required_qty` should
  match the BOM formula; `shortage_qty` and `allocation_status` must agree.
- `approvals`: the plan ID must exist in the table selected by `plan_type`, and
  `plan_version` must match.

## 6. Synthetic sample data

> **Fictional data notice:** every company, person, email address, phone
> number, product, quantity, date and identifier below is fictional and exists
> only to illustrate the schema. Email addresses use `.example`; phone numbers
> use fictitious zero-padded sequences. The runnable synthetic dataset for
> Day 4 will follow this document; the existing `data/sample.json` is still the
> generic template demo file and is not this SMB-19 dataset.

All sample rows use planning date **2026-12-22**. IDs are consistent across
tables and all foreign-key references below point to rows in this section.

### 6.1 Customers — `customers`

| customer_id | customer_name | city | state | contact_name | contact_email | contact_phone | status | created_at | notes |
|---|---|---|---|---|---|---|---|---|---|
| CUST-001 | NovaCraft Components Pvt Ltd (Fictional) | Pune | Maharashtra | Fictional Contact A | orders@novacraft-fictional.example | +91-00000-00001 | active | 2026-12-01T09:00:00 | Fictional customer for SMB-19 demo data. |
| CUST-002 | Sundara Auto Parts (Fictional) | Chennai | Tamil Nadu | Fictional Contact B | purchase@sundara-fictional.example | +91-00000-00002 | active | 2026-12-01T09:05:00 | Fictional customer for SMB-19 demo data. |
| CUST-003 | Western Tools & Fixtures (Fictional) | Pune | Maharashtra | Fictional Contact C | planning@western-fictional.example | +91-00000-00003 | active | 2026-12-01T09:10:00 | Fictional customer for SMB-19 demo data. |

### 6.2 Approvers — `approvers`

| approver_id | full_name | role | email | is_active | created_at |
|---|---|---|---|---|---|
| USR-001 | Priya Nair (Fictional) | production_planner | priya.nair@smb19-fictional.example | 1 | 2026-12-01T09:00:00 |
| USR-002 | Rohan Deshmukh (Fictional) | operations_manager | rohan.deshmukh@smb19-fictional.example | 1 | 2026-12-01T09:00:00 |
| USR-003 | Kavita Iyer (Fictional) | business_owner | kavita.iyer@smb19-fictional.example | 1 | 2026-12-01T09:00:00 |

### 6.3 Customer orders — `customer_orders`

| order_id | customer_id | order_date | due_date | priority | status | notes | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|
| ORD-2026-001 | CUST-001 | 2026-12-21 | 2026-12-23 | 1 | in_planning | Fictional order for the Pune dispatch run. | 2026-12-21T10:00:00 | 2026-12-22T08:00:00 |
| ORD-2026-002 | CUST-002 | 2026-12-21 | 2026-12-24 | 2 | in_planning | Fictional order; Chennai delivery is outside the 2026-12-22 Pune run. | 2026-12-21T10:30:00 | 2026-12-22T08:00:00 |
| ORD-2026-003 | CUST-003 | 2026-12-22 | 2026-12-22 | 1 | in_planning | Fictional same-day order. | 2026-12-22T06:30:00 | 2026-12-22T07:55:00 |

#### Customer order lines — `customer_order_lines`

| order_line_id | order_id | line_no | product_id | quantity_ordered | line_due_date | status | notes | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|---|
| ORDL-001 | ORD-2026-001 | 1 | PROD-001 | 40 | 2026-12-23 | in_production | 15 units from FGI-001 plus 25 planned (PPI-001 and PPI-003). | 2026-12-21T10:00:00 | 2026-12-22T08:00:00 |
| ORDL-002 | ORD-2026-001 | 2 | PROD-002 | 20 | 2026-12-23 | in_production | 10 units from FGI-002 plus 10 planned (PPI-005 and PPI-006). | 2026-12-21T10:00:00 | 2026-12-22T08:00:00 |
| ORDL-003 | ORD-2026-002 | 1 | PROD-001 | 30 | 2026-12-24 | in_production | Fully planned (PPI-002 and PPI-004). | 2026-12-21T10:30:00 | 2026-12-22T08:00:00 |
| ORDL-004 | ORD-2026-002 | 2 | PROD-003 | 15 | 2026-12-24 | in_production | 5 units from FGI-003 plus 10 planned (PPI-007). | 2026-12-21T10:30:00 | 2026-12-22T08:00:00 |
| ORDL-005 | ORD-2026-003 | 1 | PROD-002 | 50 | 2026-12-22 | allocated | 50 units allocated from FGI-002 for the Pune run; dispatch approval pending. | 2026-12-22T06:30:00 | 2026-12-22T07:55:00 |

### 6.4 Products — `products`

| product_id | product_code | product_name | description | unit_of_measure | status | created_at | updated_at |
|---|---|---|---|---|---|---|---|
| PROD-001 | FG-BRK-A | Machined Bracket A | Fictional CNC-machined bracket with fastener kit. | pcs | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| PROD-002 | FG-ASY-B | Assembly Kit B | Fictional assembly kit with turned component, fasteners and coating. | set | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| PROD-003 | FG-SHF-C | Precision Shaft C | Fictional turned shaft with coating. | pcs | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |

### 6.5 Bills of Materials — `bom_items`

| bom_item_id | product_id | material_id | quantity_per_unit | scrap_percent | notes |
|---|---|---|---|---|---|
| BOM-001 | PROD-001 | RM-001 | 0.80 | 0 | Aluminium bar for the bracket body (kg per unit). |
| BOM-002 | PROD-001 | RM-003 | 4.0 | 0 | Four fasteners per bracket (pcs per unit). |
| BOM-003 | PROD-002 | RM-002 | 0.50 | 0 | Steel round bar for the turned component (kg per kit). |
| BOM-004 | PROD-002 | RM-003 | 6.0 | 0 | Six fasteners per assembly kit (pcs per kit). |
| BOM-005 | PROD-002 | RM-004 | 0.10 | 0 | Powder coat per assembly kit (kg per kit). |
| BOM-006 | PROD-003 | RM-002 | 1.20 | 0 | Steel round bar for the shaft (kg per unit). |
| BOM-007 | PROD-003 | RM-004 | 0.05 | 0 | Powder coat per shaft (kg per unit). |

### 6.6 Raw material inventory

#### Raw materials — `raw_materials`

| material_id | material_code | material_name | specification | unit_of_measure | status | created_at | updated_at |
|---|---|---|---|---|---|---|---|
| RM-001 | AL-6061-BAR | Aluminium Bar 6061-T6 (Fictional grade) | 20 mm bar, fictional specification | kg | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| RM-002 | EN8-BAR | Steel Round Bar EN8 (Fictional grade) | 25 mm bar, fictional specification | kg | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| RM-003 | FAST-M8-KIT | Fastener Kit M8 (Fictional) | M8 bolt, nut and washer set, fictional | pcs | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| RM-004 | PC-SLATE | Powder Coat Paint - Slate Grey (Fictional) | Fictional powder-coat colour | kg | active | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |

#### Raw material stock — `raw_material_inventory`

| inventory_id | material_id | location | on_hand_qty | reserved_qty | reorder_level | last_counted_at | updated_at |
|---|---|---|---|---|---|---|---|
| RMI-001 | RM-001 | RM Store A | 120.0 | 0.0 | 40.0 | 2026-12-21T17:00:00 | 2026-12-22T07:00:00 |
| RMI-002 | RM-002 | RM Store A | 55.0 | 0.0 | 25.0 | 2026-12-21T17:00:00 | 2026-12-22T07:00:00 |
| RMI-003 | RM-003 | RM Store A | 2000.0 | 0.0 | 500.0 | 2026-12-21T17:00:00 | 2026-12-22T07:00:00 |
| RMI-004 | RM-004 | RM Store A | 8.0 | 0.0 | 4.0 | 2026-12-21T17:00:00 | 2026-12-22T07:00:00 |

### 6.7 Finished goods inventory

#### Finished goods stock — `finished_goods_inventory`

| inventory_id | product_id | location | on_hand_qty | reserved_qty | stock_status | last_counted_at | updated_at |
|---|---|---|---|---|---|---|---|
| FGI-001 | PROD-001 | FG Store A | 15 | 15 | available | 2026-12-21T17:30:00 | 2026-12-22T07:10:00 |
| FGI-002 | PROD-002 | FG Store A | 60 | 60 | available | 2026-12-21T17:30:00 | 2026-12-22T07:10:00 |
| FGI-003 | PROD-003 | FG Store A | 5 | 5 | available | 2026-12-21T17:30:00 | 2026-12-22T07:10:00 |

All 15 units of FGI-001, all 60 units of FGI-002 and all 5 units of FGI-003
are reserved by the four active allocations below.

#### Finished goods allocations — `finished_goods_allocations`

| allocation_id | order_line_id | inventory_id | quantity_allocated | status | allocated_at | released_at | notes |
|---|---|---|---|---|---|---|---|
| FGA-001 | ORDL-005 | FGI-002 | 50 | allocated | 2026-12-22T07:10:00 | | Reserved for same-day Pune dispatch. |
| FGA-002 | ORDL-002 | FGI-002 | 10 | allocated | 2026-12-22T07:10:00 | | Balance of FGI-002 reserved for ORDL-002. |
| FGA-003 | ORDL-001 | FGI-001 | 15 | allocated | 2026-12-22T07:10:00 | | Covers the stock portion of ORDL-001. |
| FGA-004 | ORDL-004 | FGI-003 | 5 | allocated | 2026-12-22T07:10:00 | | Covers the stock portion of ORDL-004. |

### 6.8 Machines and work centres

#### Work centres — `work_centres`

| work_centre_id | work_centre_code | work_centre_name | work_centre_type | status | description | created_at | updated_at |
|---|---|---|---|---|---|---|---|
| WC-001 | CNC | CNC Machining | cnc | active | Fictional CNC machining work centre. | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| WC-002 | ASM | Assembly & Inspection | assembly | active | Fictional assembly and inspection work centre. | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |

#### Machines — `machines`

| machine_id | machine_code | machine_name | work_centre_id | machine_type | status | notes | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|
| MCH-001 | CNC-LATHE-01 | CNC Lathe 01 | WC-001 | cnc | active | Fictional CNC lathe. | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| MCH-002 | CNC-MILL-02 | CNC Mill 02 | WC-001 | cnc | active | Fictional CNC mill. | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| MCH-003 | ASM-BENCH-01 | Assembly Bench 01 | WC-002 | assembly | active | Fictional assembly bench. | 2026-12-01T09:00:00 | 2026-12-01T09:00:00 |
| MCH-004 | ASM-BENCH-02 | Assembly Bench 02 | WC-002 | assembly | maintenance | Planned maintenance on 2026-12-22. | 2026-12-01T09:00:00 | 2026-12-21T16:00:00 |

### 6.9 Machine capacity and availability — `machine_capacity`

| capacity_id | machine_id | capacity_date | shift_code | available_minutes | planned_downtime_minutes | status | notes | updated_at |
|---|---|---|---|---|---|---|---|---|
| CAP-001 | MCH-001 | 2026-12-22 | A | 480 | 0 | available | Full shift A available. | 2026-12-22T06:00:00 |
| CAP-002 | MCH-001 | 2026-12-22 | B | 480 | 0 | available | Full shift B available. | 2026-12-22T06:00:00 |
| CAP-003 | MCH-002 | 2026-12-22 | A | 420 | 60 | available | Planned preventive maintenance, 60 minutes. | 2026-12-22T06:00:00 |
| CAP-004 | MCH-002 | 2026-12-22 | B | 240 | 240 | available | Only 16:00-20:00 available. | 2026-12-22T06:00:00 |
| CAP-005 | MCH-003 | 2026-12-22 | A | 480 | 0 | available | Full shift A available. | 2026-12-22T06:00:00 |
| CAP-006 | MCH-003 | 2026-12-22 | B | 300 | 180 | available | Only 16:00-21:00 available. | 2026-12-22T06:00:00 |
| CAP-007 | MCH-004 | 2026-12-22 | A | 0 | 480 | maintenance | Full shift A maintenance. | 2026-12-22T06:00:00 |

### 6.10 Production operations — `production_operations`

| operation_id | product_id | sequence_no | operation_name | work_centre_id | run_time_minutes_per_unit | setup_minutes | notes |
|---|---|---|---|---|---|---|---|
| OP-001 | PROD-001 | 10 | CNC machining | WC-001 | 12.0 | 20 | Fictional routing step for the bracket body. |
| OP-002 | PROD-001 | 20 | Assembly and inspection | WC-002 | 5.0 | 10 | Fictional final step for the bracket. |
| OP-003 | PROD-002 | 10 | CNC turning | WC-001 | 8.0 | 15 | Fictional routing step for the turned component. |
| OP-004 | PROD-002 | 20 | Assembly and packing | WC-002 | 10.0 | 12 | Fictional final step for the assembly kit. |
| OP-005 | PROD-003 | 10 | CNC turning | WC-001 | 15.0 | 25 | Fictional single-step routing for the shaft. |

### 6.11 Production planning and scheduling

#### Production plan — `production_plans`

| plan_id | plan_date | version_no | status | generated_by | created_at | submitted_at | released_at | released_by_approver_id | supersedes_plan_id | summary |
|---|---|---|---|---|---|---|---|---|---|---|
| PP-2026-12-22-001 | 2026-12-22 | 1 | released | agent | 2026-12-22T07:20:00 | 2026-12-22T07:30:00 | 2026-12-22T08:00:00 | USR-002 | | Daily production plan for 2026-12-22 covering ORDL-001 to ORDL-004. |

#### Production plan items — `production_plan_items`

| plan_item_id | plan_id | order_line_id | product_id | operation_id | machine_id | sequence_no | quantity_planned | planned_start | planned_end | planned_minutes | status | constraint_note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPI-001 | PP-2026-12-22-001 | ORDL-001 | PROD-001 | OP-001 | MCH-001 | 10 | 25 | 2026-12-22T08:00:00 | 2026-12-22T13:20:00 | 320 | scheduled | 15 units from FGI-001; remaining 25 built. MCH-001 shift A capacity and RM-001/RM-003 available. |
| PPI-002 | PP-2026-12-22-001 | ORDL-003 | PROD-001 | OP-001 | MCH-002 | 20 | 30 | 2026-12-22T08:00:00 | 2026-12-22T14:20:00 | 380 | scheduled | MCH-002 shift A capacity 420 min; RM-001/RM-003 available. |
| PPI-003 | PP-2026-12-22-001 | ORDL-001 | PROD-001 | OP-002 | MCH-003 | 30 | 25 | 2026-12-22T13:30:00 | 2026-12-22T15:45:00 | 135 | scheduled | Assembly follows PPI-001; MCH-003 capacity available. |
| PPI-004 | PP-2026-12-22-001 | ORDL-003 | PROD-001 | OP-002 | MCH-003 | 40 | 30 | 2026-12-22T15:50:00 | 2026-12-22T18:30:00 | 160 | scheduled | Assembly follows PPI-002; uses MCH-003 shift B after 16:00. |
| PPI-005 | PP-2026-12-22-001 | ORDL-002 | PROD-002 | OP-003 | MCH-001 | 50 | 10 | 2026-12-22T16:00:00 | 2026-12-22T17:35:00 | 95 | scheduled | 10 units from FGI-002; balance 10 built. MCH-001 shift B. |
| PPI-006 | PP-2026-12-22-001 | ORDL-002 | PROD-002 | OP-004 | MCH-003 | 60 | 10 | 2026-12-22T18:30:00 | 2026-12-22T20:22:00 | 112 | scheduled | Assembly follows PPI-005; MCH-003 shift B (16:00-21:00). |
| PPI-007 | PP-2026-12-22-001 | ORDL-004 | PROD-003 | OP-005 | MCH-002 | 70 | 10 | 2026-12-22T16:00:00 | 2026-12-22T18:55:00 | 175 | scheduled | 5 units from FGI-003; balance 10 built. MCH-002 shift B. |

#### Production plan material checks — `production_plan_materials`

| plan_material_id | plan_item_id | material_id | required_qty | available_qty_at_plan | shortage_qty | allocation_status | explanation |
|---|---|---|---|---|---|---|---|
| PPM-001 | PPI-001 | RM-001 | 20.0 | 120.0 | 0.0 | allocated | 25 units x 0.80 kg = 20.0 kg; stock covers requirement. |
| PPM-002 | PPI-001 | RM-003 | 100.0 | 2000.0 | 0.0 | allocated | 25 units x 4 pcs = 100 pcs; stock covers requirement. |
| PPM-003 | PPI-002 | RM-001 | 24.0 | 120.0 | 0.0 | allocated | 30 units x 0.80 kg = 24.0 kg; stock covers requirement. |
| PPM-004 | PPI-002 | RM-003 | 120.0 | 2000.0 | 0.0 | allocated | 30 units x 4 pcs = 120 pcs; stock covers requirement. |
| PPM-005 | PPI-005 | RM-002 | 5.0 | 55.0 | 0.0 | allocated | 10 units x 0.50 kg = 5.0 kg; stock covers requirement. |
| PPM-006 | PPI-005 | RM-003 | 60.0 | 2000.0 | 0.0 | allocated | 10 units x 6 pcs = 60 pcs; stock covers requirement. |
| PPM-007 | PPI-005 | RM-004 | 1.0 | 8.0 | 0.0 | allocated | 10 units x 0.10 kg = 1.0 kg; stock covers requirement. |
| PPM-008 | PPI-007 | RM-002 | 12.0 | 55.0 | 0.0 | allocated | 10 units x 1.20 kg = 12.0 kg; stock covers requirement. |
| PPM-009 | PPI-007 | RM-004 | 0.5 | 8.0 | 0.0 | allocated | 10 units x 0.05 kg = 0.5 kg; stock covers requirement. |

### 6.12 Dispatch planning

#### Dispatch plan — `dispatch_plans`

| dispatch_plan_id | dispatch_date | version_no | status | route_name | generated_by | created_at | submitted_at | released_at | released_by_approver_id | supersedes_dispatch_plan_id | summary |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DP-2026-12-22-001 | 2026-12-22 | 1 | pending_approval | Pune City Route (Fictional) | agent | 2026-12-22T07:50:00 | 2026-12-22T07:55:00 | | | | Pune route: ORDL-005 from stock and ORDL-001 from stock plus production PPI-003. |

#### Dispatch plan items — `dispatch_plan_items`

| dispatch_item_id | dispatch_plan_id | order_line_id | product_id | quantity_planned | source | production_plan_item_id | ready_at | status | notes |
|---|---|---|---|---|---|---|---|---|---|
| DPI-001 | DP-2026-12-22-001 | ORDL-005 | PROD-002 | 50 | finished_goods | | 2026-12-22T08:00:00 | planned | 50 units allocated from FGI-002 (FGA-001). |
| DPI-002 | DP-2026-12-22-001 | ORDL-001 | PROD-001 | 40 | mixed | PPI-003 | 2026-12-22T16:30:00 | planned | 15 units from FGI-001 (FGA-003) plus 25 units from PPI-003, ending 15:45. |

### 6.13 Human approval of generated plans — `approvals`

| approval_id | plan_type | production_plan_id | dispatch_plan_id | plan_version | approver_id | decision | decision_at | comments |
|---|---|---|---|---|---|---|---|---|
| APR-001 | production | PP-2026-12-22-001 | | 1 | USR-002 | approved | 2026-12-22T07:45:00 | Approved as drafted. Material allocations verified; MCH-004 remains under maintenance. |

The dispatch plan `DP-2026-12-22-001` is still `pending_approval`; no approval row
exists for it yet. It cannot be released until an authorised approver records a
decision row for that exact dispatch plan version.

## 7. Example production planning workflow

This walkthrough uses only the fictional rows in section 6. It shows how the
schema supports the agent's planning steps and the human approval gate.

### 7.1 Starting snapshot (planning date 2026-12-22)

**Open order lines**

| Order line | Customer | Product | Ordered | FG allocated | Balance to produce | Due date |
|---|---|---|---|---:|---:|---:|---|
| ORDL-001 | CUST-001 | PROD-001 | 40 | 15 (FGA-003) | 25 | 2026-12-23 |
| ORDL-002 | CUST-001 | PROD-002 | 20 | 10 (FGA-002) | 10 | 2026-12-23 |
| ORDL-003 | CUST-002 | PROD-001 | 30 | 0 | 30 | 2026-12-24 |
| ORDL-004 | CUST-002 | PROD-003 | 15 | 5 (FGA-004) | 10 | 2026-12-24 |
| ORDL-005 | CUST-003 | PROD-002 | 50 | 50 (FGA-001) | 0 | 2026-12-22 |

**Finished-goods availability before allocation:** PROD-001 = 15, PROD-002 = 60,
PROD-003 = 5. The four active allocations consume all 80 finished units, so the
remaining demand must be produced: **55 units of PROD-001, 10 units of PROD-002
and 10 units of PROD-003**.

### 7.2 Step 1 — Finished-goods check

The agent matches order lines to `finished_goods_inventory` rows with
`stock_status = 'available'` and free quantity `on_hand_qty - reserved_qty`:

- FGI-002 has 60 units of PROD-002. 50 units go to same-day line ORDL-005
  (`FGA-001`) and 10 units go to ORDL-002 (`FGA-002`).
- FGI-001 has 15 units of PROD-001, all reserved for ORDL-001 (`FGA-003`).
- FGI-003 has 5 units of PROD-003, all reserved for ORDL-004 (`FGA-004`).

After allocating, `reserved_qty` equals `on_hand_qty` for all three FG rows, and
the balance to produce is the table in section 7.1.

### 7.3 Step 2 — BOM and raw-material check

For each production quantity, the agent reads `bom_items` and compares the
requirement with `raw_material_inventory`:

| Material | Unit | Required calculation | Total required | On hand | Covered? |
|---|---|---|---:|---:|---|
| RM-001 | kg | PROD-001: 55 x 0.80 | 44.0 | 120.0 | Yes |
| RM-002 | kg | PROD-002: 10 x 0.50; PROD-003: 10 x 1.20 | 17.0 | 55.0 | Yes |
| RM-003 | pcs | PROD-001: 55 x 4; PROD-002: 10 x 6 | 280.0 | 2000.0 | Yes |
| RM-004 | kg | PROD-002: 10 x 0.10; PROD-003: 10 x 0.05 | 1.5 | 8.0 | Yes |

The material checks are stored in `production_plan_materials` (`PPM-001` to
`PPM-009`) against the first routing operation for each lot (`PPI-001`,
`PPI-002`, `PPI-005`, `PPI-007`); every row has `shortage_qty = 0` and
`allocation_status = 'allocated'`. Follow-on assembly rows `PPI-003`,
`PPI-004` and `PPI-006` carry the same already-issued units forward and do not
repeat BOM rows. If any material were short, the affected first-operation row
would set `allocation_status = 'shortage'` and a non-zero `shortage_qty`, and
the plan would need a human decision before release.

### 7.4 Step 3 — Capacity and scheduling check

Using `production_operations`, the agent calculates each job's minutes and
assigns an active machine at the matching work centre:

| Plan item | Order line | Product | Operation | Machine | Qty | Calculation | Minutes | Planned window |
|---|---|---|---|---|---:|---|---:|---|
| PPI-001 | ORDL-001 | PROD-001 | OP-001 CNC | MCH-001 | 25 | 20 + 25 x 12 | 320 | 08:00-13:20 |
| PPI-002 | ORDL-003 | PROD-001 | OP-001 CNC | MCH-002 | 30 | 20 + 30 x 12 | 380 | 08:00-14:20 |
| PPI-003 | ORDL-001 | PROD-001 | OP-002 Assembly | MCH-003 | 25 | 10 + 25 x 5 | 135 | 13:30-15:45 |
| PPI-004 | ORDL-003 | PROD-001 | OP-002 Assembly | MCH-003 | 30 | 10 + 30 x 5 | 160 | 15:50-18:30 |
| PPI-005 | ORDL-002 | PROD-002 | OP-003 CNC | MCH-001 | 10 | 15 + 10 x 8 | 95 | 16:00-17:35 |
| PPI-006 | ORDL-002 | PROD-002 | OP-004 Assembly | MCH-003 | 10 | 12 + 10 x 10 | 112 | 18:30-20:22 |
| PPI-007 | ORDL-004 | PROD-003 | OP-005 CNC | MCH-002 | 10 | 25 + 10 x 15 | 175 | 16:00-18:55 |

**Capacity usage on 2026-12-22**

| Machine | Work centre | Shift A available | Shift B available | Planned use | Fits? |
|---|---|---:|---:|---:|---|
| MCH-001 | CNC | 480 | 480 | 320 in A, 95 in B | Yes |
| MCH-002 | CNC | 420 | 240 | 380 in A, 175 in B | Yes |
| MCH-003 | Assembly | 480 | 300 | 145 in A, 262 in B | Yes |
| MCH-004 | Assembly | 0 (maintenance) | not scheduled | 0 | Not used |

- MCH-001: PPI-001 (320 <= 480) in shift A; PPI-005 (95 <= 480) in shift B.
- MCH-002: PPI-002 (380 <= 420) in shift A; PPI-007 (175 <= 240) in shift B.
- MCH-003: PPI-003 (135) plus 10 minutes of PPI-004 fall in shift A (145 <=
  480); the remaining 150 minutes of PPI-004 plus PPI-006 (112) fall in shift B
  (262 <= 300). Jobs on the same machine do not overlap.
- MCH-004 is under `maintenance` (`CAP-007`, 0 available minutes) and is not
  assigned any work.

### 7.5 Step 4 — Draft, submit, approve and release

| Step | Time | Action | Stored result |
|---|---|---|---|
| 1 | 07:20 | Agent prepares the draft plan and items. | `PP-2026-12-22-001`, `version_no = 1`, `status = 'draft'`, `created_at = 07:20`; items `PPI-001` to `PPI-007`; material rows `PPM-001` to `PPM-009`. |
| 2 | 07:30 | Draft is submitted for human approval. | `status = 'pending_approval'`, `submitted_at = 07:30`; no `approvals` row yet. |
| 3 | 07:45 | Authorised operations manager (USR-002) reviews and approves. | `APR-001`: `plan_type = 'production'`, `production_plan_id = 'PP-2026-12-22-001'`, `plan_version = 1`, `decision = 'approved'`; plan `status = 'approved'`. |
| 4 | 08:00 | Plan is released. | `status = 'released'`, `released_at = 08:00`, `released_by_approver_id = 'USR-002'`; items become `scheduled`. |

The agent prepared and submitted the plan, but the approval row and release
metadata were created only by the human approval/release step. If the approver
had selected `rejected` or `changes_requested`, the plan could not be released,
and a revised plan would be created as a new version.

### 7.6 Replanning rule

A material change after release (for example, an order quantity change or a
machine breakdown) creates a new row such as `PP-2026-12-22-002` with
`version_no = 2`, `supersedes_plan_id = 'PP-2026-12-22-001'`, and a fresh draft
cycle. The old version moves to `superseded`; both versions remain in the
database for audit. No released version is edited in place.

## 8. Example dispatch planning workflow

This walkthrough uses the same fictional snapshot. Dispatch planning is
prepared alongside production and follows the same human approval gate.

### 8.1 Identify dispatch candidates

For dispatch date 2026-12-22, the **Pune City Route (Fictional)** serves
customers in Pune (CUST-001 and CUST-003):

| Order line | Customer | Product | Qty | Source | Readiness | In this dispatch plan? |
|---|---|---|---|---:|---|---|---|
| ORDL-005 | CUST-003 | PROD-002 | 50 | `finished_goods` (FGA-001) | Ready at 08:00 from FGI-002 | Yes — `DPI-001` |
| ORDL-001 | CUST-001 | PROD-001 | 40 | `mixed`: 15 from FGA-003 + 25 from PPI-003 | Production PPI-003 ends 15:45; ready at 16:30 | Yes — `DPI-002` |
| ORDL-002 | CUST-001 | PROD-002 | 20 | `mixed`: 10 from FGA-002 + 10 from PPI-006 | PPI-006 ends 20:22 | No — planned in a later dispatch version |
| ORDL-003 | CUST-002 | PROD-001 | 30 | `production` (PPI-002, PPI-004) | Assembly PPI-004 ends 18:30; due 2026-12-24 | No — Chennai and due later |
| ORDL-004 | CUST-002 | PROD-003 | 15 | `mixed`: 5 from FGA-004 + 10 from PPI-007 | PPI-007 ends 18:55; due 2026-12-24 | No — Chennai and due later |

### 8.2 Step 1 — Draft and submit the dispatch plan

At 07:50 the agent prepares `DP-2026-12-22-001`, version 1, with
`status = 'draft'` and two items:

- `DPI-001`: ORDL-005, 50 units, `source = 'finished_goods'`,
  `production_plan_item_id = NULL`, `ready_at = 2026-12-22T08:00:00`.
- `DPI-002`: ORDL-001, 40 units, `source = 'mixed'`,
  `production_plan_item_id = 'PPI-003'`, `ready_at = 2026-12-22T16:30:00`.
  The 40 units are covered by 15 stock units (`FGA-003`) plus 25 units from
  `PPI-003` (planned to end at 15:45).

At 07:55 the plan is submitted: `status = 'pending_approval'`,
`submitted_at = 07:55`. **No approval row exists for this dispatch plan yet.**

### 8.3 Step 2 — Human review and approval gate

The dispatch plan must follow the same gate as the production plan:

1. An authorised approver reviews the route, items, quantities, readiness times
   and any exceptions.
2. If approved, insert an `approvals` row for this exact version, for example:

   | approval_id | plan_type | production_plan_id | dispatch_plan_id | plan_version | approver_id | decision | decision_at | comments |
   |---|---|---|---|---|---|---|---|---|
   | APR-002 (example only) | dispatch | | DP-2026-12-22-001 | 1 | USR-002 | approved | 2026-12-22T08:05:00 | Pune route approved; DPI-002 waits for PPI-003 completion. |

3. Only after that row exists may the plan move to `approved` and then
   `released`, setting `released_at` and `released_by_approver_id`.
4. If the decision is `rejected` or `changes_requested`, the plan stays
   unreleased. A revised plan is created as a new `dispatch_plan_id` with
   `version_no = 2` and `supersedes_dispatch_plan_id = 'DP-2026-12-22-001'`.

`APR-002` is **not** part of the validated sample data in section 6; it is shown
only to illustrate the next step. The sample data intentionally leaves
`DP-2026-12-22-001` pending so the approval requirement is visible.

### 8.4 Step 3 — Dispatch execution

After release, dispatch items progress through their statuses:

- `DPI-001`: `planned -> ready -> dispatched` when the 50 stock units leave the
  plant.
- `DPI-002`: `planned -> ready` after `PPI-003` completes and the 15 stock
  units plus 25 produced units are staged; then `dispatched` when the vehicle
  leaves.
- If a delay occurs, the item is set to `delayed` with the reason in `notes`,
  and a new dispatch plan version is prepared if the route or quantities change.

### 8.5 Why this matches `PROBLEM.md`

- Dispatch is planned alongside production and references the exact production
  job (`PPI-003`) that must finish before dispatch.
- Stock-based quantities trace back to FG allocations (`FGA-001`, `FGA-003`).
- The dispatch plan cannot be released while `pending_approval` and without an
  explicit `approvals` row.
- No external release or customer message is implied by the agent's draft.

## 9. Data validation rules

These rules apply to synthetic data generation on Day 4, application services,
API handlers and any future agent tool that writes data.

### 9.1 Referential integrity

- Enable foreign-key enforcement in SQLite (`PRAGMA foreign_keys = ON`) for
  every connection.
- Every non-`NULL` foreign key must reference an existing parent row.
- No orphan rows: an order line must have an order and product; a BOM item must
  have a product and raw material; a plan item must have a plan, order line,
  product, operation and machine; an approval must reference exactly one plan.
- Use `ON DELETE RESTRICT`: do not hard-delete master or transaction rows.
  Cancel, release or supersede through status columns so history stays intact.
- Self-references (`supersedes_plan_id`, `supersedes_dispatch_plan_id`) must
  point to a different row, normally an earlier version for the same date.

### 9.2 Uniqueness and keys

- Every table's primary key is unique and non-`NULL`.
- `products.product_code`, `raw_materials.material_code`,
  `work_centres.work_centre_code` and `machines.machine_code` are unique.
- Order line number is unique within an order: one `(order_id, line_no)` pair
  per row.
- One BOM row per `(product_id, material_id)`; one operation per
  `(product_id, sequence_no)`; one capacity row per
  `(machine_id, capacity_date, shift_code)`.
- One production plan version per `(plan_date, version_no)`; one dispatch plan
  version per `(dispatch_date, version_no)`.
- One plan-item sequence per `(plan_id, sequence_no)`; one material check per
  `(plan_item_id, material_id)`; one dispatch item per
  `(dispatch_plan_id, order_line_id)`.
- At most one decision row per plan version (`production_plan_id` or
  `dispatch_plan_id` is unique among non-`NULL` values in `approvals`).

### 9.3 Numeric, date and status rules

- All IDs are non-empty text with the documented prefix.
- Dates are valid `YYYY-MM-DD`; date-times are valid
  `YYYY-MM-DDTHH:MM:SS` in plant local time (`Asia/Kolkata`).
- `customer_orders.due_date >= customer_orders.order_date`;
  `customer_order_lines.line_due_date` is a valid date and normally equals the
  order due date unless the customer agreed a split delivery.
- `priority` is between `1` and `5` inclusive.
- `bom_items.quantity_per_unit > 0`; `scrap_percent` is between `0` and `100`.
- `on_hand_qty`, `reserved_qty`, `reorder_level`, `available_minutes` and
  `planned_downtime_minutes` are `>= 0`.
- `reserved_qty <= on_hand_qty` for both inventory tables.
- Order quantities, allocation quantities, plan quantities and dispatch
  quantities are positive integers.
- `planned_minutes > 0` and `planned_end > planned_start`.
- Boolean columns (`is_active`) contain only `0` or `1`.
- Every status column contains only a value from its `CHECK` list in section 4.
- `machine_capacity` rows with `status IN ('maintenance', 'unavailable')` have
  `available_minutes = 0`.
- `production_plan_items.planned_minutes` equals
  `setup_minutes + run_time_minutes_per_unit * quantity_planned` (allowing
  rounding only if the application documents the rounding rule).

### 9.4 Planning rules

**Finished-goods allocations**

- The product of `finished_goods_inventory.inventory_id` must equal the product
  of `customer_order_lines.order_line_id`.
- Only inventory rows with `stock_status = 'available'` may be allocated.
- For each FG inventory row:
  `reserved_qty = SUM(quantity_allocated for allocations with status = 'allocated')`
  and must not exceed `on_hand_qty`.
- For each order line, active FG allocations plus the units planned to be
  produced for that line must not exceed the ordered quantity unless an
  explicit over-production allowance is recorded (not part of the first
  version). Count planned production **once per order-line/product lot** (for
  example at the first routing operation, which has the same quantity as the
  final operation); never sum `quantity_planned` across all routing operations,
  because operation-level rows repeat the lot quantity. In the sample, ORDL-001
  is 15 FG + 25 first-operation units = 40 and ORDL-003 is 0 FG + 30 = 30.

**BOM and raw materials**

- Material rows are recorded for the first routing operation (lowest
  `sequence_no` for the product) of each order-line/product lot. Every BOM
  material for the item's product must have exactly one
  `production_plan_materials` row there. Later routing operation rows for the
  same lot must not have separate BOM material rows, to avoid double-counting.
  In the sample, material rows exist for `PPI-001`, `PPI-002`, `PPI-005` and
  `PPI-007` (the first/only operations), not for assembly follow-ons
  `PPI-003`, `PPI-004` or `PPI-006`.
- `required_qty = quantity_planned * quantity_per_unit * (1 + scrap_percent / 100)`
  (rounded consistently, for example to two decimals).
- `shortage_qty = MAX(0, required_qty - available_qty_at_plan)`.
- `allocation_status = 'allocated'` requires `shortage_qty = 0`;
  `allocation_status = 'shortage'` requires `shortage_qty > 0`.
- For each material across a plan version, the sum of `required_qty` for
  `allocated` rows should not exceed `raw_material_inventory.on_hand_qty` minus
  `reserved_qty` for the location used. A plan that cannot satisfy this must
  mark the affected rows as `shortage` or `pending` and require human review.
- The sample scenario totals check:
  - RM-001: 44.0 kg required <= 120.0 kg on hand.
  - RM-002: 17.0 kg required <= 55.0 kg on hand.
  - RM-003: 280.0 pcs required <= 2000.0 pcs on hand.
  - RM-004: 1.5 kg required <= 8.0 kg on hand.

**Routing, machines and capacity**

- A production plan item's `product_id` must equal the order line's product.
- Its `operation_id` must belong to `product_id`.
- Operation rows for the same order-line/product lot must share one
  `quantity_planned` and respect routing precedence: a later `sequence_no` must
  start on or after the preceding operation for that lot ends.
- Its `machine_id` must be `active`, and the machine's work centre must equal
  the operation's work centre; `machine_type` must match `work_centre_type`.
- A `retired` or `maintenance` machine must not receive new plan items.
- `planned_start` and `planned_end` must fall on the plan's `plan_date` (or a
  documented overnight window for shifts that cross midnight).
- No two non-cancelled, non-blocked plan items on the same machine may overlap
  in time.
- For each machine and shift, the sum of planned minutes on that machine within
  that shift must not exceed `machine_capacity.available_minutes` for an
  `available` capacity row. The sample scenario fits all limits (section 7.4).
- `production_plans.plan_date` and `dispatch_plans.dispatch_date` must be
  valid dates for the single-plant, daily horizon in the first version.

**Dispatch planning**

- A dispatch plan item's `product_id` must equal the order line's product.
- `quantity_planned` must be positive and must not exceed the quantity
  available for that order line: active FG allocation, plus (for `production`
  or `mixed`) the `quantity_planned` of the linked producing job — normally the
  final routing operation in the referenced production plan version.
- `source = 'finished_goods'` requires `production_plan_item_id IS NULL`.
- `source = 'production'` or `'mixed'` requires a non-`NULL`
  `production_plan_item_id`; it should reference the final routing operation
  that produces the quantity (for example `PPI-003` in `DPI-002`), not an
  earlier machining step.
- `ready_at` for a `production` or `mixed` item must be on or after the linked
  production item's `planned_end`.
- For a `mixed` item, the documented split between FG allocation and production
  quantity must add up to `quantity_planned` (for example, `DPI-002`: 15 + 25 =
  40).
- A dispatch plan may cover only order lines whose product/customer/route matches
  the plan's stated route; this is an application rule.

### 9.5 Approval safety rules

- A plan in `draft` or `pending_approval` has **no** `approvals` row.
- `pending_approval` requires `submitted_at` to be set; `draft` has it `NULL`.
- A plan may move to `approved` only if an `approvals` row exists for that exact
  plan ID and `plan_version`, with `decision = 'approved'`, referencing an
  active approver.
- A plan in `rejected` or `changes_requested` must have the matching decision
  row and must not have `released_at` or `released_by_approver_id`.
- A plan in `released` must have `released_at` and
  `released_by_approver_id`, and the approver must be active.
- `released_at` must be on or after the approved `decision_at`.
- No plan may be set to `released` by the agent. Only an authorised human
  action (or a human-triggered release endpoint after approval) may set release
  metadata.
- A material change to a released plan creates a new version; the previous
  version becomes `superseded` and remains queryable.
- `approvals.plan_version` must equal the referenced plan's `version_no`.

### 9.6 Synthetic data and privacy

- No real customer names, employees, phone numbers, email addresses, addresses,
  order books, prices or production records.
- All person/company names in sample or generated data must be clearly
  fictional; emails must use `.example` (or another reserved example domain);
  phone numbers must use obviously fictitious sequences.
- Do not store API keys, passwords, tokens or credentials in any table or seed
  file.
- Keep generated data reproducible with a documented random seed in Day 4.
- Do not modify raw datasets or `data/sample.json` without understanding that
  it is currently the template demo file; Day 4 will create the SMB-19 synthetic
  dataset separately.

### 9.7 Validation checklist for Day 4 data generation

Before generated data is accepted:

1. Run foreign-key orphan checks for every relationship in section 5.1.
2. Check every `UNIQUE` constraint and every `CHECK` constraint.
3. Verify all BOM requirements against inventory and confirm the expected
   shortage or coverage status.
4. Verify every plan item's work centre, machine type, operation product and
   time window.
5. Verify cumulative planned minutes per machine/shift against
   `machine_capacity.available_minutes`.
6. Verify FG reserved quantities equal the sum of active allocations.
7. Verify dispatch item sources, linked production items and readiness times.
8. Verify approval invariants: no release without approval; one decision per
   version; no approval for pending plans; rejected/changes-requested plans not
   released.
9. Check that all names, emails and phone numbers are obviously fictional.
10. Record the actual validation counts and results; do not claim checks that
    were not run.

## 10. Future extensions

None of the items below are part of Day 3 or the first-version scope. They are
listed so later design can add them without breaking the core relationships.

| Extension | Potential change |
|---|---|
| BOM versioning and effectivity | Add `bom_versions` or effective-date columns so a product can have different BOMs over time. |
| Multi-level BOMs / subassemblies | Allow products to be components of other products and explode requirements through multiple levels. |
| Scrap and yield tracking | Replace the simple `scrap_percent` allowance with operation-level yield or measured scrap. |
| Alternate materials and substitutions | Add an approved-substitute table with conversion factors and priority. |
| Shift calendars, holidays and maintenance windows | Add a calendar table and time-window availability instead of one row per shift. |
| Lot/batch and serial tracking | Add material lots, FG batches and expiry/quality status. |
| Multiple plants and warehouses | Add `plant_id` / `site_id` to master data, inventory, capacity and plans. |
| Transfers and reservations | Add stock transfer and hard reservation records for RM and FG. |
| Partial shipments and backorders | Track dispatched quantity per line and remaining backorder quantity across dispatch versions. |
| Costing and pricing | Add cost/price tables only if the project scope later includes them; currently out of scope. |
| Procurement integration | Add purchase requisitions/orders only if scope expands; currently out of scope. |
| ERP / inventory integration | Add external-system IDs, sync timestamps and idempotent import jobs. |
| Authentication and RBAC | Add real user identity, roles, sessions and audit logs; the synthetic `approvers` table stores no credentials. |
| Approval audit log | Add an append-only event log for every status change, edit and release action. |
| Plan explanations and agent traces | Store structured explanations and tool-call references alongside plan items and material checks. |
| Actual-versus-plan tracking | Record actual start/end, completed quantity, downtime reasons and dispatch times for later learning. |
| Evaluation scenarios | Add scenario fixtures for shortages, capacity conflicts, replanning and approval rejection. |

---

*Prepared for the Ziro.digital SMB-19 internship review. This Day 3 document
defines a synthetic data model only; it does not implement application features
and makes no business-performance claims.*
