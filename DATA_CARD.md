# Data Card — SMB-19 Synthetic Manufacturing Dataset

> **Fictional data notice:** Every company, person, email address, phone
> number, address, product, quantity, date and identifier in this dataset is
> synthetic and fictional. Names and companies carry a `(Fictional)` marker,
> email addresses use `.example`, and phone numbers use the reserved shape
> `+91-00000-xxxxx`. No real customer, supplier, employee or business record is
> included.

## 1. Overview

This is the Day 4 synthetic dataset for **SMB-19, Production & Dispatch
Planning Agent**. It models one fictional Indian precision-manufacturing plant
over a short planning calendar, using the 20-table relational schema defined in
[`DATA_SCHEMA.md`](DATA_SCHEMA.md).

- **What the data represents:** Customers, customer orders and lines, finished
  products, single-level bills of materials (BOM), raw-material and
  finished-goods stock, stock allocations, work centres, machines, machine
  capacity by shift, production operations, production plans and plan items,
  material checks, dispatch plans and items, approvers and approval decisions.
- **Size:** **448 rows across 20 CSV tables**, plus one JSON provenance
  manifest.
- **Primary planning date:** `2026-12-22`.
- **Calendar covered:** `2026-12-21` to `2026-12-26`.
- **Real data?** **No.** Every record is fake, including all names, dates,
  quantities, identifiers and free text.
- **Schema source of truth:** [`DATA_SCHEMA.md`](DATA_SCHEMA.md). No table,
  column, enum or monetary field was added to that schema.

The dataset is intentionally not a uniform random sample: it is a curated set
of linked operating scenarios that exercises normal flow, versioning, shortages,
maintenance, stock holds, rejection, approval-without-release, cancellation and
mixed stock/production supply.

## 2. Purpose and Intended Use

The dataset exists to let the SMB-19 agent be developed, demonstrated and
tested safely before it touches a real factory's systems.

**Intended uses**

- Develop and test order-intake, finished-goods allocation, BOM/material
  checking, capacity checking, production scheduling, dispatch planning and
  explanation logic.
- Exercise the human-approval workflow with realistic draft, pending, approved,
  rejected, changes-requested, released, superseded and cancelled examples.
- Provide deterministic fixtures for offline demos, future tool tests and
  evaluation conversations without an LLM key or network access.
- Demonstrate end-to-end traceability from an order line through stock,
  production operations, material checks, plan versions and dispatch.
- Show constraint cases (for example, a raw-material shortage and unavailable
  machine capacity) that the agent must explain rather than hide.

**Not intended for**

- Training or evaluating real demand forecasts, prices, supplier performance or
  financial models.
- Contacting any person or organisation. All contact data is reserved-synthetic.
- Representing a real factory's actual capacity, stock, orders or approved
  plans.
- Production use without replacing this synthetic data with governed real data
  and revalidating it.

## 3. Methodology

1. **Schema-driven setup.** `scripts/validate_data.py` holds the column order,
   primary keys, nullable columns, enums and 31 foreign-key relationships
   transcribed from `DATA_SCHEMA.md`. The generator imports this metadata.
2. **Curated Indian manufacturing context.** The plant, product catalogue, raw
   materials, BOMs, routing operations, work centres, machines, cities, states,
   postal codes and industrial estates are scripted fictional templates.
3. **Seeded Faker enrichment for selected text.** `Faker("en_IN")` supplies
   fictional company names, contact and approver names, and building/street
   components used in customer notes. Curated, reserved-format email addresses
   and phone numbers are used instead of Faker contact details.
4. **Scripted, deterministic planning scenarios.** All IDs, dates, quantities,
   statuses, schedules, capacity rows, calculations and scenario narratives are
   authored in Python templates. They are not randomly generated.
5. **Optional LLM pass.** Narrative fields can optionally be rewritten through
   the existing `app.llm` configuration when `--use-llm` is supplied. This is
   off by default and was **not used** for the delivered dataset (see section 5).
6. **WRITE → VALIDATE.** The generator writes UTF-8 CSV files and
   `data/generation_manifest.json`, then immediately runs the independent
   validator over the written output and exits non-zero if any check fails.
7. **Scenario design.** The six-day calendar was built to include:
   - a historical released production and dispatch day (`2026-12-21`);
   - a superseded and then released primary production plan version
     (`PP-2026-12-22-001` → `PP-2026-12-22-002`);
   - a superseded and then pending-approval primary dispatch version
     (`DP-2026-12-22-001` → `DP-2026-12-22-002`);
   - a draft plan with a blocked lot caused by a brass-bushing shortage
     (`PP-2026-12-23-001`, `ORDL-012`, `RM-008`);
   - a rejected plan (`PP-2026-12-24-001`), an approved plan not yet released
     (`PP-2026-12-25-001`), and a cancelled draft (`PP-2026-12-26-001`);
   - matching dispatch cases: draft, rejected, approved-not-released and
     cancelled;
   - active, hold and quarantine finished-goods stock; partial allocation;
     hold/on-hold orders; an inactive customer, product and material; retired
     and maintenance machines; and unavailable/maintenance capacity shifts.

No external datasets, live APIs, real customer lists or real company data were
used.

## 4. Faker Configuration and Seed

| Setting | Value |
|---|---|
| Library | Faker `40.83.0` in the Day 1 environment |
| Locale | `en_IN` |
| Default seed | `42` (also used for the delivered files) |
| Seeding controls | `Faker.seed(seed)`, `fake.seed_instance(seed)` and `random.Random(seed)` |
| CLI seed override | `--seed <integer>` (default `42`) |
| Output encoding | UTF-8, comma-separated CSV with LF line endings |

**Where Faker `en_IN` is used**

- `customers.customer_name` — fictional company name plus `(Fictional)`.
- `customers.contact_name` — fictional person name plus `(Fictional)`.
- `customers.notes` — building/plot and street-name components embedded in the
  fictional Indian address sentence.
- `approvers.full_name` — fictional person name plus `(Fictional)`.
- `approvers.email` — deterministic email local slug derived from the Faker
  person name, under `@smb19-fictional.example`.

**Where Faker is not used**

- Cities, states, postal codes and industrial-estate names are curated Indian
  profiles.
- Customer email addresses use the reserved shape
  `orders@customer-NNN-fictional.example`; phone numbers use
  `+91-00000-xxxxx`.
- All IDs, dates, quantities, capacities, statuses, schedules, material
  calculations, inventory balances, approval decisions and other free text are
  scripted in deterministic templates.
- `generation_manifest.json` records this field-source mapping.

**Reproducibility:** Re-running the default offline command produced
byte-identical output for all 20 CSVs and `generation_manifest.json` in this
environment. Faker's provider data can vary between major Faker versions even
with the same seed, so install the pinned environment in `requirements.txt`
when byte-for-byte reproducibility matters. Changing `--seed` changes Faker
names/address components; it does **not** regenerate the curated planning
scenario or structured values.

## 5. LLM Usage and Offline Fallback

### Actual run for this dataset

**No LLM call was made.** The delivered files were generated by the default
offline mode:

```powershell
.\.venv\Scripts\python.exe scripts\generate_data.py
```

The environment used for Day 4 had no `.env`, no `LLM_MODEL`, no provider
package installed for a live model, and no API key. The manifest therefore
records:

- `generation_mode`: `offline_faker_template_fallback`
- `llm_enrichment.requested`: `false`
- `llm_enrichment.used`: `false`
- `llm_enrichment.fields_enriched`: `0`
- `llm_enrichment.candidate_fields`: `48`

There are **zero LLM-authored field values** in this dataset. All 48 candidate
free-text fields come from deterministic script templates.

### Optional `--use-llm` path (implemented, not exercised live)

The generator supports opt-in enrichment:

```powershell
.\.venv\Scripts\python.exe scripts\generate_data.py --use-llm
```

- It loads `.env` through the existing `python-dotenv` pattern and calls
  `app.llm.get_llm()` with a `HumanMessage`; it does not hardcode or print
  credentials.
- It would rewrite **only narrative text** in these five fields (48 rows in the
  current dataset):
  - `products.description`
  - `customer_orders.notes`
  - `production_plans.summary`
  - `dispatch_plans.summary`
  - `approvals.comments`
- No IDs, dates, quantities, statuses, schedules, material checks, inventory
  balances or approval invariants are changed by the LLM pass.
- **Prompt summary:** rewrite each supplied free-text field as a concise
  Indian-English manufacturing description/note; preserve every fictional
  marker, ID, quantity, date and status; do not invent facts; return only a JSON
  object mapping the supplied keys to strings.
- Each returned value is accepted only if it is a non-empty string of at most
  600 characters and still contains `fictional` (case-insensitive). Unknown
  keys and unusable values are ignored.
- Missing `LLM_MODEL`, missing provider package, provider errors, invalid JSON,
  a non-object response or zero usable values all fall back to the deterministic
  templates. The manifest records the fallback reason.
- A smoke test of `--use-llm` to a temporary output directory returned
  `requested=True`, `used=False` with reason
  `LLM_MODEL is not configured (empty or missing .env); deterministic fallback used.`
  The temporary directory was removed.

If a future run with a configured provider succeeds, the manifest will report
`generation_mode: llm_enriched_with_faker_fallback`, `used: true` and the number
of enriched fields. Such a run must be reviewed and its output revalidated
before being treated as the canonical dataset.

### Field-source summary

| Data element | Source in delivered dataset |
|---|---|
| Customer/approver names, company names, address components | Faker `en_IN`, seed 42 |
| All IDs, dates, quantities, capacities, schedules, statuses and calculations | Scripted deterministic templates |
| Cities, states, PINs, industrial estates, contact email/phone shapes | Curated fictional templates |
| Products, BOM, materials, work centres, machines, routings | Curated fictional templates |
| All free-text descriptions, notes, summaries, explanations, comments | Deterministic templates (LLM eligible only if `--use-llm` succeeds) |

## 6. Files Delivered

All data files are in `data/`. Each CSV is UTF-8, has a header row, uses commas
and LF line endings, and uses empty strings for optional/absent values.

| File | Purpose | Rows |
|---|---|---:|
| `data/customers.csv` | Fictional customer master | 12 |
| `data/customer_orders.csv` | Customer order headers | 16 |
| `data/customer_order_lines.csv` | Order product lines | 22 |
| `data/products.csv` | Finished-goods product master | 9 |
| `data/bom_items.csv` | Single-level BOM lines | 31 |
| `data/raw_materials.csv` | Raw-material master | 10 |
| `data/raw_material_inventory.csv` | Raw-material stock by location | 12 |
| `data/finished_goods_inventory.csv` | Finished-goods stock by location | 13 |
| `data/finished_goods_allocations.csv` | Reservations of FG stock to order lines | 14 |
| `data/work_centres.csv` | CNC, assembly and finishing work centres | 4 |
| `data/machines.csv` | Machine master | 9 |
| `data/machine_capacity.csv` | Shift capacity and downtime by machine/date | 144 |
| `data/production_operations.csv` | Per-product routing operations | 16 |
| `data/production_plans.csv` | Versioned production plan headers | 7 |
| `data/production_plan_items.csv` | Scheduled routing operations per plan | 33 |
| `data/production_plan_materials.csv` | BOM material checks and shortages | 61 |
| `data/dispatch_plans.csv` | Versioned dispatch plan headers | 7 |
| `data/dispatch_plan_items.csv` | Dispatch lines with source and readiness | 14 |
| `data/approvers.csv` | Fictional human approvers | 5 |
| `data/approvals.csv` | Human decisions on plan versions | 9 |
| `data/generation_manifest.json` | Seed, locale, currency convention, model mode, field sources and counts | — |
| **Total** | **20 CSV tables** | **448** |

Other relevant files:

- `scripts/generate_data.py` — generator, optional LLM hook, manifest writer
  and validation entry point.
- `scripts/validate_data.py` — schema metadata, shared validator and standalone
  validation CLI.
- `data/README.md` — data-folder policy and navigation.
- `data/sample.json` — **untouched template demo asset**, not part of this
  SMB-19 dataset.
- `DATA_SCHEMA.md` — Day 3 schema design; unchanged by Day 4.

## 7. Schemas and Record Counts

The exact column names and order match `DATA_SCHEMA.md` section 4. The table
below summarises each file's primary key and role.

| Table / file | Primary key | Rows | Domain and role |
|---|---|---:|---|
| `customers` | `customer_id` (`CUST-###`) | 12 | Fictional customers across 11 Indian cities; 11 active, 1 inactive. |
| `customer_orders` | `order_id` (`ORD-2026-###`) | 16 | Order headers with priority 1–5, dates and mixed statuses. |
| `customer_order_lines` | `order_line_id` (`ORDL-###`) | 22 | Ordered products and quantities; links orders, products, stock, plans and dispatch. |
| `products` | `product_id` (`PROD-###`) | 9 | Eight active finished products plus one inactive legacy product. |
| `bom_items` | `bom_item_id` (`BOM-###`) | 31 | Single-level material quantities and scrap percentages per product. |
| `raw_materials` | `material_id` (`RM-###`) | 10 | Nine active materials plus one inactive legacy material. |
| `raw_material_inventory` | `inventory_id` (`RMI-###`) | 12 | Raw-material lots by store, with on-hand, reserved and reorder quantities. |
| `finished_goods_inventory` | `inventory_id` (`FGI-###`) | 13 | FG bins by location and stock status: 10 available, 2 hold, 1 quarantine. |
| `finished_goods_allocations` | `allocation_id` (`FGA-###`) | 14 | Allocations to order lines: 12 active, 1 released, 1 cancelled. |
| `work_centres` | `work_centre_id` (`WC-###`) | 4 | CNC machining, CNC turning, assembly/testing and finishing/packing. |
| `machines` | `machine_id` (`MCH-###`) | 9 | 7 active, 1 maintenance (`MCH-009`), 1 retired (`MCH-003`). |
| `machine_capacity` | `capacity_id` (`CAP-###`) | 144 | 8 non-retired machines × 6 dates × 3 shifts; 81 available, 43 unavailable, 20 maintenance. |
| `production_operations` | `operation_id` (`OP-###`) | 16 | Routing operations for all nine products, including legacy product `PROD-009`. |
| `production_plans` | `plan_id` (`PP-YYYY-MM-DD-###`) | 7 | Versioned production headers; released (2), superseded (1), draft (1), rejected (1), approved (1), cancelled (1). |
| `production_plan_items` | `plan_item_id` (`PPI-###`) | 33 | Scheduled operations across plans; covers planned, scheduled, in_progress, completed, blocked and cancelled. |
| `production_plan_materials` | `plan_material_id` (`PPM-###`) | 61 | BOM requirement checks attached to the first operation of each planned lot. |
| `dispatch_plans` | `dispatch_plan_id` (`DP-YYYY-MM-DD-###`) | 7 | Versioned dispatch headers; released (1), superseded (1), pending_approval (1), draft (1), rejected (1), approved (1), cancelled (1). |
| `dispatch_plan_items` | `dispatch_item_id` (`DPI-###`) | 14 | Dispatch lines with source `finished_goods`, `production` or `mixed`; statuses dispatched, planned, cancelled and ready. |
| `approvers` | `approver_id` (`USR-###`) | 5 | Four active and one inactive fictional approver. |
| `approvals` | `approval_id` (`APR-###`) | 9 | 5 approved, 2 changes_requested, 2 rejected decisions linked to production or dispatch versions. |

**Total: 448 rows across 20 tables.**

**Status coverage notes (actual files):**

- All 7 `customer_orders.status` values and all 7
  `customer_order_lines.status` values are present.
- All 6 `production_plan_items.status` values are present.
- All 3 `approvals.decision` values, all 3
  `finished_goods_inventory.stock_status` values, all 3 `machines.status`
  values and all 3 `machine_capacity.status` values are present.
- Production plans do not contain a `pending_approval` or `changes_requested`
  header example; `changes_requested` appears as an approval decision on a plan
  version whose header later became `superseded`.
- Dispatch plans do not contain a `changes_requested` header example; the same
  superseded-version pattern is used instead.
- Dispatch plan items do not contain a `delayed` example.

## 8. Data Types, Units and Calculation Conventions

All CSV values are serialised as text per `DATA_SCHEMA.md`; the descriptions
below define their semantic types.

| Concept | Representation |
|---|---|
| Dates | `YYYY-MM-DD` |
| Date-times | `YYYY-MM-DDTHH:MM:SS`, local plant/IST-style wall time without offset suffix |
| Identifiers and codes | Uppercase prefixed text, e.g. `CUST-001`, `ORD-2026-001`, `PP-2026-12-22-002` |
| Integer counts | Order line numbers, priorities, version numbers, sequence numbers, unit quantities, capacity minutes, `is_active` (`0`/`1`) |
| Decimal quantities | BOM `quantity_per_unit`, `scrap_percent`, raw-material stock quantities, operation run times, material `required_qty`, `available_qty_at_plan`, `shortage_qty` (written to two decimals where decimal) |
| Material units | `unit_of_measure` on raw materials/products: `kg`, `pcs`, `set`, `L` |
| Time unit | Minutes for `setup_minutes`, `run_time_minutes_per_unit`, `planned_minutes`, `available_minutes`, `planned_downtime_minutes` |
| Shift codes | `A` = 08:00–16:00, `B` = 16:00–00:00, `C` = 00:00–08:00; each shift is 480 minutes |
| Empty values | Empty CSV string for nullable fields such as `notes`, `summary`, `released_at`, `released_by_approver_id` |

**Important calculation rules**

- **Operation duration:**
  `planned_minutes = round(setup_minutes + run_time_minutes_per_unit × quantity_planned)`
  and `planned_end = planned_start + planned_minutes`.
- **Material requirement:**
  `required_qty = round2(quantity_planned × quantity_per_unit × (1 + scrap_percent / 100))`.
- **Net uncommitted raw-material availability:**
  `available_qty_at_plan` is the material's net stock across **all** inventory
  locations at plan time:
  `sum(on_hand_qty − reserved_qty)` over rows of
  `raw_material_inventory` for that material. It is a planning snapshot, not a
  sequentially decremented balance across different plan rows or versions.
- **Shortage:**
  `shortage_qty = round2(max(0, required_qty − available_qty_at_plan))`.
  Rows with a positive shortage have `allocation_status = shortage`; rows with
  no shortage are `allocated` in this dataset.
- **Allocation capacity check:** within any one plan, the sum of
  `required_qty` for rows marked `allocated` for a material does not exceed that
  material's net uncommitted availability. Across versions, the check is
  per-plan rather than cumulative.
- **Finished-goods reservation:** for each FG inventory row, `reserved_qty`
  equals the sum of `quantity_allocated` on active (`allocated`) allocation rows
  pointing to that inventory row. Hold/quarantine stock is never newly
  allocated by an active allocation.
- **Routing precedence:** for each planned order-line/product lot, operations
  follow the product's `sequence_no` order and `planned_start` of a later
  operation is not earlier than `planned_end` of the previous one.
- **Capacity:** active plan items stay within one shift window, do not overlap
  on the same machine, and total machine usage per shift does not exceed
  `available_minutes` on an `available` capacity row. Retired machine `MCH-003`
  has no capacity rows and is never scheduled.
- **Dispatch sourcing:** `finished_goods` items do not link a production item
  and cannot exceed the line's active FG allocation; `production` and `mixed`
  items link to the final routing operation of a released production plan and
  respect operation completion time and quantity.
- **No monetary fields:** `DATA_SCHEMA.md` section 2.2 intentionally excludes
  prices, costs and amounts, so this dataset has no monetary column and no
  currency amount values.

## 9. Indian Manufacturing Context and Currency

- **Setting:** a fictional single-plant Indian precision-engineering SME
  (`SMB-19 Fictional Precision Works`, recorded in `generation_manifest.json`) making
  machined brackets, shafts, housings, kits, flanges and mounting plates from
  aluminium, carbon steel and stainless steel, with fasteners, powder coat,
  seals, bushings, grease sachets and export cartons.
- **Customers and locations:** twelve fictional customers across Pune, Chennai,
  Hyderabad, Bengaluru, Mumbai, Coimbatore, Ahmedabad, Vijayawada, Jaipur,
  Kochi and Visakhapatnam. Each customer row has an Indian state and a
  fictional address in `customers.notes` (because `DATA_SCHEMA.md` has no
  separate address columns). Estate/area names include fictionalised references
  to MIDC, Ambattur, Balanagar, Peenya, Chakan, SIDCO, Vatva GIDC, Auto Nagar,
  Vishwakarma and Kalamassery.
- **Manufacturing terminology:** CNC machining and turning, assembly and
  pressure testing, finishing and packing, shifts A/B/C, BOM scrap allowances,
  raw-material stores, FG stores, hold/quarantine areas, e-way bill and
  industrial-estate delivery notes appear as fictional operating context.
- **Currency convention:** **INR (₹)** is the project currency convention and is
  recorded in `generation_manifest.json` as `"currency": "INR (₹)"` with
  `"monetary_columns_in_schema": false`. No prices, costs, invoice amounts,
  taxes or foreign-currency values are fabricated. The validator confirms there
  are no monetary columns and no `$`, `€` or `£` symbols in any value.
- **Privacy-preserving Indian formats:** emails are under `.example`; telephone
  numbers use the reserved synthetic pattern `+91-00000-xxxxx`. No real GSTIN,
  PAN, bank account, UPI ID, Aadhaar number or personal contact detail is
  present.

## 10. Quality Checks and Validation Results

**Final validation result:**

```text
Dataset validation: PASS
Tables: 20  Rows: 448  Checks: 23164  Errors: 0
```

The validation was run both automatically at the end of
`scripts/generate_data.py` and independently with
`scripts/validate_data.py`.

| Validation group | Checks | What it covers |
|---|---:|---|
| `files_and_columns` | 10,749 | All 20 files exist, headers match schema order exactly, primary keys are present/prefixed/unique, required fields are non-empty, nullable fields behave correctly, enum values are valid, date-times/dates parse |
| `uniqueness` | 401 | Primary-key uniqueness plus composite uniques such as product/material code, order line number, BOM product+material, inventory material/product+location, capacity machine+date+shift, routing product+sequence, plan date+version, plan item sequence, plan material item+material, dispatch plan date+version, dispatch item plan+order line |
| `types_and_checks` | 1,436 | Priorities 1–5, positive quantities/line numbers/version numbers, numeric non-negativity, reservation ≤ on-hand, date ordering, capacity arithmetic (available + downtime ≤ 480 and status consistency), schedule end after start, BOM scrap bounds, shortage/allocation consistency, dispatch source/production-item rules and approver flags |
| `referential_integrity` | 760 | All 31 declared foreign keys resolve to parent rows; nullable FKs are allowed only where documented; self-references never point to the same row |
| `master_and_inventory` | 147 | Machine type matches work-centre type, operations use active work centres, allocations match product and available stock, FG `reserved_qty` reconciles to active allocations, order/line status relationships, demand cover does not exceed ordered quantity |
| `production_planning` | 748 | Plan version chains and supersession, status/release/approval metadata, operation belongs to product, machine belongs to operation work centre, planned-minutes formula, shift fit/precedence/no machine overlap/capacity usage, complete routing per lot, BOM checks on first operation only, material formula and shortage, plan allocation ≤ net availability, revised version preserves lot quantities |
| `dispatch_planning` | 164 | Dispatch version chains, status/approval metadata, item product and quantity validity, readiness on dispatch date, FG-source allocation cover, production/mixed linkage to final operation of a released production plan, ready time after production end, preserved line/quantity/source signature across versions |
| `approvals` | 84 | Exactly one plan reference matching `plan_type`, plan version match, active approver, decision timing, status/decision consistency, one approval row per decided version, no approval row for draft/pending/cancelled versions |
| `privacy_and_currency` | 8,675 | Manifest consistency, no monetary columns, no `$`/`€`/`£`, fictional markers on names/companies and all free text, `Fictional address:` in customer notes, `.example` emails, `+91-00000-xxxxx` phones, no secret-like patterns |

**Other verification evidence**

- **Deterministic rerun:** a second default run produced byte-identical hashes
  for all 20 CSVs and `generation_manifest.json`.
- **LLM fallback smoke check:** `--use-llm` with no configured `LLM_MODEL`
  returned `requested=True`, `used=False` and fell back to deterministic
  templates with a clear manifest reason.
- **LLM hook check (mock client, no network):** a mocked `app.llm` response
  confirmed that an eligible field updates only when the value is valid and
  retains a fictional marker, that unmarked text is rejected, and that the
  resulting dataset still passes all validation checks. No live provider call
  was made.
- **Existing project tests:** `python -m pytest -q` → `14 passed`.
- **Environment check:** `python scripts/check_env.py` → `PASS` (the expected
  warning that `.env` is absent; offline mode is supported).

**Selected scenario checks represented in the data**

- `ORDL-012` (`PROD-008`, quantity 24) in draft `PP-2026-12-23-001` has an
  `RM-008` requirement of 24.00 against 18.00 net available, giving a 6.00
  shortage and blocked operation items.
- `PP-2026-12-22-001` is superseded after a `changes_requested` decision;
  `PP-2026-12-22-002` is the released version and carries the approved decision.
- `DP-2026-12-22-002` is `pending_approval` with no approval row, while
  `DP-2026-12-22-001` is superseded and has a `changes_requested` decision.
- `PP-2026-12-25-001` and `DP-2026-12-25-001` are approved but not released;
  their `released_at` and `released_by_approver_id` are empty.
- `MCH-009` is in maintenance for every shift; `MCH-003` is retired with no
  capacity rows. On `2026-12-22` shift A, `MCH-007` and `MCH-005` have
  zero-available maintenance capacity, and the released plan does not schedule
  them.
- `FGI-002` and `FGI-012` are on hold, `FGI-011` is in quarantine, and
  `PROD-009`, `CUST-011` and `RM-010` are inactive.
- `ORD-2026-011` is cancelled and its former reservation `FGA-013` is
  cancelled; `ORD-2026-006` has stock-only dispatch items with a pending plan;
  historical `ORDL-002` demonstrates mixed stock + production supply.

## 11. Privacy, Fictional-Data Safeguards and Limitations

- **No real data:** all 448 rows are synthetic. No real customer, supplier,
  employee, factory, address, phone number, email address, order or plan was
  copied into the dataset.
- **Obvious fictional markers:** company names, contact names and approver
  names end with `(Fictional)`. Every populated free-text field contains
  `Fictional` or `fictional`. Customer notes include `Fictional address:`.
- **Reserved contact shapes:** emails use `.example` domains; phone numbers use
  `+91-00000-xxxxx`. These cannot route to real inboxes or real phone lines.
- **No credentials:** no API keys, tokens, passwords or secrets are stored in
  the data, manifest or scripts. `.env` is not created or read in offline mode.
- **Privacy limitation:** the fictional markers make the data less natural than
  real records and make it unsuitable as a realism benchmark for entity
  resolution, address validation, phone parsing or spam/contact tooling.
- **Coincidental resemblance:** Faker `en_IN` generates synthetic names and
  company-like names; any resemblance to a real entity is coincidental and is
  explicitly labelled fictional.

## 12. Known Limitations and Gaps vs. Real Data

1. **Small curated sample, not a statistical distribution.** 448 rows over six
   planning dates and one plant cannot represent long-run demand seasonality,
   customer mix, machine failure rates or inventory distributions.
2. **Scripted scenario, not random simulation.** Structured values and scenario
   outcomes are authored. Changing `--seed` alters Faker text fields but not the
   structured planning scenario.
3. **Schema scope is deliberately narrow.** It follows `DATA_SCHEMA.md`: one
   plant, a single planning day as the primary view, single-level BOMs, no
   purchase orders, supplier lead times, multi-level assemblies, alternate
   routings, lot/serial genealogy, quality inspection lots, labour constraints,
   overtime, holidays, invoicing, taxes or prices/costs.
4. **No monetary data.** Because the schema excludes prices and costs, the
   dataset cannot test cost optimisation, margin checks or invoice amounts.
   INR (₹) is recorded only as the currency convention for future compatibility.
5. **Snapshot material availability.** `available_qty_at_plan` is net
   uncommitted stock summed across all locations and is repeated as a snapshot
   for each material row. It is not location-specific, reservation-aware per
   planned item, or time-phased, and the same snapshot is not decremented
   sequentially across plan items. Per-plan allocated totals are checked against
   the snapshot, but cross-plan consumption is not simulated.
6. **Capacity model is simplified.** Capacity is 480-minute shifts A/B/C for
   each non-retired machine; there is no shift-C production, overtime, operator
   skill matrix, changeover sequence optimisation or travel time. `MCH-003` has
   no capacity rows because it is retired.
7. **Incomplete status demonstrations.** As noted in section 7, no production
   plan header is in `pending_approval` or final `changes_requested`, no dispatch
   plan header is in `changes_requested`, and no dispatch item is `delayed`.
   `changes_requested` is represented on superseded versions through the
   approval decision. The dataset should not be treated as exhaustive for every
   allowed enum combination.
8. **Historical allocation state.** Dispatched historical lines retain active
   allocation rows (for example `FGA-002`, `FGA-003`, `FGA-004`) without a
   `released_at`, matching the schema's allocation-status representation. A
   real warehouse system would also record physical shipment and stock
   deduction events, which are outside this schema.
9. **Faker version sensitivity.** Exact names/address components depend on the
   installed Faker provider data. The delivered hashes are reproducible in the
   documented environment; another Faker version may produce different text
   with the same seed.
10. **Optional LLM path is untested against a live provider.** It was
    implemented and checked with fallback and a mocked client only; no real
    provider response, latency, cost or prompt-injection/robustness behaviour
    was observed in Day 4. Any future `--use-llm` output needs human review and
    revalidation.
11. **No timezone offsets or real calendar events.** Timestamps are wall-clock
    ISO strings without offsets; Indian public holidays, plant shutdowns and
    lunar calendar effects are not modelled.
12. **`data/sample.json` is unrelated.** The existing template demo asset is
    preserved untouched and must not be mistaken for this 20-table dataset.

## 13. Regeneration and Validation Steps

Run from the repository root
(`smb-19-production-and-dispatch-planning-agent`) on Windows PowerShell:

```powershell
# 1. Activate the existing Day 1 virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Regenerate all 20 CSVs and the manifest deterministically (offline)
python scripts/generate_data.py

# 3. Run the independent validator
python scripts/validate_data.py

# 4. Existing project checks
python -m pytest -q
python scripts/check_env.py
```

Expected key output:

```text
Generated 448 rows across 20 CSV tables in ...\data
Faker locale: en_IN  Seed: 42  Mode: offline_faker_template_fallback
LLM enrichment: requested=False  used=False  fields=0
...
Validation: PASS (23164 checks, 0 errors)
```

Optional variations:

```powershell
# Change the deterministic Faker seed (structured scenario stays curated)
python scripts/generate_data.py --seed 123

# Write to another directory; sample.json is never touched
python scripts/generate_data.py --output-dir .\tmp_synthetic_data

# Validate a custom output directory
python scripts/validate_data.py .\tmp_synthetic_data

# Opt-in LLM narrative enrichment using existing .env / app.llm config;
# falls back safely to deterministic templates when not configured
python scripts/generate_data.py --use-llm
```

Notes:

- The default generator overwrites its own 20 CSVs and
  `generation_manifest.json` in `data/`. It does not modify
  `data/sample.json`, `data/README.md`, `DATA_SCHEMA.md`, `PROBLEM.md` or
  application code.
- `scripts/generate_data.py` exits with code `1` if built-in validation fails;
  `scripts/validate_data.py` also exits non-zero on failure. Check manifest
  `llm_enrichment.used` and `generation_mode` before claiming any LLM-authored
  output.
- If `--use-llm` is desired, first copy `.env.example` to `.env`, set one
  provider/model, install its provider package as described in `README.md`,
  and keep the `.env` file out of version control.

## 14. How the SMB-19 Agent Will Use This Dataset

The dataset is the Day 4 foundation for the Day 5+ domain design and agent
tools. It is not yet consumed by the template demo graph in `app/graph.py`.

**Loading and integration**

- Load the CSVs directly with `csv`/`pandas` or into SQLite in table order,
  enabling `PRAGMA foreign_keys = ON` and `ON DELETE RESTRICT` as required by
  `DATA_SCHEMA.md`.
- Use `scripts/validate_data.py` as a pre-load or post-write safety check; it
  also exposes `TABLE_SPECS`, `FKS`, `TABLE_ORDER` and `validate_dataset()` for
  reuse by future services.
- Treat `generation_manifest.json` as provenance metadata (seed, locale, mode,
  field sources, counts, currency convention). Treat `data/sample.json` as
  unrelated template demo data.

**Recommended demo anchors**

| Agent workflow step | Useful records |
|---|---|
| Primary-day intake and planning | `2026-12-22` orders `ORD-2026-004` and `ORD-2026-006`; released `PP-2026-12-22-002`; pending `DP-2026-12-22-002` |
| Stock allocation and holds | `ORDL-010` (allocated from `FGI-003`/`FGI-004`), `ORDL-022` (partial 4 of 12), `FGI-002`/`FGI-012` hold, `FGI-011` quarantine |
| BOM and material shortage | `ORD-2026-007`, `ORDL-012`, `PP-2026-12-23-001`, `RM-008` (required 24.00 vs available 18.00, shortage 6.00) |
| Capacity constraint | `MCH-009` maintenance, `MCH-003` retired, `MCH-007`/`MCH-005` 2026-12-22 shift-A maintenance; `MCH-002`/`MCH-008`/`MCH-006` partial shifts |
| Human approval and versioning | `PP-2026-12-22-001` → `PP-2026-12-22-002`, `DP-2026-12-22-001` → `DP-2026-12-22-002`, `APR-002`, `APR-004`, `APR-005` |
| Rejection and rescheduling | `ORD-2026-008` / `ORDL-014` / rejected `PP-2026-12-24-001`; `ORD-2026-012` / rejected `DP-2026-12-24-001` |
| Approved-but-not-released gate | `PP-2026-12-25-001`, `DP-2026-12-25-001`, `ORDL-019` |
| Hold/cancellation handling | `ORD-2026-010` on hold, cancelled `PP-2026-12-26-001`/`DP-2026-12-26-001`; cancelled order `ORD-2026-011` and cancelled `FGA-013` |
| Historical released day | `2026-12-21` plans `PP-2026-12-21-001` and `DP-2026-12-21-001`, including mixed-source line `ORDL-002` |
| Mixed supply explanation | `ORDL-006` and `ORDL-007` in `DP-2026-12-22-002`: stock allocation + linked final production operation |

**Expected agent behaviour when using the data**

- Read source records without mutating released, superseded, cancelled or
  historical plans.
- Draft new plan versions when quantities, material checks or dispatch timing
  change; preserve the supersession chain instead of overwriting old versions.
- Explain constraints by citing the relevant order line, BOM/material-check
  row, machine capacity row, operation schedule and constraint note.
- Treat `pending_approval`, `draft` and `approved` as **not released**. Only a
  human decision plus explicit release metadata authorises publication or
  external communication.
- Record decisions consistent with the approval invariants: one plan reference
  per approval, matching plan version, active approver, decision time after
  submission, and no approval row for drafts/pending/cancelled plans.
- Never treat the synthetic `.example` contacts as real recipients or send
  external messages using them.
