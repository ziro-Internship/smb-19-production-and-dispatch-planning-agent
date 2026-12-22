# SMB-19 · Production & Dispatch Planning Agent

> An AI planning assistant that helps small and medium manufacturing businesses prepare a daily production and dispatch plan from orders, stock, BOM, and machine capacity — with a human approving the plan before it is published.

Built in the **Ziro.digital 20-Day Agent Internship** (GitHub organization: `ziro-Internship`).

> **Project status: under development (Day 8 of 20).**
> The repository currently contains the Ziro agent scaffold, a working Python
> environment, the Day 2 problem definition, the Day 3 synthetic data schema
> ([`DATA_SCHEMA.md`](DATA_SCHEMA.md)), the Day 4 synthetic dataset and data
> card ([`DATA_CARD.md`](DATA_CARD.md)), the Day 5 agent design
> ([`DESIGN.md`](DESIGN.md)), the Day 6 local SQLite data-access layer and
> read-only **database lookup and search** tools, the Day 7 local **simulated
> messaging, payment, calendar and document-metadata** tools, the Day 8
> **system prompt, tool registry, structured output schema and tool-calling
> agent interface**, and this documentation. The Day 6, Day 7 and Day 8 code
> are standalone foundations: they are **not yet wired into the LangGraph
> workflow, `app/tools/__init__.py` (`TOOLS`), or the API**. Day 7 messages
> and payments are local simulations only — nothing is sent to real channels
> and no real payment gateway moves money. The Day 8 agent registers only the
> existing Day 6 and Day 7 wrappers, has **no production or dispatch release
> tools**, and always requires explicit plant manager approval for release
> requests. The wider SMB-19 domain logic — order intake, inventory checks,
> BOM explosion, capacity planning, dispatch planning and plan publishing —
> **is not implemented yet**. The template demo graph and tools are
> placeholders and are clearly labelled as such below.

---

## 1. Manufacturing problem being addressed

Small and medium manufacturing businesses typically plan each day in
spreadsheets and WhatsApp messages. A planner has to read the day's customer
orders, check finished-goods stock, check raw-material stock, work out what the
Bill of Materials (BOM) requires, compare that against CNC and assembly machine
capacity, and then decide what to produce and what to dispatch. This is slow,
error-prone, and hard to explain when a customer asks why an order is late.

Typical pain points:

- Orders, stock, BOM and capacity live in separate files, so the planner
  reconciles them by hand.
- A plan can promise an order that cannot be built because a raw material or a
  machine is missing.
- Dispatch is planned after production instead of together with it, which
  causes last-minute surprises.
- There is no clear record of who approved a plan and why it changed.

SMB-19 aims to turn this into a repeatable, auditable agent workflow while
keeping a human planner in control of the final plan. The full problem
definition — target users, current workflow, manual-workflow limitations, five
user stories, scope, expected outcomes and the human approval requirement — is
in [`PROBLEM.md`](PROBLEM.md).

## 2. Project objectives

1. Read customer orders and finished-goods inventory for the planning day.
2. Check raw-material availability against the Bill of Materials.
3. Respect CNC and assembly machine capacity when scheduling production.
4. Produce a daily production plan and a matching dispatch plan.
5. Explain every plan line: which order, which stock, which material, which
   machine, and what constraint drove the decision.
6. Require explicit human approval before a plan is published or shared.
7. Keep the workflow testable offline, without paid API keys.

These objectives come from the SMB-19 project brief. Detailed functional
requirements will be added to `PROBLEM.md` and `DESIGN.md` as the specification
is confirmed in later days; nothing beyond the brief is assumed here.

## 3. Proposed agent workflow

The intended SMB-19 flow (design target, not yet implemented):

```
START
  -> intake_orders          read the day's customer orders
  -> check_finished_goods   match orders against finished-goods stock
  -> check_materials        explode BOM and check raw-material stock
  -> check_capacity         check CNC and assembly machine capacity
  -> draft_plan             build production + dispatch draft
  -> human_approval         planner reviews, edits or rejects
  -> publish_plan           publish only after approval
  -> END
```

The scaffold in this repository already provides the generic control pattern
that the SMB-19 graph will follow:

```
START -> agent -> (tool call?) -> approval -> tools -> agent -> ... -> END
```

- **agent** — the model reads the conversation and either answers or requests a
  tool.
- **approval** — tools that change the outside world stop here until a human
  sets `approved = True`.
- **tools** — the approved tool runs and returns its result to the agent.

The domain nodes above are the planned SMB-19 specialization. They are not
present in the code yet.

## 4. Main features (planned)

| Feature | What it will do | Status |
|---|---|---|
| Database lookup (Day 6) | Retrieve one manufacturing record by allowlisted table and primary key from a local read-only SQLite database | Implemented as a standalone core function + optional LangChain wrapper; not wired into the graph/API yet |
| Database search (Day 6) | Case-insensitive literal text search over approved columns with optional exact-match filters and bounded pagination | Implemented as a standalone core function + optional LangChain wrapper; not wired into the graph/API yet |
| Mock messaging (Day 7) | Prepare/validate messages, simulate local delivery (sent/failed), retrieve, search and list messages | Implemented as standalone core functions + optional LangChain wrappers; local simulation only, no real email/SMS/WhatsApp, not wired into the graph/API yet |
| Simulated payments (Day 7) | Create/retrieve/search/list local payment records and enforce status transitions | Implemented as standalone core functions + optional LangChain wrappers; local mock only, no gateway or real money, not wired into the graph/API yet |
| Local calendar (Day 7) | Create/retrieve/search/list/update/cancel local planning events with conflict detection | Implemented as standalone core functions + optional LangChain wrappers; local SQLite only, no external calendar sync, not wired into the graph/API yet |
| Document registry (Day 7) | Register/search/list document metadata and safely verify optional relative file references | Implemented as standalone core functions + optional LangChain wrappers; metadata only, no file contents, not wired into the graph/API yet |
| System prompt and prompt layer (Day 8) | Reusable SMB-19 system prompt covering identity, responsibilities, all 12 mandatory safety rules, response format and human-approval rules | Implemented in `app/prompts/system_prompt.py`; standalone, not wired into the graph/API yet |
| Tool registry (Day 8) | Register the 18 approved Day 6/7 LangChain wrappers for model tool calling | Implemented in `app/prompts/tool_registry.py` via `get_agent_tools()` / `get_tool_map()`; excludes template demo tools, `list_*` wrappers and any release tools |
| Structured agent response (Day 8) | Strict Pydantic schema for status, intent, message, real tool evidence, approval fields and next action, plus deterministic guardrails | Implemented in `app/prompts/structured_output.py`; invalid status/intent rejected; release, simulation and unverified-success guardrails applied |
| Tool-calling agent interface (Day 8) | Lazy LLM initialization with `LLM_MODEL`/`LLM_TEMPERATURE`, bound tools, bounded multi-round tool calls and structured output with validated fallback | Implemented in `app/prompts/agent.py` (`SMB19Agent` / `run_agent`); tested offline with mocked models; not wired into `app/graph.py` or `app/api.py` yet |
| Order intake | Load and normalize the day's customer orders | Planned |
| Finished-goods check | Allocate available FG stock to orders | Planned |
| BOM explosion | Calculate raw-material requirements per order | Planned |
| Material check | Flag shortages before production is promised | Planned |
| Capacity check | Fit production into CNC and assembly capacity | Planned |
| Production plan | Sequence jobs by priority and due date | Planned |
| Dispatch plan | Group ready orders into dispatch runs | Planned |
| Explanations | Show the constraint behind each plan line | Planned |
| Human approval | Block publishing until a planner approves | Scaffold only |
| Audit trail | Record plan versions, approvals and changes | Planned |

## 5. Technology stack

The stack below is the one provided by the Ziro `agent-template` scaffold and
used for the Day 1 environment. It is the working baseline until the SMB-19
specification names additional tools.

| Layer | Technology | Version installed (Day 1) |
|---|---|---|
| Language | Python | 3.12.10 |
| Agent orchestration | LangGraph | 1.3.4 |
| LLM framework | LangChain / langchain-core | 1.7.0 / 1.9.5 |
| API | FastAPI + Uvicorn | 0.168.3 / 0.58.0 |
| Data validation | Pydantic | 2.14.4 |
| Configuration | python-dotenv, PyYAML | 1.2.4 / 6.0.5 |
| Tests | pytest, httpx | 9.2.0 / 0.29.0 |
| Synthetic data | Faker | 40.83.0 |
| Local database (Day 6) | SQLite via Python stdlib `sqlite3` (no extra dependency) | SQLite 3.49.1 |
| Local mock tool store (Day 7) | SQLite via Python stdlib `sqlite3` (no extra dependency) | SQLite 3.49.1 |
| LLM tool calling (Day 8) | `langchain.chat_models.init_chat_model`, `bind_tools`, `with_structured_output` | langchain 1.7.0 / langchain-core 1.9.5; no provider package installed |
| Model provider | Optional, chosen in `.env` | none installed yet |

Model providers are optional: with `LLM_MODEL` empty the scaffold runs in
offline rule-based mode, so the graph and tests work without an API key.
The Day 8 agent layer calls `get_llm(require_model=True)` instead, so it
reports a clear configuration error rather than silently using the offline
stand-in; its tests use an offline scripted fake model.

## 6. Repository structure

```
smb-19-production-and-dispatch-planning-agent/
├── .github/workflows/tests.yml   CI: install dependencies and run tests
├── app/
│   ├── __init__.py
│   ├── api.py                    FastAPI app: /health, /chat, /approve
│   ├── database.py               Day 6 SQLite schema allowlist, read-only connections, CSV initializer
│   ├── graph.py                  LangGraph agent graph (template demo)
│   ├── llm.py                    Model selection, temperature/credential validation + offline fallback (Days 1, 8)
│   ├── mock_store.py             Day 7 separate local mock SQLite store + shared validation helpers
│   ├── state.py                  Graph state (messages, pending action, approval)
│   ├── prompts/
│   │   ├── __init__.py           Day 8 package exports
│   │   ├── agent.py              Day 8 reusable tool-calling agent interface
│   │   ├── structured_output.py  Day 8 Pydantic schema, tool-result parsing and guardrails
│   │   ├── system.md             System prompt (template placeholder, unchanged)
│   │   ├── system_prompt.py      Day 8 reusable SMB-19 system prompt
│   │   └── tool_registry.py      Day 8 registry of 18 approved LangChain wrappers
│   └── tools/
│       ├── __init__.py           TOOLS list and NEEDS_APPROVAL set (template tools only)
│       ├── database_tools.py     Day 6 core lookup/search functions + optional LangChain wrappers
│       ├── messaging_tools.py    Day 7 simulated message prepare/send/get/search/list tools
│       ├── payment_tools.py      Day 7 simulated payment create/get/search/list/status tools
│       ├── calendar_tools.py     Day 7 local planning event create/get/search/list/update/cancel tools
│       ├── document_tools.py     Day 7 document metadata registry/search/list tools
│       └── example_tool.py       Demo lookup/send tools (template only)
├── config/client.yaml            Per-client settings (template placeholder)
├── data/
│   ├── README.md                 Synthetic-data policy
│   ├── *.csv                     20 generated SMB-19 synthetic tables (Day 4)
│   ├── generation_manifest.json  Generation provenance, sources and counts
│   ├── smb19.db                  Optional local SQLite build (generated, git-ignored)
│   ├── smb19_tools.db            Optional Day 7 mock tool store (local, generated, git-ignored)
│   └── sample.json               Demo records generated for the template
├── evals/
│   ├── conversations.yaml        Scripted test conversations (template demo)
│   └── run_evals.py              Eval runner
├── scripts/
│   ├── check_env.py              Day 1 environment checker
│   ├── generate_data.py          Day 4 synthetic data generator
│   ├── init_db.py                Day 6 SQLite initializer (CSV -> SQLite)
│   └── validate_data.py          Day 4 dataset validator
├── tests/
│   ├── conftest.py               Makes `import app` work under pytest
│   ├── _day7_helpers.py          Shared Day 7 test assertions (not a test module)
│   ├── _day8_helpers.py          Shared Day 8 temp DB + scripted fake model (not a test module)
│   ├── test_api.py               API tests
│   ├── test_database.py          Day 6 database layer/initializer tests
│   ├── test_database_tools.py    Day 6 lookup/search tool tests
│   ├── test_messaging_tools.py   Day 7 simulated messaging tool tests
│   ├── test_payment_tools.py     Day 7 simulated payment tool tests
│   ├── test_calendar_tools.py    Day 7 local calendar tool tests
│   ├── test_document_tools.py    Day 7 document metadata tool tests
│   ├── test_llm_configuration.py Day 8 LLM configuration, credential and temperature tests
│   ├── test_prompt_layer.py      Day 8 prompt, tool registry, schema and guardrail tests
│   ├── test_agent_layer.py       Day 8 tool-calling agent interface tests
│   ├── test_environment.py       Day 1 environment checks
│   ├── test_graph.py             Graph tests
│   └── test_tools.py             Tool tests
├── .env.example                  Placeholder configuration (no secrets)
├── .gitignore                    Excludes .env, .venv, caches, media, local DB files
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md                     This file
├── PROBLEM.md                    Day 2: users, problems, scope, user stories
├── DATA_SCHEMA.md                Day 3: synthetic data model (design)
├── DATA_CARD.md                  Day 4: synthetic data description
├── DESIGN.md                     Day 5: graph, state, tools, approvals
├── EVALS.md                      Days 14-15: evaluation plan
├── ADOPTION.md                   Day 17: adoption kit
└── DAY1_SETUP_REPORT.md          Day 1 setup evidence
```

`PROBLEM.md` is complete for Day 2, [`DATA_SCHEMA.md`](DATA_SCHEMA.md) is
complete for Day 3 as a design document, Day 4 adds the generated synthetic
dataset plus [`DATA_CARD.md`](DATA_CARD.md), and Day 5 documents the agent
architecture in [`DESIGN.md`](DESIGN.md). Day 6 adds the local SQLite data
layer, initializer and read-only lookup/search tools described in section 10.
Day 7 adds the separate local mock SQLite store and simulated messaging,
payment, calendar and document-metadata tools described in section 10. Day 8
adds the standalone prompt, tool-registry, structured-output and tool-calling
agent layer under `app/prompts/` plus the LLM configuration updates in
`app/llm.py`, also described in section 10. The planning workflow itself
(order intake, inventory/BOM/capacity planning, drafting and publishing
plans) is not implemented yet, and none of the Day 6, Day 7 or Day 8 code is
connected to the template graph or API. `EVALS.md` and `ADOPTION.md` are
still template placeholders and will be filled in on their respective days.

## 7. Python environment setup (Windows)

Requirements: Windows 10/11, Python 3.12 or newer, Git.

Open **PowerShell** in the repository folder and run:

```powershell
# 1. Check Python
python --version

# 2. Create the virtual environment (skip if .venv already exists)
python -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Confirm the interpreter is the venv one
python -c "import sys; print(sys.executable)"
```

If PowerShell blocks activation with an execution-policy error, allow scripts
for the current user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Then activate again. In Command Prompt (`cmd.exe`) use
`.venv\Scripts\activate.bat` instead.

## 8. Dependency installation

With the virtual environment active:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the core imports:

```powershell
python -c "import langchain, langchain_core, langgraph, fastapi, pydantic, dotenv, yaml, pytest, httpx, faker; print('imports OK')"
```

Optional: install **one** model provider only when you are ready to use a real
LLM (see sections 9 and 10):

```powershell
pip install "langchain-google-genai>=2.1"   # Gemini
# or
pip install "langchain-openai>=0.3"         # OpenAI
# or
pip install "langchain-groq>=0.3"           # Groq
```

Run the Day 1 environment checker at any time:

```powershell
python scripts/check_env.py
```

## 9. Environment variable configuration

Copy the example file and edit your local copy:

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env` is git-ignored. **Never commit it.** `.env.example` contains empty
placeholders only.

| Variable | Required? | Purpose |
|---|---|---|
| `LLM_MODEL` | No | Provider and model, e.g. `google_genai:gemini-2.5-flash`. Empty = offline mode for the template graph/evals; the Day 8 agent requires it plus the matching provider package and API key. |
| `LLM_TEMPERATURE` | No | Optional Day 8 sampling temperature for the configured chat model, `0.0`-`2.0`. Empty = `0.0`. |
| `SMB19_DB_PATH` | No | Local SQLite database path for the Day 6 read-only tools. Empty = `data/smb19.db`. The database must be initialized separately (section 10). |
| `SMB19_TOOLS_DB_PATH` | No | Local SQLite path for the Day 7 mock tool store. Empty = `data/smb19_tools.db`. The store schema is created automatically on first use; keep local DB files out of Git (section 10). |
| `SMB19_DOCUMENTS_DIR` | No | Root directory used to verify relative document file references for the Day 7 document tools. Empty = `data/documents`. Files are checked safely and never read into responses. |
| `GOOGLE_API_KEY` | Only for Gemini | Google AI API key |
| `OPENAI_API_KEY` | Only for OpenAI | OpenAI API key |
| `GROQ_API_KEY` | Only for Groq | Groq API key |
| `LANGFUSE_PUBLIC_KEY` | No | Optional tracing (later day) |
| `LANGFUSE_SECRET_KEY` | No | Optional tracing (later day) |
| `LANGFUSE_HOST` | No | Tracing endpoint |

Rules:

- Use one provider, not several.
- Keep real keys only in `.env`, never in code, docs, issues or chat.
- The scaffold runs offline with no keys at all; tests do not need them and
  never call a live LLM.
- `LLM_MODEL` and `LLM_TEMPERATURE` are read from the process environment.
  `LLM_TEMPERATURE` is validated as a finite number in `0.0`-`2.0` and
  defaults to `0.0`.
- `SMB19_DB_PATH`, `SMB19_TOOLS_DB_PATH` and `SMB19_DOCUMENTS_DIR` are read
  from the process environment. The API and terminal demo load `.env` at
  startup; for standalone scripts, either export the variables in your shell
  (for example `$env:SMB19_DB_PATH = "C:\path\to\smb19.db"` or
  `$env:SMB19_TOOLS_DB_PATH = "C:\temp\smb19_tools.db"` in PowerShell) or pass
  paths explicitly to the core functions (`db_path`, `documents_dir`) or
  `scripts/init_db.py --db`.

## 10. Running the project

### Synthetic dataset (Day 4)

The 20-table synthetic dataset can be regenerated and validated offline:

```powershell
python scripts/generate_data.py
python scripts/validate_data.py
```

The optional `--use-llm` flag enriches narrative fields using the existing
`.env` / `app.llm` configuration and falls back to deterministic templates when
no model is configured. See [`DATA_CARD.md`](DATA_CARD.md) for provenance,
field sources, counts, limitations and validation results.

### Local SQLite database (Day 6)

The synthetic dataset is stored as 20 CSV files in `data/`. Day 6 adds a local
SQLite database for safe read-only lookup and search. The CSVs remain the
source of truth and are never modified. The SQLite database is a local
generated artifact (listed in `.gitignore`) and is **not created automatically**
by the lookup or search tools: initialize it separately.

From the repository root with the virtual environment active:

```powershell
python scripts/init_db.py
# Optional: choose another location, or rebuild an existing database
python scripts/init_db.py --db C:\temp\smb19.db
python scripts/init_db.py --force
```

The initializer:

- reads the 20 CSVs in `data/` (or `--data-dir DIR`), opening them read-only;
- creates the 20 tables with schema-derived primary keys, unique constraints,
  foreign keys, enum/range checks and `ON DELETE RESTRICT` rules;
- builds the database in a temporary file and atomically replaces the target
  only after all tables load, FK and integrity checks pass, and row counts
  match `data/generation_manifest.json` (448 rows across 20 tables for the
  Day 4 dataset);
- refuses to overwrite an existing target unless `--force` is passed;
- resolves the target from `--db`, then `SMB19_DB_PATH`, then the default
  `data/smb19.db`.

If the database file is missing, lookup/search return a structured
`database_error` (`database_not_found`) and do not create the file. If a table
is missing from an existing database they return `database_error`
(`table_missing`).

### Database lookup and search tools (Day 6)

The Day 6 tools live in `app/tools/database_tools.py`; the schema allowlist,
read-only connection helper and CSV initializer live in `app/database.py`.
They are **standalone foundations**: they are not added to
`app/tools/__init__.py` (`TOOLS`), not used by `app/graph.py`, and not exposed
through `app/api.py`. The template tools `lookup_record` and `send_message` in
`app/tools/example_tool.py` remain separate demo placeholders.

The module has three clearly separated parts:

- **Core Python functions** (callable directly and independently testable,
  without invoking LangChain):
  `lookup_record_by_pk(table, record_id, *, pk_column=None, db_path=None)` and
  `search_records(table, query="", *, columns=None, filters=None, limit=20, offset=0, db_path=None)`.
- **Optional LangChain wrappers**: `lookup_manufacturing_record` and
  `search_manufacturing_records` (decorated with `@tool`). They return the same
  result as a JSON string and use only the configured database path
  (`SMB19_DB_PATH` or `data/smb19.db`); callers cannot pass `db_path`.
- **Existing template tools**: `lookup_record` and `send_message` (unchanged).

Both tools return the same predictable envelope:

```json
{
  "ok": true,
  "status": "ok",
  "data": {},
  "error": null
}
```

`status` is one of `ok`, `not_found`, `invalid_input` or `database_error`.
Error messages never include SQL statements, database paths, credentials or
raw exception details.

**Lookup** — retrieve one row by schema primary key:

- table names are checked against the explicit 20-table allowlist derived from
  [`DATA_SCHEMA.md`](DATA_SCHEMA.md);
- `pk_column`, if supplied, must exactly match that table's schema primary key
  (for example `customer_id` for `customers`, `order_id` for
  `customer_orders`);
- `record_id` is bound as a SQL parameter; empty, non-text, over-length or
  null-byte values are rejected as `invalid_input`;
- success data is `{"table", "primary_key", "record"}`, where `record` contains
  every schema column in schema order;
- a missing record is distinct from an error: `status="not_found"`,
  `data=null`, error code `not_found`;
- supports `customers`, `customer_orders`, `products`, `raw_materials`,
  `machines`, `production_plans`, `dispatch_plans` and all other schema tables.

**Search** — literal, case-insensitive substring search with optional filters
and bounded pagination:

- `columns` optionally restricts matching to one or more approved searchable
  columns for the table; the default is that table's approved searchable list;
- text matching is `instr(LOWER(CAST(col AS TEXT)), LOWER(?)) > 0`, OR-ed across
  the selected columns, so `%` and `_` are treated as literal characters, not
  wildcards; SQLite's `LOWER` is case-insensitive for ASCII text;
- `filters` is an optional object of approved filterable columns to scalar
  values; filters are AND-ed with exact equality, types are checked (`INTEGER`
  columns require integers; `TEXT` columns require non-empty text; enum values
  must be allowed schema values);
- an empty or whitespace-only `query` with no filters returns `ok` with no
  records; with filters it performs a filter-only search;
- `limit` is bounded to 1-100 (default 20); `offset` is 0-1,000,000 (default 0);
  results are ordered by primary key, using a `limit + 1` lookahead to report
  `has_more`;
- no matches is `ok` with an empty `records` list;
- success data is `{"table", "records", "count", "limit", "offset", "has_more", "query", "search_columns", "filters"}`;
- arbitrary table names, column names, SQL fragments and filter columns are
  rejected against strict allowlists, and all values are parameterized.

Lookup and search always open the database read-only (`mode=ro` plus
`PRAGMA query_only = ON`).

Example core usage from the repository root after initializing the default
database:

```powershell
@'
from app.tools.database_tools import lookup_record_by_pk, search_records

print(lookup_record_by_pk("customers", "CUST-001"))
print(lookup_record_by_pk("customer_orders", "ORD-2026-004", pk_column="order_id"))
print(search_records("customers", "pune", filters={"status": "active"}, limit=10))
print(search_records("customer_orders", "", filters={"status": "in_planning"}))
print(search_records("machines", "CNC", columns=["machine_name", "machine_type"], limit=5))
'@ | python -
```

Pass `db_path="C:\temp\smb19.db"` (or a `Path`) to the core functions to use a
different database. To use a non-default database through the LangChain
wrappers, set `SMB19_DB_PATH` first (the wrappers read the configured path and
return JSON strings):

```powershell
@'
import json, os
os.environ["SMB19_DB_PATH"] = r"C:\temp\smb19.db"
from app.tools.database_tools import lookup_manufacturing_record, search_manufacturing_records

print(json.loads(lookup_manufacturing_record.invoke(
    {"table": "products", "record_id": "PROD-001"}
)))
print(json.loads(search_manufacturing_records.invoke(
    {"table": "raw_materials", "query": "steel", "filters": {"status": "active"}}
)))
'@ | python -
```

### Simulated messaging, payment, calendar and document tools (Day 7)

Day 7 adds four dedicated tool modules under `app/tools/` plus a separate
local mock store module `app/mock_store.py`:

- `app/tools/messaging_tools.py` — simulated messages
- `app/tools/payment_tools.py` — simulated payments
- `app/tools/calendar_tools.py` — local planning calendar
- `app/tools/document_tools.py` — local document metadata registry

**Storage.** These tools use a separate local SQLite database, **not** the
Day 6 manufacturing database and **not** the source CSVs. It contains four
local tables: `mock_messages`, `mock_payments`, `mock_calendar_events` and
`mock_documents`. The default path is `data/smb19_tools.db`; override it with
`SMB19_TOOLS_DB_PATH` or an explicit `db_path` argument on the core functions.
The mock store schema is created automatically on first use with
`CREATE TABLE IF NOT EXISTS`; writes use a `BEGIN IMMEDIATE` transaction with
rollback on failure, and all SQL values are parameterized. Local `*.db` files
are git-ignored. The existing 20-table manufacturing schema, Day 6 database
and synthetic CSVs are unchanged.

All Day 7 functions return the same structured envelope as Day 6 (`ok`,
`status`, `data`, `error`), with `status` one of `ok`, `not_found`,
`invalid_input` or `database_error`. Validation errors use distinct codes
(such as `invalid_recipient`, `scheduling_conflict`,
`duplicate_payment_reference`, `invalid_file_path`); database errors return
safe messages without SQL, file paths or raw exceptions.

**Messaging tools** (`app/tools/messaging_tools.py`):

- Core functions: `prepare_message(channel, recipient, subject, body, *,
  db_path=None)`, `send_message(message_id, *, simulate_failure=False,
  failure_reason=None, db_path=None)`, `get_message(message_id, *,
  db_path=None)`, `search_messages(query="", *, columns=None, filters=None,
  limit=20, offset=0, db_path=None)` and `list_messages(*, filters=None,
  limit=20, offset=0, db_path=None)`.
- Channels are `email`, `sms` and `whatsapp`; statuses are `pending`, `sent`
  and `failed`. Preparing validates and normalizes the recipient, subject and
  body, stores a `pending` row and rejects identical duplicate content
  (`duplicate_message`). Sending is a **local mock delivery** only:
  `send_message` marks a pending row `sent`, or `failed` when
  `simulate_failure=True` (with a safe failure reason). Re-sending an already
  processed message is rejected.
- Searchable columns are `recipient`, `subject`, `body`; filters are `status`
  and `channel`. Search matches literal substrings case-insensitively over
  approved columns; an empty query with no filters returns no records, while
  filters can be used alone. `list_messages` lists all matching messages with
  bounded pagination.
- Success payloads carry `"simulated": true` (and `"delivery":
  "simulated"` on send); message rows also carry `"simulated": true`.
  **No email, SMS or WhatsApp message is sent and no external provider is
  contacted.**

**Payment tools** (`app/tools/payment_tools.py`):

- Core functions: `create_payment(payee, amount_minor, currency, reference, *,
  description=None, db_path=None)`, `get_payment(payment_id, *,
  db_path=None)`, `search_payments(...)`, `list_payments(...)` and
  `update_payment_status(payment_id, new_status, *, note=None, db_path=None)`.
- `amount_minor` is a positive integer in minor units (for example paise or
  cents), bounded to 1–1,000,000,000,000. Currencies are `INR`, `USD`, `EUR`,
  `GBP` and `JPY`. Payment references are validated and unique
  case-insensitively (`duplicate_payment_reference`).
- Statuses are `pending`, `processing`, `completed`, `failed` and `cancelled`.
  Allowed transitions: `pending -> processing/failed/cancelled` and
  `processing -> completed/failed/cancelled`. `completed`, `failed` and
  `cancelled` are terminal; invalid transitions return
  `invalid_status_transition`. Setting `processing` or `completed` can store
  an optional status note; `completed_at` is set when completed.
- Searchable columns are `payment_reference`, `payee`, `description`; filters
  are `status` and `currency`. The record schema deliberately has **no card
  number, CVV, password or banking-credential fields**.
- Success payloads carry `"simulated": true`, `"gateway": "local_mock"` and
  `"mock_backend": "local_sqlite"`. **No payment gateway is contacted and no
  money moves.**

**Calendar tools** (`app/tools/calendar_tools.py`):

- Core functions: `create_event(title, event_type, start_at, end_at, *,
  location=None, notes=None, db_path=None)`, `get_event(event_id, *,
  db_path=None)`, `search_events(...)`, `list_events(...)`,
  `update_event(event_id, *, title=..., event_type=..., start_at=...,
  end_at=..., location=..., notes=..., db_path=None)` and
  `cancel_event(event_id, *, reason=None, db_path=None)`.
- Event types are `production`, `dispatch`, `maintenance`, `quality_check`,
  `meeting` and `other`; statuses are `scheduled`, `completed` and `cancelled`.
  Date/times use the fixed naive format `YYYY-MM-DDTHH:MM:SS` and must satisfy
  `start_at < end_at`; use one consistent timezone (UTC recommended).
- Creating or rescheduling an event is rejected with `scheduling_conflict` if
  it overlaps another `scheduled` event (`existing.start_at < new.end_at` and
  `existing.end_at > new.start_at`); adjacent events and cancelled events do
  not block a slot. Only scheduled events can be updated or cancelled;
  cancelled/completed events reject updates and repeated cancellation is
  rejected (`event_already_cancelled`). The core `update_event` supports
  clearing optional `location`/`notes` by passing `None`.
- Searchable columns are `title`, `location`, `notes`, `event_type`; filters
  are `event_type`, `status`, `date` (events overlapping that `YYYY-MM-DD`
  day), `from_date` and `to_date` (inclusive start-date range). Results are
  ordered by start time then event ID.
- Everything is stored locally in SQLite; success payloads state
  `"external_sync": false`. **No external calendar service is contacted.**

**Document tools** (`app/tools/document_tools.py`):

- Core functions: `register_document(title, document_type, category,
  reference, *, file_path=None, documents_dir=None, db_path=None)`,
  `get_document(document_id, *, db_path=None)`, `search_documents(...)` and
  `list_documents(...)`.
- Supported document types: `purchase_order`, `invoice`, `production_report`,
  `dispatch_note`, `quality_report`, `inventory_report` and `other`.
  Categories: `commercial`, `production`, `logistics`, `quality`, `inventory`
  and `other`. Document references are validated and unique
  case-insensitively (`duplicate_document_reference`).
- `file_path` is optional and must be a safe relative path under the
  documents directory (`documents_dir`, `SMB19_DOCUMENTS_DIR` or default
  `data/documents`). Absolute/drive/UNC paths, `..`, `.`/empty segments,
  forbidden characters and references resolving outside the documents
  directory (including symlink/junction escapes) are rejected as
  `invalid_file_path`. Existing regular files are checked without reading
  their contents and recorded with `file_verified: true`, size and timestamp;
  valid missing paths are stored honestly as `file_verified: false` /
  `file_status: "unverified_not_found"`. No files are created or modified and
  no document contents are ever returned (`"metadata_only": true`,
  `"contents_included": false`).
- Searchable columns are `title` and `reference`; filters are `category`,
  `document_type`, `title` and `reference`. `list_documents` lists all
  matching metadata with bounded pagination.

**LangChain wrappers.** Each module also provides optional `@tool` wrappers
that return JSON envelopes and use only the configured environment/default
store path:

- Messaging: `prepare_mock_message`, `send_mock_message`, `get_mock_message`,
  `search_mock_messages`, `list_mock_messages`
- Payments: `create_simulated_payment`, `get_simulated_payment`,
  `search_simulated_payments`, `list_simulated_payments`,
  `update_simulated_payment_status`
- Calendar: `create_planning_event`, `get_calendar_event`,
  `search_calendar_events`, `list_calendar_events`, `update_calendar_event`,
  `cancel_calendar_event`
- Documents: `register_manufacturing_document`,
  `get_manufacturing_document`, `search_manufacturing_documents`,
  `list_manufacturing_documents`

The wrappers do not expose `db_path` (or `documents_dir` for documents), so a
tool caller cannot point them at arbitrary files. They are standalone and are
**not** added to `app/tools/__init__.py` (`TOOLS`), `app/graph.py` or
`app/api.py`; the existing template tools (`lookup_record`, `send_message`)
remain demo placeholders and are unchanged.

Example core usage from the repository root. It points the mock store at a
temp-style path so nothing is written inside the repository; adjust paths as
needed (and create the documents directory/file if you want verified metadata):

```powershell
@'
import os
os.environ["SMB19_TOOLS_DB_PATH"] = r"C:\temp\smb19_tools.db"
from app.tools.messaging_tools import prepare_message, send_message
from app.tools.payment_tools import create_payment, update_payment_status
from app.tools.calendar_tools import create_event, cancel_event
from app.tools.document_tools import register_document

msg = prepare_message("email", "planner@example.example", "Plan ready", "Please review.")
send_message(msg["data"]["message"]["message_id"])

payment = create_payment("Acme (Fictional)", 125000, "INR", "PO-2026-001")
update_payment_status(payment["data"]["payment"]["payment_id"], "processing")

event = create_event(
    "Line A run", "production", "2027-01-10T08:00:00", "2027-01-10T10:00:00"
)
cancel_event(event["data"]["event"]["event_id"], reason="Rescheduled")

document = register_document(
    "Purchase order 2026-001", "purchase_order", "commercial", "PO-2026-001",
    file_path="orders/po-001.txt", documents_dir=r"C:\temp\documents",
)
print(msg, payment, event, document)
'@ | python -
```

Wrappers read `SMB19_TOOLS_DB_PATH` / `SMB19_DOCUMENTS_DIR` (or defaults) and
return JSON strings, for example:

```powershell
@'
import json, os
os.environ["SMB19_TOOLS_DB_PATH"] = r"C:\temp\smb19_tools.db"
from app.tools.messaging_tools import prepare_mock_message, send_mock_message
from app.tools.payment_tools import create_simulated_payment

msg = json.loads(prepare_mock_message.invoke({
    "channel": "sms", "recipient": "+919876543210",
    "subject": "Dispatch update", "body": "Truck leaves at 17:00."
}))
print(json.loads(send_mock_message.invoke({
    "message_id": msg["data"]["message"]["message_id"],
    "simulate_failure": False,
})))
print(json.loads(create_simulated_payment.invoke({
    "payee": "Acme (Fictional)", "amount_minor": 125000,
    "currency": "INR", "reference": "PO-2026-001"
})))
'@ | python -
```

**Day 7 limitations.** Messages and payments are local simulations only — no
real emails/SMS/WhatsApp, no payment gateway and no money movement. Failed
messages cannot be retried through these tools; failed/cancelled/completed
payments are terminal. Calendar times are naive fixed-format strings with no
timezone conversion, and there is no external calendar sync. Document tools
provide metadata registration only: there is no upload, download, content
search, update or delete, and `file_verified` reflects the safe check done at
registration time. Search matching uses SQLite `LOWER` (ASCII
case-insensitive) with literal substring matching and exact-match filters.

### LLM, prompt and tool-calling agent layer (Day 8)

Day 8 adds the prompt, tool-registration, structured-output and reusable
tool-calling agent layer. It lives under `app/prompts/` and reuses the
existing Day 6/7 LangChain wrappers. It is **standalone**: it leaves
`app/prompts/system.md` unchanged and is not wired into `app/graph.py`,
`app/tools/__init__.py` (`TOOLS`) or `app/api.py`.

**System prompt** (`app/prompts/system_prompt.py`). `SYSTEM_PROMPT` (also
exported as `SMB19_SYSTEM_PROMPT`; read it with `get_system_prompt()`;
`SYSTEM_PROMPT_VERSION = "1.0"`) defines the assistant's identity,
responsibilities, tool-use rules, all 12 mandatory safety rules, the
human-approval section and the response format. The rules require verified
data only, honest reporting of missing information and tool failures, explicit
simulation labelling for messaging and payments, no automatic production or
dispatch release, mandatory plant manager approval, no credential or internal
detail leakage, and concise/actionable answers. The older
`app/prompts/system.md` remains the template placeholder used by the demo
graph and is unchanged.

**Tool registry** (`app/prompts/tool_registry.py`). `get_agent_tools()` returns
a fresh list of the 18 approved LangChain wrappers and `get_tool_map()` returns
a name -> tool mapping:

- **Database (2):** `lookup_manufacturing_record`, `search_manufacturing_records`
- **Messaging (4):** `prepare_mock_message`, `send_mock_message`,
  `get_mock_message`, `search_mock_messages`
- **Payment (4):** `create_simulated_payment`, `get_simulated_payment`,
  `search_simulated_payments`, `update_simulated_payment_status`
- **Calendar (5):** `create_planning_event`, `get_calendar_event`,
  `search_calendar_events`, `update_calendar_event`, `cancel_calendar_event`
- **Document (3):** `register_manufacturing_document`,
  `get_manufacturing_document`, `search_manufacturing_documents`

The template demo tools (`lookup_record`, `send_message`), the `list_*`
wrappers, and any production/dispatch release tools are intentionally excluded.
Registry validation checks tool types, non-empty names/descriptions, argument
schemas and unique names. There is **no release tool** in the registry or
agent.

**LLM configuration** (`app/llm.py`). `get_llm(require_model=False)` preserves
the template behaviour: with `LLM_MODEL` empty it returns `OfflineLLM` so the
existing graph, evals and tests keep working. The Day 8 agent calls
`get_llm(require_model=True)`, which raises a safe `LLMConfigurationError` when
`LLM_MODEL` is empty or when a known provider's credential variable is missing
(`google_genai -> GOOGLE_API_KEY`, `openai -> OPENAI_API_KEY`,
`groq -> GROQ_API_KEY`, `anthropic -> ANTHROPIC_API_KEY`). When configured it
initializes the chat model through
`langchain.chat_models.init_chat_model(model, temperature=...)`; no API call is
made while importing the module or constructing the model object, and no key
is hardcoded. `LLM_TEMPERATURE` (or an explicit `temperature` argument) must be
a finite number from `0.0` to `2.0` and defaults to `0.0`. Live use requires
installing **one** matching provider package (for example `langchain-openai` or
`langchain-google-genai`); none is installed in the base environment.

**Structured output** (`app/prompts/structured_output.py`). `AgentResponse` is
a strict Pydantic v2 model with the fields `status`, `intent`, `message`,
`tool_used`, `tool_result`, `requires_human_approval`, `approval_reason` and
`next_action`. `status` must be one of `ok`, `needs_input`, `needs_approval`,
`not_found` or `error`; `intent` must be one of the 18 registered tool names or
`planning_advice`, `production_release`, `dispatch_release` or `general`.
`tool_result` contains `ToolResultRecord` evidence (`tool_name`, `ok`,
`status`, `data`, `error`) parsed from the real `ok/status/data/error` tool
envelopes; failed tool results keep their error code and message and cannot
appear in an `ok` response. `needs_approval` requires
`requires_human_approval=true` and a non-empty `approval_reason`. Deterministic
guardrails then:

- overwrite model-supplied `tool_used`/`tool_result` with actual execution
  evidence and never report `ok` when a tool failed or a tool-backed action has
  no tool evidence;
- force production/dispatch release requests to `needs_approval` with an
  explicit plant-manager approval reason and "No ... has been released"
  wording, even if the model claims a release;
- append a simulation clarification when messaging or payment tools are used
  (no real message sent, no payment gateway contacted, no real money moved);
- remove secret-like keys from tool data and keep raw exception details and
  internal paths out of responses.

**Agent interface** (`app/prompts/agent.py`). `SMB19Agent` (or the one-shot
helper `run_agent(request, ...)`) lazily loads `get_llm(require_model=True)`,
loads `get_system_prompt()`, binds the approved tools with `bind_tools()`,
executes model-requested tool calls through LangChain, returns each tool result
to the model as a structured `ToolMessage`, and allows multiple tool calls per
round and multiple rounds up to `max_tool_rounds` (default 5, allowed 1-20).
Missing or invalid tool arguments, unknown tools, tool exceptions and malformed
tool output are captured as safe structured error evidence instead of being
reported as success. When the model supports `with_structured_output`, the
agent requests an `AgentResponse` and validates it; otherwise (or if that call
is unsupported) it falls back to parsing the model's final JSON text, and
rejects invalid output safely. Missing credentials, connection failures, bind
failures, invalid model responses and round-limit breaches return a safe,
validated error or approval response without leaking exception details.

Example using a configured live model. `LLM_MODEL` and the matching API key
must be in the process environment (for example loaded from `.env`), and the
matching provider package must be installed; otherwise the call returns a safe
configuration-error response:

```powershell
@'
from app.prompts import run_agent

response = run_agent("Look up customer CUST-001 and summarize the result.")
print(response.to_json())
'@ | python -
```

The same interface can be constructed with an injected model and custom tool
list, which is how the offline tests drive it:

```python
agent = SMB19Agent(llm=model, tools=get_agent_tools(), max_tool_rounds=3)
response = agent.invoke("Look up customer CUST-001")
```

**Day 8 limitations.** This layer is standalone and is not yet connected to
`app/graph.py`, `app/api.py` or `app/tools/__init__.py`, and it has no CLI. No
live LLM provider package is installed in the Day 8 environment, so live
tool-calling and structured-output calls were not exercised end to end; all
tests are offline. The agent can retrieve records and prepare planning
recommendations, but it has no production/dispatch release tool and cannot
publish plans: release requests always stop at `needs_approval` for explicit
plant manager approval. The domain planning logic (order intake, BOM/material
checks, capacity planning, plan drafting) is still planned. There is no
conversation memory or streaming, and the messaging, payment, calendar and
document stores remain local simulations.

### Current state (Day 8)

There is no SMB-19 planning application or planning workflow to run yet. Day 3
delivered the synthetic data design in [`DATA_SCHEMA.md`](DATA_SCHEMA.md); Day 4
delivered the generated CSVs, manifest, validator and
[`DATA_CARD.md`](DATA_CARD.md); Day 5 documented the agent architecture in
[`DESIGN.md`](DESIGN.md); Day 6 adds the local SQLite initializer and standalone
read-only lookup/search tools; Day 7 adds the separate local mock store and
simulated messaging, payment, calendar and document-metadata tools described
above; Day 8 adds the standalone prompt, tool registry, structured-output and
tool-calling agent layer. None of the Day 6, Day 7 or Day 8 code is wired into
the graph, `TOOLS` or API. The commands below exercise the **template
scaffold** only, to prove the environment and approval wiring work. They do not
use the Day 6, Day 7 or Day 8 layer and do not produce a production or dispatch
plan.

Terminal chat demo:

```powershell
python -m app.graph
```

API demo:

```powershell
uvicorn app.api:app --reload
```

Then open <http://127.0.0.1:8000/docs> or call:

```powershell
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/health
```

Expected: `ok = True`.

### Planned SMB-19 entry points (not implemented)

When the domain layer is built, the intended commands will be documented here,
for example loading a planning day, drafting a plan, and approving/publishing
it. Do not treat those future commands as available today.

### Tests and evals

Run all tests (they use temporary SQLite databases/fixtures and require no
network access or live LLM; source CSVs are never modified):

```powershell
python -m pytest -q
```

Run only the Day 6 database layer and lookup/search tool tests:

```powershell
python -m pytest tests/test_database.py tests/test_database_tools.py -q
```

Run only the Day 7 simulated messaging, payment, calendar and document tests:

```powershell
python -m pytest tests/test_messaging_tools.py tests/test_payment_tools.py tests/test_calendar_tools.py tests/test_document_tools.py -q
```

Run only the Day 8 LLM configuration, prompt/registry/schema and tool-calling
agent tests:

```powershell
python -m pytest tests/test_llm_configuration.py tests/test_prompt_layer.py tests/test_agent_layer.py -q
```

The Day 8 tests are fully offline: they use a scripted fake chat model
(`tests/_day8_helpers.py`) and temporary SQLite stores (`SMB19_DB_PATH`,
`SMB19_TOOLS_DB_PATH`, `SMB19_DOCUMENTS_DIR`) so no live API key, network call
or repository database file is required.

Template evaluation conversations (still the template demo and not connected to
the Day 6, Day 7 or Day 8 layer):

```powershell
python evals/run_evals.py
```

### Docker (template)

```powershell
docker compose up --build
```

The Docker setup is inherited from the template and has not been validated for
SMB-19 yet.

## 11. Human approval workflow

Human approval is a core requirement, not an optional extra.

**Design rule:** the agent may read, calculate and draft freely, but it must
never publish a production or dispatch plan, or notify customers, without an
explicit human "yes".

How the scaffold implements the control pattern today:

1. Tools that change the outside world are listed in `NEEDS_APPROVAL` in
   `app/tools/__init__.py`.
2. When the agent requests such a tool, the graph stops at the `approval` node
   and stores the request in `pending_action`.
3. The API returns the pending action from `POST /chat`; the terminal demo
   prints it and asks `Approve? (y/n)`.
4. Only `POST /approve` with `{"approve": true}` (or `y` in the terminal) sets
   `approved = True` and lets the tool run.
5. A rejected or edited request is not executed.

For SMB-19, the approval gate will cover at minimum:

- publishing the daily production plan,
- publishing the dispatch plan,
- sending the plan to customers or other external parties.

The planner must be able to see the proposed plan and its explanations before
approving. The current `send_message` approval is a **template demo**, not the
SMB-19 publishing flow. The Day 7 messaging and payment tools are local
simulations only and are **not** wired into this approval flow; they neither
send real messages nor move money.

The Day 8 agent layer also enforces the release boundary deterministically: it
registers no production or dispatch release tools, and any release request is
returned with `status="needs_approval"`, `requires_human_approval=true`, an
explicit `approval_reason` and wording that no release has occurred. It never
treats silence, a timeout or missing approval as approval. The Day 8 layer is
still standalone and is not wired into the graph/API approval flow.

## 12. Current development status

**Day 8 of 20 — LLM and prompt layer: system prompt, tool calling and
structured output. Days 1-7 are complete; the full SMB-19 planning agent
remains under development.**

Done:

- Day 8: added the standalone prompt/tool-calling layer: reusable SMB-19
  system prompt (`app/prompts/system_prompt.py`, all 12 mandatory rules),
  18-tool LangChain registry (`app/prompts/tool_registry.py`,
  `get_agent_tools()` / `get_tool_map()`), strict Pydantic `AgentResponse`
  schema with deterministic safety guardrails
  (`app/prompts/structured_output.py`), reusable `SMB19Agent` / `run_agent()`
  (`app/prompts/agent.py`), and extended `app/llm.py` with safe
  credential/temperature validation while preserving the default offline
  `OfflineLLM` behaviour. Added offline tests
  `tests/test_llm_configuration.py`, `tests/test_prompt_layer.py` and
  `tests/test_agent_layer.py` (with shared helper `tests/_day8_helpers.py`).
  No provider package is installed and no live LLM call is made in tests. The
  layer is not wired into `TOOLS`, `app/graph.py` or `app/api.py`; release
  requests always require explicit plant manager approval and no release
  tools exist. `.env.example` adds the optional `LLM_TEMPERATURE` placeholder.
- Day 7: added `app/mock_store.py` (separate local mock SQLite store and
  shared validation helpers) and four dedicated tool modules:
  `app/tools/messaging_tools.py`, `app/tools/payment_tools.py`,
  `app/tools/calendar_tools.py` and `app/tools/document_tools.py`. Each has
  independently testable core functions plus optional LangChain wrappers,
  covered by `tests/test_messaging_tools.py`, `tests/test_payment_tools.py`,
  `tests/test_calendar_tools.py` and `tests/test_document_tools.py`. Messages
  and payments are local simulations only (no external channels/gateways and
  no money movement); calendar events are local; documents are metadata-only
  with safe relative file verification. None of these tools are wired into
  `TOOLS`, `app/graph.py` or `app/api.py` yet; the 20-table schema and CSVs are
  unchanged and local DB files are git-ignored.
- Day 6: added `app/database.py` (explicit 20-table schema allowlist,
  read-only SQLite connections, atomic CSV -> SQLite initializer),
  `app/tools/database_tools.py` (core lookup/search functions plus optional
  LangChain wrappers), `scripts/init_db.py`, and tests
  `tests/test_database.py` / `tests/test_database_tools.py`. The lookup/search
  tools are standalone and are **not wired into `TOOLS`, `app/graph.py` or
  `app/api.py` yet**. Local SQLite files are git-ignored and the source CSVs
  are unchanged.
- Day 5: [`DESIGN.md`](DESIGN.md) completed with the LangGraph agent
  architecture design (graph, state, tools and approval flow).
- Day 4: generated 448 rows across 20 UTF-8 CSV tables in `data/` plus
  `generation_manifest.json` with Faker `en_IN` (seed 42), deterministic
  offline templates, an optional `.env`/`app.llm` narrative enrichment path, a
  validator (`scripts/validate_data.py`), and [`DATA_CARD.md`](DATA_CARD.md)
  covering provenance, counts, validation, limitations and usage.
  `data/sample.json` remains untouched template demo data.
- Day 3: [`DATA_SCHEMA.md`](DATA_SCHEMA.md) completed with 20 table
  definitions covering customers, orders, products, BOM, RM/FG inventory,
  work centres and machines, machine capacity, production operations,
  production and dispatch planning, and human approval; includes a Mermaid ER
  diagram, fictional sample data, workflow examples and validation rules.
- Day 2: `PROBLEM.md` completed with target users, current workflow,
  manual-workflow limitations, exactly five user stories, scope, expected
  outcomes and the human approval requirement.
- Repository scaffold copied from `ziro-Internship/agent-template` (template
  demo content preserved and labelled).
- Python 3.12.10 virtual environment created in `.venv`.
- Core dependencies installed from `requirements.txt`.
- `.env.example` with placeholders only; `.gitignore` covers `.env`, `.venv`,
  caches and local media.
- Day 1 environment checker (`scripts/check_env.py`) and environment tests
  (`tests/test_environment.py`).
- Template test suite passing (details in `DAY1_SETUP_REPORT.md`).
- Git repository initialized on `main` with the Day 1 commit.

Not done yet (planned for later days):

- Wiring the Day 6 read-only database tools, Day 7 mock tools and the Day 8
  agent layer into the LangGraph graph/API, and implementing the remaining
  domain tools and planning graph.
- Testing the Day 8 agent layer end to end against a live model provider
  (the provider package and API key are optional and not installed by default).
- Replacing local simulated messaging/payment backends with approved real
  integrations where later required by the project brief.
- Plan explanation and approval screens.
- Evaluation conversations for planning quality.
- Deployment and adoption kit.

Nothing in this repository should be presented as a finished SMB-19 agent.

## 13. Rules for contributors

- Never commit `.env`, API keys, passwords, tokens or real customer data.
- Never overwrite or delete existing work; extend it.
- Raw datasets are read-only; generated data is clearly marked synthetic.
- Risky actions always wait for human approval.
- Keep the README and `DAY1_SETUP_REPORT.md` honest about what works.

---

**Internship:** Ziro.digital 20-Day Agent Internship · **Project:** SMB-19 ·
**Repository owner:** `ziro-Internship` · **Status:** under development.
