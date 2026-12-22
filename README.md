# SMB-19 · Production & Dispatch Planning Agent

> An AI planning assistant that helps small and medium manufacturing businesses prepare a daily production and dispatch plan from orders, stock, BOM, and machine capacity — with a human approving the plan before it is published.

Built in the **Ziro.digital 20-Day Agent Internship** (GitHub organization: `ziro-Internship`).

> **Project status: under development (Day 6 of 20).**
> The repository currently contains the Ziro agent scaffold, a working Python
> environment, the Day 2 problem definition, the Day 3 synthetic data schema
> ([`DATA_SCHEMA.md`](DATA_SCHEMA.md)), the Day 4 synthetic dataset and data
> card ([`DATA_CARD.md`](DATA_CARD.md)), the Day 5 agent design
> ([`DESIGN.md`](DESIGN.md)), the Day 6 local SQLite data-access layer and
> read-only **database lookup and search** tools, and this documentation. The
> Day 6 tools are standalone foundations: they are **not yet wired into the
> LangGraph workflow, `TOOLS`, or the API**. The wider SMB-19 domain logic —
> order intake, inventory checks, BOM explosion, capacity planning, dispatch
> planning and plan publishing — **is not implemented yet**. The template demo
> graph and tools are placeholders and are clearly labelled as such below.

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
| Model provider | Optional, chosen in `.env` | none installed yet |

Model providers are optional: with `LLM_MODEL` empty the scaffold runs in
offline rule-based mode, so the graph and tests work without an API key.

## 6. Repository structure

```
smb-19-production-and-dispatch-planning-agent/
├── .github/workflows/tests.yml   CI: install dependencies and run tests
├── app/
│   ├── __init__.py
│   ├── api.py                    FastAPI app: /health, /chat, /approve
│   ├── database.py               Day 6 SQLite schema allowlist, read-only connections, CSV initializer
│   ├── graph.py                  LangGraph agent graph (template demo)
│   ├── llm.py                    Model selection + offline fallback
│   ├── state.py                  Graph state (messages, pending action, approval)
│   ├── prompts/system.md         System prompt (template placeholder)
│   └── tools/
│       ├── __init__.py           TOOLS list and NEEDS_APPROVAL set (template tools only)
│       ├── database_tools.py     Day 6 core lookup/search functions + optional LangChain wrappers
│       └── example_tool.py       Demo lookup/send tools (template only)
├── config/client.yaml            Per-client settings (template placeholder)
├── data/
│   ├── README.md                 Synthetic-data policy
│   ├── *.csv                     20 generated SMB-19 synthetic tables (Day 4)
│   ├── generation_manifest.json  Generation provenance, sources and counts
│   ├── smb19.db                  Optional local SQLite build (generated, git-ignored)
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
│   ├── test_api.py               API tests
│   ├── test_database.py          Day 6 database layer/initializer tests
│   ├── test_database_tools.py    Day 6 lookup/search tool tests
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
The planning workflow itself (order intake, inventory/BOM/capacity planning,
drafting and publishing plans) is not implemented yet, and the new database
tools are not yet connected to the template graph or API. `EVALS.md` and
`ADOPTION.md` are still template placeholders and will be filled in on their
respective days.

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
LLM (see section 9):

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
| `LLM_MODEL` | No | Provider and model, e.g. `google_genai:gemini-2.5-flash`. Empty = offline mode. |
| `SMB19_DB_PATH` | No | Local SQLite database path for the Day 6 read-only tools. Empty = `data/smb19.db`. The database must be initialized separately (section 10). |
| `GOOGLE_API_KEY` | Only for Gemini | Google AI API key |
| `OPENAI_API_KEY` | Only for OpenAI | OpenAI API key |
| `GROQ_API_KEY` | Only for Groq | Groq API key |
| `LANGFUSE_PUBLIC_KEY` | No | Optional tracing (later day) |
| `LANGFUSE_SECRET_KEY` | No | Optional tracing (later day) |
| `LANGFUSE_HOST` | No | Tracing endpoint |

Rules:

- Use one provider, not several.
- Keep real keys only in `.env`, never in code, docs, issues or chat.
- The scaffold runs offline with no keys at all; tests do not need them.
- `SMB19_DB_PATH` is read from the process environment. The API and terminal
  demo load `.env` at startup; for standalone scripts, either export the
  variable in your shell (for example
  `$env:SMB19_DB_PATH = "C:\path\to\smb19.db"` in PowerShell) or pass a path
  explicitly to the core functions / `scripts/init_db.py --db`.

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

### Current state (Day 6)

There is no SMB-19 planning application or planning workflow to run yet. Day 3
delivered the synthetic data design in [`DATA_SCHEMA.md`](DATA_SCHEMA.md); Day 4
delivered the generated CSVs, manifest, validator and
[`DATA_CARD.md`](DATA_CARD.md); Day 5 documented the agent architecture in
[`DESIGN.md`](DESIGN.md); Day 6 adds the local SQLite initializer and standalone
read-only lookup/search tools described above. Those tools are not wired into
the graph or API. The commands below exercise the **template scaffold** only,
to prove the environment and approval wiring work. They do not use the Day 6
database tools and do not produce a production or dispatch plan.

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

Run all tests (they use temporary SQLite databases and require no network
access or live LLM):

```powershell
python -m pytest -q
```

Run only the Day 6 database layer and lookup/search tool tests:

```powershell
python -m pytest tests/test_database.py tests/test_database_tools.py -q
```

Template evaluation conversations (still the template demo and not connected to
the Day 6 database tools):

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
SMB-19 publishing flow.

## 12. Current development status

**Day 6 of 20 — database lookup and search tools. Days 1-5 (repository and
environment setup, problem definition, schema design, synthetic dataset and
agent architecture design) are complete; the full SMB-19 planning agent remains
under development.**

Done:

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

- Wiring the Day 6 read-only database tools into the agent graph/API, and the
  remaining domain tools and planning graph.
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
