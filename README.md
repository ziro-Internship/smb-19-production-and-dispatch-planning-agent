# SMB-19 · Production & Dispatch Planning Agent

> An AI planning assistant that helps small and medium manufacturing businesses prepare a daily production and dispatch plan from orders, stock, BOM, and machine capacity — with a human approving the plan before it is published.

Built in the **Ziro.digital 20-Day Agent Internship** (GitHub organization: `ziro-Internship`).

> **Project status: under development (Day 4 of 20).**
> The repository currently contains the Ziro agent scaffold, a working Python
> environment, the Day 2 problem definition, the Day 3 synthetic data schema
> ([`DATA_SCHEMA.md`](DATA_SCHEMA.md)), the Day 4 synthetic dataset and data
> card ([`DATA_CARD.md`](DATA_CARD.md)), and this documentation. The SMB-19
> domain logic — order intake, inventory checks, BOM explosion, capacity
> planning, dispatch planning and plan publishing — **is not implemented yet**.
> The template demo graph and tools are placeholders and are clearly labelled as
> such below.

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
│   ├── graph.py                  LangGraph agent graph (template demo)
│   ├── llm.py                    Model selection + offline fallback
│   ├── state.py                  Graph state (messages, pending action, approval)
│   ├── prompts/system.md         System prompt (template placeholder)
│   └── tools/
│       ├── __init__.py           TOOLS list and NEEDS_APPROVAL set
│       └── example_tool.py       Demo lookup/send tools (template only)
├── config/client.yaml            Per-client settings (template placeholder)
├── data/
│   ├── README.md                 Synthetic-data policy
│   ├── *.csv                     20 generated SMB-19 synthetic tables (Day 4)
│   ├── generation_manifest.json  Generation provenance, sources and counts
│   └── sample.json               Demo records generated for the template
├── evals/
│   ├── conversations.yaml        Scripted test conversations (template demo)
│   └── run_evals.py              Eval runner
├── scripts/
│   ├── check_env.py              Day 1 environment checker
│   ├── generate_data.py          Day 4 synthetic data generator
│   └── validate_data.py          Day 4 dataset validator
├── tests/
│   ├── conftest.py               Makes `import app` work under pytest
│   ├── test_api.py               API tests
│   ├── test_environment.py       Day 1 environment checks
│   ├── test_graph.py             Graph tests
│   └── test_tools.py             Tool tests
├── .env.example                  Placeholder configuration (no secrets)
├── .gitignore                    Excludes .env, .venv, caches, media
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
complete for Day 3 as a design document, and Day 4 adds the generated synthetic
dataset plus [`DATA_CARD.md`](DATA_CARD.md); no SMB-19 domain logic is
implemented yet. `DESIGN.md`, `EVALS.md` and `ADOPTION.md` are still template
placeholders and will be filled in on their respective days.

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

### Current state (Day 4)

There is no SMB-19 planning application to run yet. Day 3 delivered the
synthetic data design in [`DATA_SCHEMA.md`](DATA_SCHEMA.md); Day 4 delivered
the generated CSVs, manifest, validator and [`DATA_CARD.md`](DATA_CARD.md).
The commands below exercise the **template scaffold** only, to prove the
environment and approval wiring work. They do not produce a production or
dispatch plan.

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

```powershell
python -m pytest -q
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

**Day 4 of 20 — synthetic dataset generation and data card. Day 1 repository
and environment setup, Day 2 problem definition and Day 3 schema design are
complete; the SMB-19 agent remains under development.**

Done:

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

- Domain tools and planning graph.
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
