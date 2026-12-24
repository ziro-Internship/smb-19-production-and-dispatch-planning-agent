# Agent Design — SMB-19 Production & Dispatch Planning Agent

> **Day 5 deliverable — Ziro.digital 20-Day Agent Internship**
>
> **Status:** design for review. This document defines the intended LangGraph
> architecture for SMB-19. It does **not** claim that the full SMB-19 domain
> planning graph, planning tools, plan-approval workflow or audit store are
> implemented (see the Day 11 update below for the narrower core workflow and
> guardrails that now exist).
>
> **What exists today:** the generic Ziro agent scaffold in `app/` (demo graph,
> demo tools, `/health`, `/chat`, `/approve`), the Day 2 problem definition
> ([`PROBLEM.md`](PROBLEM.md)), the Day 3 schema design
> ([`DATA_SCHEMA.md`](DATA_SCHEMA.md)), and the Day 4 synthetic dataset plus data
> card ([`DATA_CARD.md`](DATA_CARD.md)). The template graph does not read the
> SMB-19 CSV dataset and does not produce production or dispatch plans.
>
> **Implementation update (Day 11):** since the Day 5 design, Days 6-8 added
> the local SQLite dataset/tool layers (lookup/search plus simulated messaging,
> payment, calendar and document-metadata tools), the SMB-19 prompt/registry,
> strict structured response schema and tool-calling agent. Days 9-11 added the
> seven-node LangGraph workflow in `app/graph.py` with checkpointed state,
> explicit `interrupt()`/`Command(resume=...)` plant-manager approval
> checkpoints (now also gating simulated message sends and payment create/update
> operations through operation-bound approvals), deterministic Python `Decimal`
> calculation guardrails, input/security validation, fail-closed tool policies
> and guarded local keyword RAG. The 16-stage SMB-19 domain planning workflow,
> real authentication/role verification, durable approval/audit persistence and
> release tooling remain **proposed/not implemented**; the design below keeps
> that target separate from what is implemented today.

**How to read this document**

- **Existing** means code or data that is present in the repository today.
- **Scaffold only** means a generic template feature that demonstrates a
  pattern but is not an SMB-19 domain implementation.
- **Proposed** means designed in this document but **not implemented**.
- The Day 4 synthetic dataset is referred to as the **SMB-19 dataset**; the
  unrelated template demo file `data/sample.json` is not part of it.

---

## A. System Overview

### A.1 What the Production & Dispatch Planning Agent does

SMB-19 is a proposed AI **planning assistant** for small and medium
manufacturing businesses. It is intended to help an operations team prepare a
daily **production plan** and a matching **dispatch plan** from five inputs:

1. customer orders and order lines;
2. finished-goods (FG) inventory and active stock allocations;
3. raw-material (RM) inventory;
4. single-level Bills of Materials (BOM) per product; and
5. CNC and assembly machine capacity by machine, date and shift.

The agent is meant to:

- read the relevant planning-day inputs from the SMB-19 planning store;
- validate the request and the loaded data before planning;
- separate what can be supplied from FG stock from what must be produced;
- calculate BOM-derived material requirements and flag shortages before
  production is promised;
- check routing operations and machine/shift capacity, avoiding retired and
  unavailable machines;
- prepare a **draft** production plan and a matching **draft** dispatch plan
  with order, stock, material and capacity explanations on each line;
- validate both drafts against the schema's planning rules;
- pause for an explicit decision from an authorised human reviewer; and
- produce a final recommendation and an audit record.

It is **not** an autonomous planner or an ERP replacement. It does not create
purchase orders, set prices, control machines, mutate source inventory, contact
customers or release plans without human approval.

### A.2 Users

The primary users are defined in [`PROBLEM.md`](PROBLEM.md#2-target-users):

| User | Main responsibility | What SMB-19 should provide |
|---|---|---|
| **Production planner / planning engineer** | Convert orders into a feasible daily production plan. | A consolidated view of orders, FG cover, RM requirements, BOM needs and machine capacity, with conflicts and assumptions highlighted. |
| **Dispatch coordinator** | Decide what is ready to ship and group dispatches. | A dispatch draft prepared alongside production, showing FG-sourced, production-sourced and mixed items with readiness times. |
| **Operations manager / plant manager** | Own operational commitments and resolve exceptions. | A reviewable package with explanations, validation results, warnings and exact plan versions before release. |
| **Business owner / production head** | Remain accountable for customer commitments and operational risk. | Confidence that no production or dispatch commitment is released without an explicit, attributable human decision. |

Supporting users remain stores/inventory clerks, machine-shop/assembly
supervisors and the order desk; they provide or confirm data but do not operate
the agent workflow directly.

### A.3 Role of LangGraph

LangGraph is the proposed orchestration layer for SMB-19. It is suited to this
workflow because it provides:

- an explicit **state graph** with named nodes and conditional edges, so the
  planning sequence is inspectable and testable rather than hidden in a prompt;
- a shared, typed state that carries loaded snapshots, draft plans, validation
  results, warnings, errors and approval feedback between nodes;
- **checkpointing** of graph state against a `thread_id`, allowing a run to stop
  at a human approval checkpoint and resume later;
- first-class **human-in-the-loop** support through `interrupt()` and
  `Command(resume=...)` (used by the implemented Day 9-11 workflow for
  plant-manager approval checkpoints); and
- deterministic routing functions that can enforce retry limits and safe
  stopping.

The repository contains a generic Day 5 template graph in `app/graph.py`
(`agent`, manual `approval`, `tools` nodes) and the Day 9-11 seven-node SMB-19
workflow (`input_validation`, `request_processing`, `agent_execution`,
`tool_result_processing`, `human_approval`, `final_response`,
`error_handling`). That workflow implements conversation, approved
lookup/search and simulated tools, guarded local RAG, explicit operation-bound
approvals and deterministic calculation/input guardrails; the full SMB-19
domain planning specialisation remains proposed in Sections B-G.

An LLM, if configured, is intended to help interpret a natural-language request
and explain results in plain language. It must **not** calculate BOM or
capacity values, invent records, decide validation outcomes, approve a plan or
release anything. All numeric and state-changing operations belong in
deterministic tools and services.

### A.4 Why human approval is required

The governing principle from [`PROBLEM.md`](PROBLEM.md#9-human-approval-requirement)
is:

> **The agent prepares; the human decides; the system records the decision.**

Human approval is mandatory because production and dispatch plans create
external commitments, consume scarce materials and machine time, and affect
customer delivery promises. Errors in order priority, stock interpretation,
BOM quantities or capacity can stop the shop floor or miss a customer
commitment. The human reviewer remains accountable for the plan and for any
override of a flagged shortage or capacity conflict.

The design therefore enforces these rules:

- No production or dispatch plan may be released by the agent.
- Only an explicit decision by an identified, active and authorised human may
  record `approved`, `rejected` or `changes_requested`.
- **Silence, a timeout, a missing resume payload, an LLM message or a boolean
  state flag must never be treated as approval.**
- Approval must reference the **exact plan ID and version number** reviewed.
- An approved plan is still **not released** until a separate, explicit
  human-triggered release action is performed outside the agent graph.
- A material change after approval requires a new plan version and fresh
  approval; released or superseded versions are never rewritten.
- Rejected or changes-requested versions cannot be released.

### A.5 Design principles

1. **Deterministic planning math.** BOM, shortage, duration and validation
   formulas come from tools/services, not from an LLM.
2. **Read-only source snapshots.** Source CSVs or future source systems are
   read as snapshots; the agent never edits orders, inventory, BOM, capacity or
   historical plans.
3. **Versioned proposals.** Drafts are versioned plan records. A revision
   supersedes an earlier version rather than overwriting it.
4. **Explain every line.** Each production job and dispatch item carries its
   order-line, stock, material, machine and constraint rationale.
5. **Fail safe.** Blocking issues stop submission; retries are bounded; every
   terminal outcome is explained and audited.
6. **No hidden release path.** There is no release tool in the agent. Human
   approval and release remain separate controlled actions.

---

## B. Architecture Overview

### B.1 Flow from user request to final recommendation

The intended flow is:

1. **Request intake.** A planner or coordinator submits a planning request
   (for example, a planning date and optional order/route scope). The system
   assigns a `request_id` and `thread_id`.
2. **Data loading.** The graph loads the relevant orders, FG/RM stock, BOM,
   routing operations, machines and shift capacity from the planning store.
3. **Input and data validation.** The request and snapshots are checked for
   schema validity, required references, date consistency, stock arithmetic and
   data completeness.
4. **Order and inventory analysis.** Active order lines are compared with
   usable FG stock and active allocations. The uncovered production quantity
   is calculated; hold and quarantine stock is excluded.
5. **Material feasibility.** BOM requirements are calculated per production
   lot and compared with net uncommitted RM stock. Shortages block submission
   and are reported to the planner.
6. **Capacity feasibility.** Routing operations and available machine/shift
   minutes are checked for retired or unavailable equipment and bottleneck
   conflicts.
7. **Draft production plan.** A versioned draft production plan is built with
   operation-level jobs, machines, sequence, start/end times, durations,
   material checks and constraint notes.
8. **Draft dispatch plan.** A versioned draft dispatch plan is built from
   usable FG stock and final production operations, with source type,
   production linkage and `ready_at` times.
9. **Validation.** Both drafts are validated against `DATA_SCHEMA.md` rules.
   Blocking errors trigger a bounded revision or a safe stop; warnings are
   retained and shown to the reviewer.
10. **Human approval checkpoint.** Valid drafts are submitted for approval and
    the graph interrupts. Only an explicit human resume payload can record a
    decision.
11. **Finalisation, audit and response.** Once a path reaches a terminal
    outcome (approved-for-release, rejected, revision required, blocked or
    correction required), the graph produces a final recommendation, appends
    audit records, and ends. If no valid human resume arrives, the graph remains
    paused at the approval checkpoint rather than finalising or releasing.
    Actual release remains a separate human-triggered action outside the agent.

### B.2 Components and implementation status

*Status updated for Day 11; the "Proposed SMB-19 responsibility" column remains
the target design, not a claim of completed domain functionality.*

| Component | Status | Current repository reality | Proposed SMB-19 responsibility |
|---|---|---|---|
| **User interface / API** | **Partially implemented (template + core workflow)** | FastAPI in `app/api.py` exposes `/health`, `/chat` and `/approve`. With `LLM_MODEL` empty it serves the template graph; when configured it serves the Day 9-11 seven-node graph, validates thread ids/message bounds with Pydantic, resumes a pending interrupt with `Command(resume=...)` (including optional `operation_id`), and rejects `/approve` on the SMB-19 graph when no pending approval exists without invoking the workflow or writing state. Still no real authentication, server-side role verification, planning/review endpoints or review screen. | Planning request intake, review-package endpoints/screen, explicit per-plan decisions, safe error responses, resume with validated human payload, and a separate human-triggered release action. |
| **LangGraph orchestration** | **Core workflow implemented (Days 9-11); domain planning proposed** | `app/graph.py` builds a seven-node `StateGraph`: `input_validation -> request_processing -> agent_execution -> tool_result_processing -> human_approval -> final_response`, with `error_handling` for safe failure paths, thread-scoped checkpointing and `interrupt()`/`Command(resume=...)`. Day 10 adds conversation memory and conditional local keyword RAG; Day 11 adds a per-request tool policy that pauses simulated message/payment tools for operation-bound approval, deterministic Decimal calculation short-circuiting, input/security validation and fail-closed tool/RAG guardrails inside these nodes. The legacy template graph remains via `build_template_graph()`. | The 16-stage SMB-19 domain `StateGraph` with planning-specific nodes, conditional edges, bounded retries and an `interrupt()`/`Command(resume=...)` approval node. |
| **Shared agent state** | **Core state implemented (Days 9-11); domain state proposed** | `app/state.py` defines `AgentState` with request/session/scope, planning context, tool evidence, retrieval context/sources, memory metadata, explicit approval status/reason/feedback, Day 11 `pending_operation` and `operation_execution`, sanitized errors, `final_response` and execution metadata. Template state is kept separately for scaffold compatibility. | `PlanningState` carrying read-only snapshots, material requirements, validation, warnings/errors, versioned plan drafts, approval package and audit references. |
| **Checkpointer / persistence** | **In-process only** | `build_graph()` defaults to in-memory `MemorySaver` keyed by `thread_id`; state (including paused approvals and conversation history) is lost when the process stops. No durable checkpointer, planning store or audit store is configured. | A durable checkpointer keyed by `thread_id` for approval checkpoints, plus persisted plan versions and approval rows. Durable storage is **not yet configured**. |
| **Data access layer** | **Implemented for read-only lookup/search (Day 6); planning snapshots proposed** | `app/database.py` holds the explicit 20-table schema allowlist, read-only SQLite connections and atomic CSV -> SQLite initializer; `app/tools/database_tools.py` exposes lookup/search; `app/mock_store.py` holds the separate Day 7 local mock store. CSVs remain unchanged. | Typed read-only planning snapshot queries, deterministic validation and source timestamps over the planning store. |
| **Business logic and validation tools** | **Tool layer implemented (Days 6-8); domain logic proposed** | `app/prompts/tool_registry.py` registers 18 approved wrappers for the agent: 2 database lookup/search plus Day 7 simulated messaging, payment, calendar and document-metadata tools (local simulations only). Day 11 adds deterministic Python `Decimal` calculation helpers/expression evaluation and input/tool-argument validation in `app/graph.py`, but no SMB-19 domain planning, draft, validation, audit or release tool exists. | Proposed domain tools in Section E: order/stock/BOM/capacity reads, calculations, draft creation, validation, approval recording and audit logging. |
| **LLM layer** | **Implemented and wired (Days 8-11); live not exercised** | `app/llm.py` provides `OfflineLLM`/template fallback and optional `get_llm()`; `app/prompts/system_prompt.py` holds the SMB-19 system prompt; `SMB19Agent` (`app/prompts/agent.py`) is wired into `agent_execution`, accepts bounded history plus guarded retrieved context, and supports a per-request `tool_policy` hook that defers/block sensitive tools fail-closed. Verified calculations and some validation paths never invoke the model. All tests use offline fake models; no live provider package is installed. | Optional request interpretation and plain-language explanation only. No arithmetic, no source-data invention, no approval authority. |
| **Human approval interface** | **Core checkpoint implemented (Days 9-11); review/roles proposed** | The Day 9-11 `human_approval` node interrupts for release requests and for sensitive simulated messaging/payment operations. `resume_approval()` validates an explicit decision and plant-manager role (documented aliases), binds approvals to the exact pending `operation_id` when supplied and records feedback; approved message/payment tools execute once with verified outcome evidence, while invalid/rejected/duplicate decisions never execute. Release requests still record a decision only and block sensitive tools; no release is executed. The API `/approve` sends a fixed payload identity; there is no real authentication, version-specific planning review package, durable approval row or audit log. | Version-specific review package, explicit approve/reject/changes-requested actions, active-approver checks, interrupt/resume, append-only approval rows and feedback storage. |
| **Final recommendation and audit logging** | **Structured response implemented; domain recommendation/audit proposed** | `app/prompts/structured_output.py` and the Day 9-11 graph produce the eight-field `AgentResponse` with deterministic guardrails, canonical RAG source citations, safe no-match/unavailable handling, operation execution evidence and safe calculation/approval outcomes; the template graph still returns the last chat message. No SMB-19 plan recommendation builder or append-only audit log exists. | Structured final recommendation for the user and append-only audit events containing request, actor, plan version, validation outcome and decision metadata. |

### B.3 Component architecture diagram

The diagram below shows the proposed component boundaries. Green solid nodes are
existing or scaffold components; amber dashed nodes are proposed. The agent
plans and records decisions, but **never owns the release action**.

```mermaid
flowchart LR
    classDef existing fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef proposed fill:#fff8e1,stroke:#b26a00,stroke-dasharray: 6 4,color:#5d4037
    classDef human fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    classDef data fill:#f3e5f5,stroke:#6a1b9a,color:#4a148c

    subgraph CHANNEL["Channel and approval"]
        UI["Proposed SMB-19 planning and review API/UI<br/>request, review package, explicit decision"]:::proposed
        APIEX["Existing FastAPI app<br/>/health, /chat, /approve<br/>(template offline; Day 9-11 graph when LLM_MODEL is set)"]:::existing
        HUMAN["Authorised human reviewer"]:::human
        RELEASE["Proposed human-triggered release action<br/>(outside the agent graph)"]:::human
    end

    subgraph ORCH["LangGraph orchestration"]
        GRAPH["Proposed SMB-19 StateGraph<br/>nodes and conditional edges"]:::proposed
        STATE["Proposed PlanningState<br/>plus durable checkpointer<br/>(AgentState + MemorySaver exist)"]:::proposed
        LLM["Existing LLM layer<br/>OfflineLLM fallback and optional get_llm()"]:::existing
    end

    subgraph LOGIC["Tools and data access"]
        TOOLS["Proposed domain tools<br/>15 read, calculate, draft, validate,<br/>record and audit tools"]:::proposed
        DAL["Proposed data access and service layer<br/>read-only snapshots and rule checks"]:::proposed
        VALIDATOR["Existing scripts/validate_data.py<br/>reusable independent validator"]:::existing
    end

    subgraph STORES["Data and audit stores"]
        CSV[("Existing synthetic SMB-19 dataset<br/>20 CSV tables, 448 rows + manifest")]:::data
        PLANSTORE[("Proposed planning store<br/>draft, pending, decided and<br/>versioned plan records")]:::proposed
        AUDIT[("Proposed append-only audit log")]:::proposed
    end

    HUMAN -->|"planning request"| UI
    HUMAN -->|"explicit approve, reject or revise"| UI
    UI --> GRAPH
    APIEX -.->|"wires graph (template or Day 9-11)"| GRAPH
    GRAPH <--> STATE
    GRAPH -->|"optional intent and explanation"| LLM
    GRAPH --> TOOLS
    TOOLS --> DAL
    TOOLS --> VALIDATOR
    DAL -->|"read-only snapshots"| CSV
    DAL -->|"new draft versions, submit status,<br/>approval rows only"| PLANSTORE
    TOOLS -->|"append-only action log"| AUDIT
    GRAPH -.->|"interrupt: review package"| UI
    UI -.->|"Command resume: validated human payload"| GRAPH
    HUMAN -->|"separate explicit release step<br/>only for exact approved version"| RELEASE
    RELEASE -.->|"release metadata outside agent"| PLANSTORE
```

The diagram shows the proposed target component boundaries. The Day 9-11
workflow in `app/graph.py` is an existing seven-node `StateGraph` (conversation,
approved lookup/search and mock-only simulated tools, guarded local RAG, an
`interrupt()`/`resume` approval checkpoint for release requests and sensitive
mock operations, deterministic `Decimal` calculations and input/security
guardrails) with `AgentState` and in-process `MemorySaver`; it is the green
existing counterpart of the amber proposed 16-stage domain-planning graph,
`PlanningState`, planning store and audit log above.

### B.4 System boundaries and trust assumptions

- **Source systems are read-only.** The 20-table synthetic dataset is the
  present source snapshot. The agent may read it; it may not update source
  orders, inventory, BOM, operations or machine capacity. Future ERP
  integration, if approved later, would need a separate read-only adapter
  design.
- **Draft writes are confined to the planning store.** Proposed tools may
  create new versioned draft plan rows in the SMB-19 planning store and record
  approval decisions there. They may not modify released, superseded or
  cancelled history.
- **Release is outside the agent.** No proposed graph tool sets `released_at`
  or `released_by_approver_id`. A future release endpoint/UI action would be
  separately authorised, idempotent and human-triggered.
- **The LLM is not a system of record.** It can help phrase a request or
  explanation, but tool inputs and routing decisions must be validated by
  deterministic code.
- **Authentication is not yet implemented.** The Day 3 schema stores an
  approver directory without passwords. Identity verification, session
  handling, a role matrix and escalation rules must be designed and built
  before any real approval workflow is used.

---

## C. LangGraph State Design

### C.1 Relationship to the existing scaffold state

The Day 5 scaffold state in `app/state.py` was:

```python
class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    pending_action: dict[str, Any] | None
    approved: bool
```

That shape now survives only as `TemplateAgentState`, used by the legacy
template graph and its original API/tests. Its three fields are:

- `messages` — append-reduced chat history;
- `pending_action` — a generic template tool-call dictionary;
- `approved` — a manual boolean set by the template approval path.

These fields are **not** used by the Day 9-11 SMB-19 workflow and are not an
acceptable SMB-19 approval mechanism: a boolean flag or generic tool-call
dictionary cannot capture the exact pending operation, role-checked decision,
rejection or execution outcome, and treating it as approval would bypass the
human-approval checkpoint.

**Current Day 9-11 `AgentState`.** The SMB-19 workflow's `AgentState` in
`app/state.py` holds `user_request`, `session_id`, bounded `messages`,
`memory_context`, `intent`, `execution_status`, `tool_calls`, `tool_results`,
`planning_context`, `retrieval_context`, `sources`, `requires_human_approval`,
`approval_reason`, `approval_status`, `approval_feedback`, the Day 11
`pending_operation` and `operation_execution`, sanitized `error`,
`final_response` and `execution_metadata`. It has **no** boolean `approved`
flag or generic `pending_action`. The approval-related fields are:

| Day 9-11 field | Meaning |
|---|---|
| `requires_human_approval` | Whether the current request must pause at the `human_approval` checkpoint (release requests and sensitive simulated messaging/payment operations). |
| `approval_status` | One of `not_required`, `pending`, `approved`, `rejected`, `changes_requested` or `invalid`; set by the checkpoint/decision handling, never inferred from LLM text or a boolean state flag. |
| `approval_feedback` | Structured decision or validation feedback (for example the explicit decision, validity/reason codes such as `operation_mismatch`, or approver details) for the current request. |
| `pending_operation` | Canonical record of the single simulated messaging or payment operation awaiting approval — including `operation_id` (`op-<16 hex>`), `kind` (`messaging`/`payment`), `tool_name`, exact normalized `args`, summary, `status="pending"`, `executed=False` and `simulation="local_mock_only"` — or `None`. |
| `operation_execution` | Verified outcome of the decided operation — decision, approver id/role, `executed`, `ok`, `outcome`, verified tool result/evidence and error — or `None`; populated only after a decision and never more than once. |

Approval is not inferred from state alone. A sensitive simulated operation is
stored as one canonical pending record, and execution requires an explicit
role-checked, operation-bound resume payload; each run resets
approval/pending/execution fields so caller-supplied forged state cannot carry
approval forward. The proposed target state keeps `messages` for conversational
compatibility but replaces the single boolean approval flag with explicit,
version-aware approval fields and an approval record. The scaffold's `approved`
flag and manual `update_state(..., {"approved": True}, as_node="agent")`
pattern are **not** an acceptable domain approval mechanism.

This state still lacks the domain fields proposed below (versioned plan drafts,
snapshots, validation counts, append-only audit references) because the domain
planning tools and store are not implemented. Approver role/id in the resume
payload are asserted, not authenticated.

| Scaffold field | Proposed treatment | Reason |
|---|---|---|
| `messages` | Kept as optional chat history with `add_messages` reducer. | Useful for conversational intake and explanation; never authoritative for approval or numeric truth. |
| `pending_action` | Replaced by the structured approval package plus `approval_status` and `approval_feedback`. | SMB-19 approval is for exact plan versions, not a generic tool-call dictionary. |
| `approved` | Removed from the domain flow; replaced by `approval_status`, `approval_feedback` and an append-only `approvals` row. | A boolean flag cannot capture approver identity, timestamp, exact plan version, rejection/revision or auditability, and must never release plans. |

### C.2 Proposed shared state

The following `PlanningState` is **proposed and not present in the codebase**.
It can be implemented in a future `app/state.py` or a new module without
changing the plan schema.

```python
from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

ApprovalStatus = Literal[
    "not_requested",
    "pending",
    "approved",
    "rejected",
    "changes_requested",
    "invalid",
]

class PlanningState(TypedDict, total=False):
    # Request and traceability
    request_id: str
    user_request: dict[str, Any]
    planning_date: str                 # YYYY-MM-DD

    # Read-only loaded snapshots
    customer_orders: list[dict[str, Any]]
    inventory_data: dict[str, Any]     # finished_goods + raw_materials snapshots
    bom_data: dict[str, list[dict[str, Any]]]
    machine_capacity: dict[str, Any]   # work centres, machines, operations, capacity

    # Planning artefacts
    order_analysis: dict[str, Any]    # FG cover, open demand, proposed split
    material_requirements: dict[str, Any]
    production_plan: dict[str, Any] | None
    dispatch_plan: dict[str, Any] | None

    # Validation and issues
    validation_results: dict[str, Any]
    warnings: Annotated[list[dict[str, Any]], add]
    errors: Annotated[list[dict[str, Any]], add]

    # Human approval
    approval_status: ApprovalStatus
    approval_feedback: list[dict[str, Any]]

    # Final response and audit
    final_response: dict[str, Any] | None
    audit_event_ids: Annotated[list[str], add]

    # Loop safety and scaffold compatibility
    retry_count: int
    revision_count: int
    messages: Annotated[list[BaseMessage], add_messages]
```

### C.3 Field definitions and update responsibility

Every required state field is defined below, along with the nodes that write
it. Nodes may read any field. Loaded source snapshots are treated as immutable
after `load_manufacturing_data`.

| Field | Type / initial value | Purpose | Updated by |
|---|---|---|---|
| `request_id` | `str`; generated at intake | Unique trace and idempotency identifier for the request; used by audit and duplicate-request checks. | `receive_request` (set once); read by all nodes and `save_agent_action_log`. |
| `user_request` | `dict`; raw text plus parsed scope (`raw_text`, `requested_by`, optional `order_ids`, route/scope hints, constraints) | Preserves what the user asked for and the normalised interpretation without treating LLM output as truth. | `receive_request` (raw and initial parse); `validate_input_data` (annotates validation outcome). |
| `planning_date` | `str` (`YYYY-MM-DD`); required | Single planning day for the daily schedule and all date-filtered reads. | `receive_request` (extract/normalise); `validate_input_data` (validate format and scope). |
| `customer_orders` | `list[dict]`; `[]` | Order headers and lines in scope with customer, product, quantity, due date, priority, status and source snapshot metadata. | `load_manufacturing_data` (replace with read-only snapshot); `validate_input_data` (annotations only). |
| `inventory_data` | `dict`; `{}` | FG stock rows, active FG allocations, RM stock rows and computed net availability as of plan time; includes hold/quarantine flags. | `load_manufacturing_data` (replace); read by order analysis, material checks, dispatch generation and validation. |
| `bom_data` | `dict[product_id, list[bom_line]]`; `{}` | Single-level BOM per product: material, quantity per unit, scrap percent, unit of measure. | `load_manufacturing_data` (replace); read by material calculation and validation. |
| `machine_capacity` | `dict`; `{}` | Work centres, machines, routing operations, and capacity rows by machine/date/shift with availability status and downtime. | `load_manufacturing_data` (replace); read by capacity check, plan generation and validation. |
| `order_analysis` | `dict`; `{}` | Per-order-line FG cover, active allocations, open quantity to manufacture, proposed stock/production split and priority/due-date context. Contain draft analysis only; it does not mutate source stock. | `analyze_orders_inventory`; cleared/recomputed in revision loops via `analyze_orders_inventory`. |
| `material_requirements` | `dict`; `{}` | Per-lot and per-plan BOM demand with `required_qty`, `available_qty_at_plan`, `shortage_qty`, `allocation_status` and explanation. | `check_bom_materials` (from `calculate_material_requirements` and `check_material_availability`); recomputed on revisions. |
| `production_plan` | `dict \| None`; `None` | Proposed versioned production plan header, operation-level items, material checks, status, summary and supersession reference. | `generate_production_plan` (new draft); `human_approval` via `submit_for_approval` (pending status) and `record_approval` (decision status). Never set to `released` by a node. |
| `dispatch_plan` | `dict \| None`; `None` | Proposed versioned dispatch plan header, dispatch items with source, linked final production operation, `ready_at` and notes. | `generate_dispatch_plan` (new draft); `human_approval` via `submit_for_approval` and `record_approval` for status only. Never set to `released` by a node. |
| `validation_results` | `dict`; sectioned results for input, material, capacity, production and dispatch checks with `blocking_errors`, `warnings`, `checks` and overall status | Structured evidence for routing and for the human reviewer; blocking errors prevent submission. | `validate_input_data`, `check_bom_materials`, `check_machine_capacity`, `validate_plans` (which aggregates production and dispatch validation); reset or amended on revision. |
| `warnings` | `list[dict]`; `[]` (append reducer) | Non-blocking findings, assumptions and disclosed exceptions (for example partial shift capacity or route caveats) that must remain visible to the reviewer. | Appended by validation/planning nodes: `validate_input_data`, `analyze_orders_inventory`, `check_machine_capacity`, `generate_production_plan`, `generate_dispatch_plan`, `validate_plans`, `prepare_revision`. |
| `errors` | `list[dict]`; `[]` (append reducer) | Blocking issues that prevent planning, submission or release, with code, message, source node and blocking flag. | Appended by `validate_input_data`, `request_correction`, `report_data_issue`, `flag_material_shortage`, `flag_capacity_conflict`, `flag_plan_blocker`, `flag_revision_limit`, `safe_stop_invalid_approval`, `human_approval` (invalid payload). |
| `approval_status` | `ApprovalStatus`; `"not_requested"` | Overall package approval state. `pending` means interrupted and awaiting a valid human decision; it never means approved. `approved` requires an explicit `approved` record for every submitted plan version. | `receive_request` (initialize `"not_requested"`); `human_approval` (set `"pending"` before `interrupt()`, then set from `record_approval` result; `"invalid"` if resume validation fails). No other node may set approval outcomes. |
| `approval_feedback` | `list[dict]`; `[]` | Explicit human decision payload(s) and recorded feedback per plan version, mirroring `approvals` fields (`approval_id`, `plan_type`, plan ID, `plan_version`, `approver_id`, `decision`, `decision_at`, `comments`). | `receive_request` (initialize `[]`); `human_approval` after resume (replace/append recorded decisions returned by `record_approval`); preserved through revision for audit context. |
| `final_response` | `dict \| None`; `None` | Structured recommendation for the API/UI: outcome, summary, exact plan references, disclosed warnings, next human action and explicit `release_status` showing the agent did not release. | `finalize_recommendation` only (for every terminal path: approved, rejected, changes requested, blocked, correction required, safe stop). |
| `audit_event_ids` | `list[str]`; `[]` (append reducer) | IDs returned by the audit logger, linking the graph state to append-only audit events. | `save_audit` (and optionally individual tools if per-action logging is enabled later); appended via `save_agent_action_log` results. |
| `retry_count` | `int`; `0` | Number of automatic planning/validation revision attempts in this request. | `receive_request` (initialize `0`); `revise_plan` (increment, bounded by `MAX_PLANNING_RETRIES`); reset only by a new request/new thread. |
| `revision_count` | `int`; `0` | Number of human-requested revision cycles in this request. | `receive_request` (initialize `0`); `prepare_revision` (increment, bounded by `MAX_HUMAN_REVISIONS`); reset only by a new request/new thread. |
| `messages` | `list[BaseMessage]`; `[]` (append reducer) | Existing scaffold chat history preserved for conversational entry/exit and explanation. Not authoritative for plans, validation or approval. | `receive_request` (human message), `finalize_recommendation` (assistant summary); optional chat adapter. |

### C.4 State invariants

- `approval_status` may move to `approved`, `rejected` or
  `changes_requested` **only** through the explicit resume path in
  `human_approval` and a successful `record_approval` transaction. No LLM,
  routing function, API default or timer may set it.
- A plan object in state always contains its exact `plan_id`, `version_no` and
  `status`. Approval feedback entries must match those IDs and version numbers.
- If `errors` contains any blocking error, `human_approval` must not submit the
  package; routing goes to finalisation/safe stop.
- `warnings` are append-only for the lifetime of a request and must be included
  in the review package and final response.
- Source snapshots (`customer_orders`, `inventory_data`, `bom_data`,
  `machine_capacity`) are replaced only by `load_manufacturing_data`; planning
  nodes read them without mutating them.
- The agent never writes `released` plan status, `released_at` or
  `released_by_approver_id`. `final_response.release_status` is always
  `"not_released_by_agent"`.
- A new planning request uses a new `request_id` and a new `thread_id`.
  Pending or decided state from another request is never reused as approval for
  a new request.
- `retry_count` and `revision_count` are bounded; exceeding either budget leads
  to a safe stop, not an unbounded loop.

### C.5 Checkpointing and identity

The graph should be compiled with a checkpointer and invoked with a stable
`config = {"configurable": {"thread_id": thread_id}}`. The checkpoint is what
allows an approval pause to survive a request/response cycle and resume at the
same node. The existing scaffold's `MemorySaver` is useful for tests only
because it is in memory; a durable checkpointer/store (for example backed by
SQLite or PostgreSQL) is required before real use. No durable store is
implemented or configured in the repository today.

---

## D. LangGraph Diagram

### D.1 Main workflow diagram

This flowchart shows the proposed SMB-19 graph. It includes all 16 requested
stages. Diamonds are conditional routing points; `N12` is an explicit
interrupt/resume checkpoint, not an automatic LLM decision.

```mermaid
flowchart TD
    classDef checkpoint fill:#fff3cd,stroke:#b7791f,stroke-width:3px,color:#5c3d00
    classDef human fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    classDef stop fill:#fde2e2,stroke:#b42318,color:#7a1a12
    classDef note fill:#f5f5f5,stroke:#9e9e9e,color:#424242,stroke-dasharray: 4 3

    S(["1. START"])
    N02["2. Receive user request<br/>receive_request"]
    N03["3. Load relevant manufacturing data<br/>load_manufacturing_data"]
    N04["4. Validate input and data<br/>validate_input_data"]
    N04A["Request correction<br/>request_correction"]
    N04B["Report data issue<br/>report_data_issue"]
    N05["5. Analyze orders and inventory<br/>analyze_orders_inventory"]
    N06["6. Check BOM and raw material availability<br/>check_bom_materials"]
    N06A["Flag material shortage<br/>request planner intervention"]
    N07["7. Check machine capacity<br/>check_machine_capacity"]
    N07A["Flag capacity conflict<br/>request planner intervention"]
    N08["8. Generate production plan<br/>generate_production_plan"]
    N09["9. Generate dispatch plan<br/>generate_dispatch_plan"]
    N10["10. Validate proposed plans<br/>validate_plans"]
    D11{"11. Conditional routing<br/>based on validation"}
    N11R["Revise affected plan<br/>increment retry_count"]
    D11R{"Which repairable<br/>error domain?"}
    N11F["Flag plan blocker<br/>safe stop"]
    N12[["12. Human approval checkpoint<br/>submit_for_approval() then interrupt()<br/>on resume: record_approval()<br/>pause via checkpointer"]]
    HR["Authorised human reviewer<br/>approval UI / API"]
    WAIT["No resume or timeout:<br/>remain pending at checkpoint;<br/>never treated as approval"]
    D13{"13. Approval / rejection /<br/>revision routing"}
    N13G["Prepare revision<br/>new plan version<br/>increment revision_count"]
    N13L["Flag revision limit<br/>no release"]
    N13X["Safe stop: invalid or incomplete<br/>approval response; no release"]
    N14["14. Finalize recommendation<br/>finalize_recommendation"]
    N15["15. Save audit information<br/>save_audit"]
    E(["16. END"])

    S --> N02
    N02 --> N03
    N03 --> N04
    N04 -->|"valid request and data"| N05
    N04 -->|"invalid request"| N04A
    N04 -->|"missing or inconsistent data"| N04B
    N04A --> N14
    N04B --> N14

    N05 --> N06
    N06 -->|"materials covered"| N07
    N06 -->|"shortage"| N06A
    N06A --> N14

    N07 -->|"capacity feasible"| N08
    N07 -->|"conflict"| N07A
    N07A --> N14

    N08 --> N09
    N09 --> N10
    N10 --> D11

    D11 -->|"pass; warnings allowed if disclosed"| N12
    D11 -->|"repairable error and retry budget remains"| N11R
    D11 -->|"data integrity failure"| N04B
    D11 -->|"unresolved or retry budget exhausted"| N11F
    N11R --> D11R
    D11R -->|"production or capacity issue"| N08
    D11R -->|"dispatch-only issue"| N09
    N11F --> N14

    N12 -.->|"review package"| HR
    HR -.->|"Command(resume=explicit decision payload)"| N12
    N12 -.->|"no resume received"| WAIT
    N12 -.->|"submission error"| N11F
    N12 --> D13

    D13 -->|"all submitted versions approved"| N14
    D13 -->|"rejected"| N14
    D13 -->|"changes_requested and revision budget remains"| N13G
    D13 -->|"changes_requested and revision budget exhausted"| N13L
    D13 -->|"invalid, incomplete or missing identity"| N13X
    N13G -->|"new version; re-run affected checks"| N05
    N13L --> N14
    N13X --> N14

    N14 --> N15
    N15 --> E

    class N12 checkpoint
    class HR human
    class WAIT note
    class N04A,N04B,N06A,N07A,N11F,N13L,N13X stop
```

**Reading the approval checkpoint**

- `N12` first calls `submit_for_approval` for the exact draft plan versions.
  Only if submission succeeds does it call `interrupt(review_package)`.
- The graph then pauses via the checkpointer. `WAIT` is an annotation, not a
  transition to approval: without `Command(resume=...)`, nothing advances and
  nothing is released.
- A valid explicit decision payload resumes `N12`, which calls
  `record_approval` and updates `approval_status`/`approval_feedback`; routing
  then enters `D13`.
- `approved` means *approved for a separate human-triggered release step*. It
  never sets release metadata. `rejected` and `changes_requested` cannot reach
  release. `changes_requested` creates a new plan version and re-runs planning
  checks before a fresh approval.

### D.2 Stage-to-node mapping

| # | Requested stage | Graph node(s) / routing | Main responsibility and proposed tools |
|---:|---|---|---|
| 1 | START | `START` | Entry point; no state mutation. |
| 2 | Receive user request | `receive_request` | Generate `request_id`, normalise request, extract and validate basic planning date/scope, initialise state (`approval_status="not_requested"`, counters at `0`). Optional LLM assistance for parsing only. |
| 3 | Load relevant manufacturing data | `load_manufacturing_data` | Call the five read-only data tools for the planning date/scope and store immutable snapshots. Bounded retry on transient read errors (proposed). |
| 4 | Validate input and data | `validate_input_data` → `request_correction` or `report_data_issue` | Validate request schema, planning date, order/line references, stock arithmetic, BOM and capacity completeness. Invalid requests and missing/inconsistent data exit safely through finalisation and audit. |
| 5 | Analyze orders and inventory | `analyze_orders_inventory` | Compare active order lines with FG stock/active allocations and hold/quarantine status; compute FG coverage and uncovered production quantity in `order_analysis`. |
| 6 | Check BOM and raw material availability | `check_bom_materials` → `flag_material_shortage` | Call `calculate_material_requirements` and `check_material_availability`; populate `material_requirements`; any shortage flags planner intervention and blocks submission. |
| 7 | Check machine capacity | `check_machine_capacity` → `flag_capacity_conflict` | Check routing demand against active machines and available shift minutes; exclude retired/maintenance/unavailable resources; flag unresolved conflicts. |
| 8 | Generate production plan | `generate_production_plan` | Call `create_production_plan` for a new draft version with operation-level jobs, machine/shift timing, routing precedence, material checks and constraint notes. |
| 9 | Generate dispatch plan | `generate_dispatch_plan` | Call `create_dispatch_plan` for a new draft version with FG/production/mixed sources, linked final operations, `ready_at` and notes. |
| 10 | Validate proposed plans | `validate_plans` | Call `validate_production_plan` and `validate_dispatch_plan`; aggregate into `validation_results`; keep warnings visible. |
| 11 | Conditional routing based on validation | `D11` (route function) → `revise_plan`/`D11R`, `report_data_issue`, `flag_plan_blocker`, or `human_approval` | Deterministic routing: pass to approval; repairable error with budget remaining to the relevant planning stage; data integrity failure to data issue; unresolved/exhausted to safe stop. Routing functions do not modify state; `revise_plan` increments `retry_count`. |
| 12 | Human approval checkpoint | `human_approval` (`N12`) | Call `submit_for_approval`, build review package, call `interrupt()`, wait for `Command(resume=...)`; on resume validate and call `record_approval`. `approval_status` is `pending` while paused. |
| 13 | Approval / rejection / revision routing | `D13` (route function) → `finalize_recommendation`, `prepare_revision`, `flag_revision_limit`, or `safe_stop_invalid_approval` | Explicit approved → finalise for separate release; rejected → finalise with no release; changes_requested with budget → `prepare_revision` (new version, re-enter planning); exhausted or invalid → safe stop. |
| 14 | Finalize recommendation | `finalize_recommendation` | Build `final_response` from plan references, validation results, warnings/errors and approval feedback. Always reports `release_status="not_released_by_agent"` and the next human action. |
| 15 | Save audit information | `save_audit` | Call `save_agent_action_log` with request/thread IDs, actors, plan refs/versions, validation summary, approval metadata and outcome; append returned IDs to `audit_event_ids`. |
| 16 | END | `END` | Terminal state; no further tool calls. |

### D.3 Why this is an interrupt/resume checkpoint

The human approval stage is deliberately drawn with an external reviewer and a
dashed `interrupt`/`resume` exchange. In LangGraph terms, the node calls
`interrupt(review_package)`, which saves a checkpoint and returns control to the
caller. There is no automatic edge from that pause to `approved`. Only an
explicit, validated `Command(resume=payload)` continues execution, and
`record_approval` must validate the payload against the exact submitted plan
versions before any decision row is written. The existing generic scaffold's
manual `approved` flag and `/approve` endpoint are not equivalent to this
design.

---

## E. Tools Design

### E.1 Existing tools in the repository

Both tools below are **template demo tools**, not SMB-19 domain tools:

| Existing tool | Status | What it actually does | Approval behavior in scaffold |
|---|---|---|---|
| `lookup_record` | Existing scaffold only | Searches `data/sample.json` for names/cities and returns at most five JSON records. It does not read the 20-table SMB-19 dataset. | Safe/read-only; no approval required. |
| `send_message` | Existing scaffold only | Returns a `"(demo) message to ..."` string. It does not send a real message. | Listed in `NEEDS_APPROVAL`; template graph waits for the manual `approved` flag. It is not part of the SMB-19 release workflow. |

**No SMB-19 domain tool listed below exists in the codebase today.** Every
tool in Section E.2 is **proposed**. In particular, there is no release tool:
release is intentionally outside the agent.

### E.2 Proposed SMB-19 domain tools

All tools return structured, typed results with explicit warnings/errors and
must be safe to retry. Unless stated otherwise they are read-only and have no
side effects. "Side effects" below describes the only permitted writes.

#### E.2.1 Data access tools

| Tool (primary caller) | Purpose | Inputs → outputs | Validation responsibility / side effects |
|---|---|---|---|
| `get_customer_orders` (`load_manufacturing_data`) | Read order headers and lines relevant to the planning date/scope. | `planning_date`, optional `order_ids` → `orders`, `order_lines`, source snapshot timestamp. | Read-only. Validate date format, known order/line references, positive integer quantities, valid statuses, due date on/after order date, no duplicate IDs. Exclude `draft`, `cancelled`, `fulfilled` and `on_hold` orders plus `cancelled`/`dispatched` lines from active demand; report excluded scope where relevant. |
| `get_finished_goods_inventory` (`load_manufacturing_data`) | Read FG stock and active allocations, excluding hold/quarantine stock from usable cover. | `product_ids`, optional `as_of` → FG inventory rows, active allocations, computed net `available_qty = on_hand_qty - reserved_qty` for `stock_status="available"`. | Read-only. Validate `reserved_qty <= on_hand_qty`, valid `stock_status`, allocation-product match, and active allocation total reconciliation. Flag inconsistencies as blocking/warning rather than silently correcting. |
| `get_raw_material_inventory` (`load_manufacturing_data`) | Read RM stock by material/location and compute net uncommitted availability. | optional `material_ids` → RM stock rows and per-material snapshot `sum(on_hand_qty - reserved_qty)`, reorder levels, active/inactive status. | Read-only. Validate non-negative quantities, `reserved_qty <= on_hand_qty`, active material status, uniqueness per material/location, and snapshot timestamp. |
| `get_product_bom` (`load_manufacturing_data`) | Read single-level BOM lines for ordered products. | `product_ids` → per-product BOM lines with material, `quantity_per_unit`, `scrap_percent`, material unit. | Read-only. Validate active product, BOM completeness for every product to be produced, positive `quantity_per_unit`, `0 <= scrap_percent <= 100`, unique product/material, and referenced active materials. Missing BOM is blocking. |
| `get_machine_capacity` (`load_manufacturing_data`) | Read work centres, machines, routing operations and shift capacity for the planning day. | `planning_date`, optional `work_centre_ids` → work centres, machines, routing operations (`setup_minutes`, `run_time_minutes_per_unit`), capacity rows by machine/date/shift. | Read-only. Validate machine type matches work centre, active/retired/maintenance status, capacity rows unique per machine/date/shift, `available_minutes = 0` when maintenance/unavailable, and shift windows. Retired/maintenance resources must be excluded from scheduling. |

#### E.2.2 Calculation and feasibility tools

| Tool (primary caller) | Purpose | Inputs → outputs | Validation responsibility / side effects |
|---|---|---|---|
| `calculate_material_requirements` (`check_bom_materials`) | Explode the BOM for each proposed production lot. | `planning_lots` (`order_line_id`, `product_id`, `quantity_planned`) + `bom_data` → BOM requirement lines per lot/material with `required_qty`, formula inputs and totals by material. | Pure computation; no writes. Validate positive integer quantities and complete BOM. Apply `required_qty = round2(quantity_planned × quantity_per_unit × (1 + scrap_percent / 100))`. Do not double-count later routing operations: material demand belongs to the first operation/lot only. |
| `check_material_availability` (`check_bom_materials`) | Compare BOM requirements with the RM snapshot and flag shortages. | `material_requirements` + `raw_material_inventory` snapshot → enriched rows with `available_qty_at_plan`, `shortage_qty`, `allocation_status` (`allocated`/`shortage`/`pending`), explanations and material-level totals. | Read-only analysis; no reservations or source writes. Validate snapshot semantics (net uncommitted stock across locations), `shortage_qty = round2(max(0, required_qty - available_qty_at_plan))`, shortage/status agreement, and per-plan allocated totals not exceeding net availability. Any shortage is blocking for submission. |
| `check_machine_capacity` (`check_machine_capacity`) | Check whether candidate routing demand can fit active machines and shift capacity. | candidate lots/operations + `machine_capacity` snapshot + `planning_date` → demand vs net available minutes by machine/work centre/shift, conflicts and bottleneck notes. | Read-only feasibility check. Validate that candidates use active machines whose work centre matches the operation, exclude retired/maintenance/unavailable resources, respect shift windows and partial shifts, and calculate setup + run time per quantity. It does not create schedule records; concrete timing/overlap rules are checked again by `validate_production_plan`. |

#### E.2.3 Plan creation and validation tools

| Tool (primary caller) | Purpose | Inputs → outputs | Validation responsibility / side effects |
|---|---|---|---|
| `create_production_plan` (`generate_production_plan`) | Build a new draft versioned production plan with operation-level jobs. | `planning_date`, `order_analysis`, `material_requirements`, `machine_capacity`, optional revision context/supersession reference → draft production plan header and items with sequence, machine, start/end, `planned_minutes`, constraint notes and material-check rows. | **Side effect:** creates only a new `draft` plan version in the proposed planning store; never updates source snapshots, released/superseded plans or release metadata. Validate active/eligible machines, operation/product/work-centre match, routing precedence, no overlap, capacity limits, quantity cover not exceeding ordered quantity, durations, material rows only on first operation, and shortage blockers flagged. Scheduling policies (priority/due-date tie-breaks) are still to be confirmed; maths belongs here, not in the LLM. |
| `create_dispatch_plan` (`generate_dispatch_plan`) | Build a matching draft versioned dispatch plan from FG stock and final production operations. | `planning_date`, `production_plan`, `order_analysis`, `inventory_data`, optional revision context → draft dispatch plan header/items with `source` (`finished_goods`, `production`, `mixed`), linked final `production_plan_item_id` when required, `ready_at`, `status="planned"` and notes. | **Side effect:** creates only a new `draft` dispatch plan version; no source writes or release metadata. Validate product/order-line match, quantity not exceeding active FG allocation plus linked production quantity, source/link rules (`finished_goods` has no production link; `production`/`mixed` links the final routing operation), `ready_at >= planned_end`, documented mixed split summing to planned quantity, usable stock status and route consistency. |
| `validate_production_plan` (`validate_plans`) | Check a production draft against the schema's production-planning and safety rules. | production plan + orders + BOM + inventory + capacity snapshots → validation report (`valid`, `blocking_errors`, `warnings`, individual check results). | Read-only. Check version chain, status rules, item order/product/operation/machine/work-centre consistency, routing precedence, complete routing per lot, quantities, `planned_minutes` formula, shift fit, no overlap, capacity usage, material rows on first operation only, BOM formula, shortage/allocation agreement, plan allocation totals, blocking shortages, permitted plan status, and absence of release metadata on drafts. |
| `validate_dispatch_plan` (`validate_plans`) | Check a dispatch draft against the schema's dispatch rules and consistency with production. | dispatch plan + production plan + orders + inventory snapshot → validation report with blocking errors and warnings. | Read-only. Check product/order-line match, positive quantities, FG-source allocation cover, production/mixed final-operation linkage, `ready_at >= planned_end`, mixed split, dispatch-item uniqueness per plan/order line, route/plan consistency, same order/quantities as intended production cover, and absence of release metadata on drafts. |

#### E.2.4 Approval and audit tools

| Tool (primary caller) | Purpose | Inputs → outputs | Validation responsibility / side effects |
|---|---|---|---|
| `submit_for_approval` (`human_approval`, before `interrupt()`) | Transition valid draft versions to `pending_approval` and produce the review package. | exact plan refs (`plan_type`, `plan_id`, `version_no`), summary, assumptions, warnings and validation summary → pending refs, `submitted_at`, structured `review_package`. | **Side effect:** only `draft` versions may move to `pending_approval` with `submitted_at` set; creates no approval row and no release metadata. Validate plans exist, exact version match, status is `draft`, no blocking errors, no existing approval row, and required warnings/disclosures are included. Idempotent duplicate submission is rejected or returns the existing pending package without creating duplicate state. |
| `record_approval` (`human_approval`, after explicit resume) | Record an explicit human decision for each exact submitted plan version. | resumed payload with exact plan refs, `approver_id`, `decision` (`approved`/`rejected`/`changes_requested`), `comments`, server timestamp → append-only approval records (`approval_id`, `plan_type`, plan ID, `plan_version`, `approver_id`, `decision`, `decision_at`, `comments`) plus updated plan statuses. | **Side effect:** appends at most one `approvals` row per plan version and updates that plan's status (`approved`/`rejected`/`changes_requested`) in one transaction. Validate active approver, authorised role (matrix configurable), plan exists and is `pending_approval`, version matches, valid decision, no prior decision row, comments present for rejection/change requests (stricter proposed policy), and `decision_at >= submitted_at`. Never sets `released_at`/`released_by_approver_id`, never mutates released/superseded history, and rejects missing/invalid payloads without writing approval. Must only be called from explicit human resume, never exposed to LLM autonomous tool selection. |
| `save_agent_action_log` (`save_audit`, optionally at milestones) | Append an audit event describing what the agent/system did and what the human decided. | `request_id`, `thread_id`, event type, timestamp, actor (agent/human/system), `actor_id` for humans, exact plan refs/versions, validation/approval summary, outcome, disclosed warnings/errors → `audit_id`. | **Side effect:** appends to the proposed append-only audit store; no update/delete. Validate required references, exact plan versions, ISO 8601 timestamp and actor identity; redact secrets; do not store credentials or hidden reasoning. The audit store is not part of the 20-table Day 3 schema and must be added in a future schema extension. |

### E.3 Tool execution and side-effect rules

- **Tool selection is orchestrated by graph nodes, not free-form LLM
  tool-calling.** This keeps the sequence deterministic and prevents the model
  from skipping validation or calling approval tools.
- **All numeric rules are enforced in tools/services.** Formula checks follow
  `DATA_SCHEMA.md` Sections 5 and 9 and can reuse logic from
  `scripts/validate_data.py`.
- **Read-only tools never mutate source data.** Stock snapshots are planning
  views; the agent does not reserve real stock, update orders or write to an
  ERP.
- **Draft/submit/approval writes are narrow and transactional.** They may write
  only new draft plan versions, `pending_approval` transition metadata and
  append-only approval rows in the proposed planning store. A failed
  transaction rolls back completely.
- **No release tool exists.** `record_approval` sets `approved`, not
  `released`. Release metadata is set only by a separate human-triggered action
  outside the graph.
- **External communication is forbidden in the agent graph.** Demo
  `send_message` is not used for SMB-19 dispatch commitments or customer
  messages.
- **Idempotency and errors.** Tools accept exact identifiers, detect duplicate
  submissions/decisions through schema uniqueness rules, and return typed
  errors that the graph turns into warnings, errors or safe stops.

---

## F. Routing Logic

### F.1 Routing principles

Conditional edges are deterministic functions of `PlanningState`. They must not
call an LLM, hide a conflict, mutate source data or treat missing approval as
consent. Side effects such as incrementing counters belong to explicit nodes
(`revise_plan`, `prepare_revision`), not to routing functions. All terminal
routes pass through `finalize_recommendation` and `save_audit`.

### F.2 Conditional routes

| Routing point | Condition | Next node | What is recorded / why |
|---|---|---|---|
| After `validate_input_data` | Request and loaded data are valid (warnings allowed if disclosed). | `analyze_orders_inventory` | Continue normal planning. |
| After `validate_input_data` | Invalid or ambiguous request (for example missing/invalid planning date, unparseable scope, unknown requested order). | `request_correction` → `finalize_recommendation` → `save_audit` → `END` | Append blocking error; final response asks for correction; no plan created. |
| After `validate_input_data` | Missing, corrupt or inconsistent required data (for example no BOM for a product, product/stock mismatch, invalid capacity snapshot). | `report_data_issue` → `finalize_recommendation` → `save_audit` → `END` | Append blocking error and data issue; do not guess or invent records. Transient load failures may be retried within `MAX_DATA_READ_RETRIES` before reaching this route. |
| After `check_bom_materials` | No shortages; all required materials covered by net snapshot availability. | `check_machine_capacity` | Continue to capacity feasibility. |
| After `check_bom_materials` | Any raw-material shortage. | `flag_material_shortage` → `finalize_recommendation` → `save_audit` → `END` | Flag material/lot/shortage quantity and request planner intervention. No purchase order, substitution or silent override is created. An explicit future override would require its own human-reviewed path; the agent cannot self-approve. |
| After `check_machine_capacity` | Demand fits eligible active machines and available shift minutes. | `generate_production_plan` | Continue to draft creation. |
| After `check_machine_capacity` | Unresolved capacity conflict (insufficient capacity, only unavailable/retired machines, shift conflict). | `flag_capacity_conflict` → `finalize_recommendation` → `save_audit` → `END` | Flag conflict and request planner intervention. Repairable schedule conflicts found during validation can be revised through the bounded validation loop below. |
| After `validate_plans` / stage 11 | Overall plan validation passes (no blocking errors; warnings are disclosed). | `human_approval` | Drafts are eligible for submission; warnings remain visible. |
| After `validate_plans` / stage 11 | Repairable production/schedule/capacity or dispatch-only validation error and `retry_count < MAX_PLANNING_RETRIES`. | `revise_plan` → `D11R` → `generate_production_plan` (production/capacity) or `generate_dispatch_plan` (dispatch-only) | Increment `retry_count`, record the validation failure, regenerate the affected plan, and re-run validation. Revisions are new plan versions, not edits to history. |
| After `validate_plans` / stage 11 | Data integrity failure discovered during plan validation. | `report_data_issue` → `finalize_recommendation` → `save_audit` → `END` | Safe stop; do not fabricate missing data or continue to approval. |
| After `validate_plans` / stage 11 | Unresolved error, unsafe state, or retry budget exhausted. | `flag_plan_blocker` → `finalize_recommendation` → `save_audit` → `END` | Safe stop with blocking error; no submission, no release. |
| At `human_approval` before interrupt | `submit_for_approval` fails (for example wrong status/version, existing approval row, blocking error). | `flag_plan_blocker` (via post-node route) → `finalize_recommendation` → `save_audit` → `END` | Do not call `interrupt()` for an invalid package; record error and stop safely. |
| At `human_approval` after resume / stage 13 | Every submitted plan version has an explicit `approved` decision from an active authorised human. | `finalize_recommendation` | `approval_status="approved"`; final response says approved for separate human-triggered release; agent does not release. |
| At `human_approval` after resume / stage 13 | Explicit `rejected` decision (package outcome cannot be approved). | `finalize_recommendation` | `approval_status="rejected"`; rejection is recorded in `approvals`; final response records rejection, requests a new/revised plan, and confirms no release. |
| At `human_approval` after resume / stage 13 | Explicit `changes_requested` decision and `revision_count < MAX_HUMAN_REVISIONS`. | `prepare_revision` → `analyze_orders_inventory` (or earliest affected planning stage) | Increment `revision_count`, preserve feedback and prior version history; prepare a new plan version (`version_no + 1`, supersedes previous) and re-run checks plus fresh approval. |
| At `human_approval` after resume / stage 13 | `changes_requested` and revision budget exhausted. | `flag_revision_limit` → `finalize_recommendation` → `save_audit` → `END` | Safe stop; no release. A new request/version can be started explicitly later. |
| At `human_approval` after resume / stage 13 | Invalid, malformed, incomplete or ambiguous payload, missing approver identity or invalid decision; or missing resume. | Invalid payload → `safe_stop_invalid_approval` → `finalize_recommendation` → `save_audit` → `END`. Missing resume/timeout → remain paused at `human_approval` (no transition). | No approval row written for invalid payload; `approval_status="invalid"` for invalid payload, or remains `"pending"` while paused. Silence/timeout never resumes or approves. |
| After `finalize_recommendation` | Always. | `save_audit` → `END` | Append audit information for every terminal outcome, including blocked and rejected paths. |

### F.3 Loop limits and safe stopping

The following limits are **proposed configurable defaults**, not existing
values. They should be confirmed with the mentor/client before
implementation. The important property is that every loop is bounded and ends
without release on exhaustion.

| Limit | Proposed default | Applies to | Behaviour at limit |
|---|---:|---|---|
| `MAX_DATA_READ_RETRIES` | `2` | Transient read-only data-load failures (`load_manufacturing_data`) | Stop retrying and route to `report_data_issue`; never substitute stale or invented data. |
| `MAX_PLANNING_RETRIES` | `2` | Automatic validation/replan loop (`retry_count`) | `flag_plan_blocker`; final response lists unresolved errors; no submission or release. |
| `MAX_HUMAN_REVISIONS` | `2` | Human `changes_requested` cycles (`revision_count`) | `flag_revision_limit`; no release; reviewer can start a fresh request/new version explicitly. |
| Approval wait | No auto-approval timeout | `human_approval` interrupt | State remains `pending`. A UI may show an "awaiting reviewer" age or allow explicit cancellation, but a timer must never create approval or release. |

---

## G. Human-in-the-Loop Approval

### G.1 Why the agent cannot independently release plans

Planning involves judgement about customer commitments, scarce material,
machine trade-offs and operational risk that cannot be delegated to an LLM
without accountability. `PROBLEM.md` requires a named, authorised human to
approve before release, and `DATA_SCHEMA.md` defines mandatory approval
invariants: one decision row per exact plan version, active approver, version
match, no release without approved decision, and immutable released history.

Accordingly:

- The agent may prepare drafts, calculate and validate them, submit them for
  review and explain them.
- The agent may **not** create an `approvals` row, set plan status to
  `approved`, set release metadata, send external commitments, or override a
  flagged shortage/capacity conflict on its own.
- Even an approved plan remains unreleased until a separate human-triggered
  release action. This separates "I approve this exact draft" from "release
  it now".

### G.2 What the human reviewer sees

The review package returned by `interrupt()` and displayed by the approval
UI/API should contain:

1. **Request and provenance:** `request_id`, `thread_id`, planning date,
   requested scope/order lines, data snapshot identifiers/timestamps, and the
   data source note (synthetic dataset in development).
2. **Exact plan references:** plan type, `plan_id`, `version_no`, `status`,
   `generated_by`, creation/submission timestamps and any superseded version.
3. **Production plan details:** operation-level jobs with order line, customer
   reference, product, quantity, operation, machine, sequence, start/end time,
   planned minutes, quantity planned from stock vs production, constraint note
   and reason for the schedule.
4. **Material check details:** per-lot/material required quantity with BOM
   formula inputs, net snapshot availability, shortage quantity (if any),
   `allocation_status` and explanation.
5. **Dispatch plan details:** order line, product, quantity, source
   (`finished_goods`/`production`/`mixed`), linked final production operation
   (if any), `ready_at`, status and stock/readiness notes; route if present.
6. **Validation evidence:** blocking errors (none should exist for a submitted
   package), warnings/assumptions, capacity usage by machine/shift and
   checks performed.
7. **Approval history:** previous decisions, comments and supersession context
   if this is a revised version.
8. **Explicit decision controls per plan version:** approve, reject, or request
   changes, with a comment field (required for reject/changes-requested under
   the proposed policy) and a durable notice that approval is not release.

The reviewer must be able to see unresolved conflicts rather than a plan that
hides them. The UI must show the exact version being decided; a decision on
version 1 cannot approve version 2.

### G.3 Outcomes and schema mapping

| Human outcome | `approvals.decision` / row | Resulting plan `status` | Release allowed? | Routing after resume |
|---|---|---|---|---|
| **Approved** | One row per exact plan version with `decision="approved"`, `approver_id`, `decision_at`, optional comments; `plan_version` must equal the plan's `version_no`. | `approved` | Yes, only after a separate explicit human-triggered release action; until then not released. | `finalize_recommendation` → `save_audit` → `END`. |
| **Rejected** | Row with `decision="rejected"`, active approver, timestamp, comments. | `rejected` | No. `released_at` and `released_by_approver_id` stay null. | `finalize_recommendation` records rejection and requests a new/revised plan; no auto revision; audit. |
| **Revision requested** | Row with `decision="changes_requested"`, active approver, timestamp, comments. | `changes_requested` | No. | `prepare_revision` → new version (`version_no + 1`, `supersedes_*_id` set) → planning/validation → fresh approval; bounded by `MAX_HUMAN_REVISIONS`. |
| **Silence / timeout / no resume** | **No row.** Plan stays `pending_approval` with `submitted_at` set. | Remains `pending_approval` | No. | No transition; graph stays paused at checkpoint. |
| **Invalid / incomplete / unauthorised resume** | **No approval row written.** Invalid payloads are rejected; no partial decision transaction. | Plan remains `pending_approval` until explicitly corrected, or is safely cancelled per policy. | No. | `safe_stop_invalid_approval` → `finalize_recommendation` → audit for invalid payload; no release. |

**Package-level outcome rule (proposed):** the review payload must carry an
explicit decision for every submitted plan version. Overall
`approval_status` is:

- `"approved"` only when every submitted version has an explicit approved row;
- `"rejected"` if any submitted version is explicitly rejected (per-plan
  decisions are still stored separately in `approval_feedback`);
- `"changes_requested"` if none is rejected and at least one requests changes;
- `"invalid"` if any required decision/identity/version is missing or invalid.

### G.4 Storing approval feedback and audit identity

Approval feedback is stored twice for different purposes:

1. **Authoritative planning-store records:** append-only rows in the existing
   designed `approvals` table with `approval_id`, `plan_type`,
   `production_plan_id` or `dispatch_plan_id` (exactly one), `plan_version`,
   `approver_id`, `decision`, `decision_at` and `comments`. Exactly one row is
   allowed per plan version. The referenced approver must be active
   (`approvers.is_active = 1`) and hold a role authorised by the future client
   role matrix (roles in the synthetic schema: `production_planner`,
   `operations_manager`, `business_owner`).
2. **Graph/review state:** `approval_feedback` mirrors the recorded decision(s)
   for routing, final response and audit correlation. It is not a substitute
   for the `approvals` row.

Timestamps are recorded by the server, not supplied by an LLM, in ISO 8601
plant local time (`YYYY-MM-DDTHH:MM:SS`, `Asia/Kolkata` convention from
`DATA_SCHEMA.md`). Required audit fields for each decision include:

- `request_id`, `thread_id`, `approval_id`;
- exact `plan_type`, `plan_id`, `plan_version`;
- `approver_id`, approver name/role snapshot and active status at decision time;
- `decision`, `decision_at`, `comments`;
- `submitted_at` of the reviewed version and validation summary;
- the hash/snapshot or source reference used for review, if implemented later;
- subsequent human release metadata (`released_at`,
  `released_by_approver_id`) when the separate release action occurs.

Proposed `save_agent_action_log` events complement (not replace) the `approvals`
table: one audit trail records agent/system events (request received, data
loaded, validation outcome, plan submitted, safe stop, final response) and
human events (decision, release), while `approvals` remains the authoritative
decision row per plan version. The audit-log store is a future schema
extension beyond the Day 3 20-table model.

### G.5 How LangGraph interrupt/resume works conceptually

The design uses LangGraph's `interrupt()` and `Command(resume=...)` primitives,
which are available in the installed LangGraph version and are now used by the
Day 9-11 workflow in `app/graph.py` for approval checkpoints. The snippet below
remains the conceptual model for the future domain-planning package and
`record_approval`; the plan-version planning store it references does not exist
yet. The concept is:

```python
# Conceptual design only — this is not current application code.
from langgraph.types import Command, interrupt

def human_approval(state: PlanningState) -> dict:
    package = submit_for_approval(...)          # exact draft versions -> pending
    resumed_payload = interrupt(package)        # checkpoint and pause here
    result = record_approval(resumed_payload)   # validate explicit human decision
    return {
        "approval_status": result.status,
        "approval_feedback": result.decisions,
        # ...other updated PlanningState fields...
    }

# Initial run: executes until human_approval and pauses with __interrupt__.
first = graph.invoke(initial_state, config)

# Later, after authenticated human action and payload validation:
second = graph.invoke(Command(resume=validated_payload), config)
```

Operationally:

1. The graph must be compiled with a checkpointer and invoked with a
   `thread_id`; without a checkpointer there is no resumable pause.
2. `submit_for_approval` moves the exact draft versions to `pending_approval`
   and sets `submitted_at`. It writes no approval row.
3. `interrupt(package)` persists the checkpoint and returns the review package
   to the API/UI. The graph is suspended; no later node runs.
4. The approval API/UI authenticates the reviewer, validates the payload
   shape/identity/version references against the pending package, and only
   then resumes with `Command(resume=payload)`.
5. The resumed `human_approval` node receives the payload from `interrupt()`
   and calls `record_approval`. If validation fails, no approval row is written
   and routing takes the invalid/safe-stop path.
6. While no valid resume arrives, the plan stays `pending_approval` and
   `approval_status` stays `"pending"`. Silence/timeout is never an approval.

Because the current scaffold uses in-memory `MemorySaver`, a process restart
would lose pending approvals. A durable checkpointer and durable planning store
are required before any real approval use.

**Implemented approval checkpoints (Days 9-11).** The seven-node graph uses
`interrupt()` at `human_approval` for release requests and for sensitive
simulated messaging/payment operations. `resume_approval(graph, thread_id,
payload)` and `POST /approve` resume via `Command(resume=payload)`. Release
requests record a plant-manager decision without executing anything (there is
no release tool). Message/payment operations are deferred into a canonical
`pending_operation`, remain unexecuted until a valid operation-bound decision
arrives, and are then executed at most once; invalid, rejected, mismatched or
duplicate resumes never execute. The default checkpointer remains in-process
`MemorySaver`, and there is no durable approval row or audit log yet.

### G.6 Release boundary

The human approval gate must occur **before any production or dispatch release
action**. The graph stops at `finalize_recommendation` with the plan status
`approved` (not `released`). Actual release is a separate human-triggered
action outside the agent graph (proposed endpoint/UI action) that must:

- require explicit authorised human action, not an agent or LLM call;
- verify a matching `approvals` row for the exact plan ID and version with
  `decision="approved"` and an active approver;
- verify the plan is `approved`, not `pending_approval`, `rejected`,
  `changes_requested`, `superseded` or `cancelled`;
- set `released_at` and `released_by_approver_id` only when the human release
  action succeeds, with `released_at >= decision_at`;
- set item states consistently with schema rules and preserve immutability;
- create a new version with fresh approval if a material change is later
  required, superseding the previous released version without altering it.

No agent node or tool has permission to perform this release step.

### G.7 Implemented Day 11 approval and guardrail controls

The Day 11 controls live mainly in `app/graph.py`, with a per-invocation policy
hook in `app/prompts/agent.py`, state fields in `app/state.py` and API
validation in `app/api.py`. They preserve the seven node names,
`WORKFLOW_NAME = "smb19_day9_agent_graph"`, the eight `AgentResponse` fields
and Day 1-10 functionality.

**Sensitive messaging/payment approval.** The policy classifies only
`send_mock_message`, `create_simulated_payment` and
`update_simulated_payment_status` as sensitive. Non-sensitive tools (record
lookups/searches, `prepare_mock_message`, calendar and document metadata) stay
allowed, so planning/drafting proceeds without an approval pause. Before a
sensitive tool can run, the policy validates its arguments and records one
pending operation with a content-derived `operation_id` (`op-` + 16 hex chars),
`kind` (`messaging`/`payment`), `tool_name`, `intent`, exact normalized `args`,
human-readable `summary`, `approval_reason`, `status="pending"`,
`executed=False` and `simulation="local_mock_only"`. It returns a deferral to
the agent loop, which stops without executing the tool; the graph stores the
pending operation and interrupts at `human_approval` with a
`plant_manager_approval` payload that embeds the full operation. While paused,
`tool_calls`/`tool_results` remain empty and the local mock store is unchanged.
A second sensitive call while one is pending is rejected
(`pending_operation_exists`). Under a release-scoped request, sensitive calls
are rejected (`restricted_operation`) and the release checkpoint is preserved.
Malformed argument shapes/extra fields/unknown tools/invalid amounts, failure
modes or payment statuses fail closed with structured failed tool evidence and
never pause or execute.

**Approval validation and execution.** `_normalize_approval_decision(payload,
expected_operation_id=...)` requires an explicit decision
(`approved`/`rejected`/`changes_requested`, with documented aliases) and a
plant-manager role (`plant_manager`/`plantmanager` and normalized variants).
Missing/blank/non-object payloads, unrecognized decisions, missing or
non-plant-manager roles and an `operation_id` that does not exactly match the
pending operation produce `invalid` / `invalid_approval`; the pending operation
is cleared without execution. `rejected` and `changes_requested` record the
decision with `executed=False` and an error outcome (`approval_rejected` /
`changes_requested`). `approved` executes the recorded tool with the recorded
arguments exactly once through the tool map and verifies the returned envelope
and simulated markers; unexpected/malformed outputs, missing tools, simulated
delivery failure, missing IDs, duplicate payment references and invalid
transitions yield honest failure/not-found outcomes with no success claim and
no automatic retry. `operation_execution` records the decision, approver
id/role, `executed`, `ok`, `outcome`, tool evidence and error. Repeating a
resume on a completed thread does not execute or duplicate anything. Direct
`human_approval` with no pending operation returns `no_pending_approval`; a
malformed pending record returns `invalid_pending_operation`.

**Deterministic calculations.** Financial/arithmetic results are computed with
Python `decimal.Decimal`, never by the LLM. Exported helpers
(`validate_decimal_number`, `validate_minor_amount`, `format_decimal`,
`format_minor_amount`, `calculate_line_total`, `calculate_financial_total`,
`evaluate_arithmetic_expression`, `extract_calculation_request`,
`CalculationError`, `CURRENCY_MINOR_UNITS`, `MAX_CALCULATION_ITEMS=50`,
`MAX_EXPRESSION_LENGTH=500`) validate finite numeric inputs (rejecting booleans,
malformed text where numbers are required, NaN/Infinity, out-of-range exponents
and disallowed negative/zero values), enforce minor-unit/currency rules and cap
items/expressions. Expressions are parsed by a small safe evaluator restricted
to numbers, whitespace and `+ - * / ( )` with bounded length/depth and exact
Decimal division-by-zero checks (no `eval`). Strong-cue calculation requests
are answered in `request_processing` and short-circuit the LLM
(`agent_invoked=False`); unsupported/unparseable calculation requests fail
closed with `calculation_unavailable` and a statement that no amount/total or
price was estimated by the model.

**Input and security guardrails.** `input_validation` rejects empty/whitespace,
non-string, over-4000-character and control-character requests, and requests
without alphanumeric content; it resolves a safe session id (session id, then
thread id, then `"default"`) and resets approval/pending/execution/tool/error/
calculation fields each run so forged initial state cannot carry approval.
Thread configuration/resume helpers reject invalid thread ids. Unexpected
workflow exceptions become a safe `workflow_error` without raw exceptions or
paths. Tool-policy exceptions/invalid returns fail closed
(`tool_policy_error`), as do unexpected tool outputs or argument errors.
Prompt-injection requests are flagged (`prompt_injection_suspected`) yet still
pause for approval, and untrusted RAG documents remain reference data that
cannot approve or execute operations; canonical source grounding is preserved.

**Security and integration limits.** Approver role and id are payload-asserted
only: the API `/approve` endpoint supplies
`approver_id="api-plant-manager"` and `approver_role="plant_manager"`, and
there is no real authentication, session identity or server-side role
directory. Approval state is persisted only in the in-process `MemorySaver`
checkpointer (plus local mock SQLite record outcomes) — no durable approval or
audit store exists. All message/payment operations remain local mock
simulations (`simulated: true`; no real channel or payment gateway). For
approval requests on a thread with no pending interrupt, `/approve` returns
`{"reply": "No pending approval exists for this thread. No operation was executed.",
"pending_action": null}` without invoking the graph or writing state.

---

## H. Error Handling and Safety

### H.1 Failure modes and safe responses

| Failure mode | Detection point | Safe response | Must not happen |
|---|---|---|---|
| **Missing or invalid request data** | `receive_request`, `validate_input_data` | `request_correction`; list missing/ambiguous fields; no plan created. | Guessing a planning date, inventing orders or continuing with an unparsed scope. |
| **Missing or inconsistent manufacturing data** | Data tools and `validate_input_data` | `report_data_issue`; list failed references/schema checks; safe stop with audit. | Substituting stock, BOM, capacity or order values; using `data/sample.json` as SMB-19 data. |
| **Insufficient raw materials** | `calculate_material_requirements`, `check_material_availability`; re-checked in validation | `flag_material_shortage`; show material, required, available, shortage and affected lot; request planner intervention; block submission. | Creating purchase orders automatically, silently substituting material or overriding shortage without explicit human process. |
| **Machine downtime or capacity conflict** | `check_machine_capacity`, `create_production_plan`, `validate_production_plan` | Exclude retired/maintenance/unavailable machines; flag unresolved pre-plan conflicts. Repairable schedule conflicts go through bounded `revise_plan`; exhausted/unresolved conflicts safe stop. | Scheduling retired/maintenance machines, overlapping jobs, exceeding shift capacity, or hiding partial-shift reductions. |
| **Duplicate requests / duplicate submissions / duplicate decisions** | `request_id`/idempotency handling; unique keys and one-decision-per-version constraint | Return existing state or reject duplicate with typed error; never create duplicate draft versions or second approval rows. New request gets a new `request_id`/thread. | Treating a repeated message as a new approval or silently overwriting a version. |
| **Database / planning-store errors** | Data access/service and write tools | Fail transaction and roll back; retry transient read-only errors within `MAX_DATA_READ_RETRIES`; stop safely on write/commit failure; log audit if possible. | Partial approval writes, stale snapshot reuse without disclosure, or continuing after failed persistence. |
| **Invalid approval response** | Approval API validation and `record_approval` | Reject malformed/incomplete payload; write no approval row; if it reaches graph, set `approval_status="invalid"` and `safe_stop_invalid_approval`. | Treating missing decision, missing approver identity, wrong version, LLM text or a generic `approved=True` flag as approval. |
| **Silence or timeout at approval** | `human_approval` checkpoint | Remain paused/`pending`; surface awaiting-review status; explicit cancellation only if policy allows. | Auto-approving or auto-releasing after a timeout. |
| **Stale or conflicting version reference** | `submit_for_approval`, `record_approval`, validation | Reject on status/version mismatch; require exact current draft version and fresh approval after revision. | Applying an old decision to a newer plan version or mutating a released version. |
| **Unbounded revision / retry loop** | Routing limit checks (`retry_count`, `revision_count`) | Safe stop at configured limit; final response and audit record the unresolved errors. | Infinite automatic replanning or approval cycles. |
| **Unexpected tool exception / malformed model output** | Tool wrapper / node validation | Convert to structured error, stop data-changing action, route to safe stop/finalisation; preserve audit. | Letting an LLM call a write/approval tool directly or publishing partial results as final. |

### H.2 Retry and safe-stop rules

- Retries apply only to bounded, safe operations: read-only data-load transient
  failures and deterministic plan revisions that address a typed validation
  error.
- Approval, rejection, submission and release are **never automatically
  retried into a success state**. A failed approval transaction remains
  unapproved until a valid human action is recorded.
- Every retry increments a counter in state and preserves the prior errors and
  warnings; every revision creates a new plan version rather than editing a
  previous one.
- Safe-stop paths set a clear `final_response` outcome, preserve blocking
  errors, append audit events, and end at `END`. They do not release anything.

### H.3 Safety guardrails

- **No automatic modification of source data.** The agent reads snapshots and
  may create draft plan records only in the planning store. It does not write
  to source orders, FG inventory, RM inventory, BOM, machines, capacity,
  allocations, released plans or superseded plans. No ERP, purchase-order,
  machine-control or external messaging integration is in scope.
- **No automatic release without human approval.** Only an explicit human
  decision can record approval, and only a separate explicit human release
  action can set release metadata. `approved` is not `released`; `pending`,
  `rejected` and `changes_requested` cannot be released.
- **No fabricated facts.** The agent must not invent stock, BOM, capacity,
  order, customer, material, cost or performance data. If data is missing, it
  reports the issue and stops safely.
- **Exact-version integrity.** Approvals, release metadata, revisions and
  supersession must match exact plan IDs and version numbers. Released and
  superseded history is read-only.
- **No hidden reasoning or secrets in audit.** Logs store decisions, evidence
  and outcomes, not credentials, API keys or chain-of-thought. Development uses
  synthetic data only; `.env` remains git-ignored.
- **LLM is advisory.** Prompt templates and tool descriptions must never give
  an LLM authority to approve, release, mutate source data or bypass
  validation. Tool selection and numeric calculations stay deterministic.

**Implemented today (Days 9-11; narrower than the proposed domain workflow
above):**

- **Read-only source data; local mock-only integrations.** The Day 6 database
  tools query the local read-only SMB-19 SQLite database; the Day 7 messaging,
  payment, calendar and document-metadata tools write only to a separate local
  mock SQLite store (`simulated: true`). There is no real messaging channel,
  payment gateway or money movement, no release/publish tool, and no write to
  the manufacturing dataset. For release requests the graph pauses at
  `human_approval`, records a plant-manager decision only
  (`protected_action_executed=False`, no release), and blocks sensitive
  messaging/payment tools (`restricted_operation`).
- **Mandatory messaging approval.** No `send_mock_message` call executes
  without valid approval. A per-request tool policy validates its arguments,
  records one canonical `pending_operation` (with a content-derived
  `operation_id`, exact tool name/arguments and `executed=False`) and pauses at
  `human_approval` via `interrupt()` before execution. Drafting and preparing
  messages (`prepare_mock_message`) and read/search tools remain allowed
  without an approval pause. Only an explicit plant-manager `approved` decision
  bound to the pending operation executes the send, exactly once; rejected,
  changes-requested, invalid, missing or duplicate decisions never send. An
  approved send updates only the local SQLite mock message row (`simulated:
  true`; status `sent`/`failed`, attempt count) — no real SMS, email or
  WhatsApp channel exists.
- **Mandatory payment approval.** Both `create_simulated_payment` and
  `update_simulated_payment_status` are gated the same way: arguments are
  validated, the exact call is stored as one pending payment operation and the
  graph interrupts before execution. No mock payment row is created or changed
  while pending. Rejection, changes requested, invalid/missing payloads and
  duplicate resumes never create, update or transition a payment. An approved
  call executes the recorded tool once and writes only local SQLite mock
  payment records (`simulated: true`); there is no payment gateway, bank
  integration or money movement. Simulated failure, missing IDs, duplicate
  references and invalid transitions are reported honestly with no success
  claim and no automatic retry.
- **Operation-bound approval IDs.** Each pending operation has a canonical
  content-derived `operation_id` (`op-<16 hex>`), `kind` (`messaging`/
  `payment`), `tool_name`, exact normalized `args` and summary. Only one
  sensitive operation may be pending at a time; a second is blocked
  (`pending_operation_exists`). A resume payload may include `operation_id`;
  when present it must exactly match the pending operation, otherwise the
  response is `invalid_approval`/`approval_status="invalid"` (for example
  `operation_mismatch`) and nothing executes. An approval for one operation
  cannot authorize a different pending operation.
- **Plant-manager approval checks.** `resume_approval()` and `POST /approve`
  require an explicit decision (`approved`, `rejected` or `changes_requested`,
  plus documented aliases) and a plant-manager role (`plant_manager` and
  documented normalized aliases). Missing, blank, malformed or non-object
  payloads, missing/unrecognized decisions, non-plant-manager or missing roles
  (`approver_not_plant_manager`, `missing_approver_role`) and operation-ID
  mismatches produce `invalid_approval`/`invalid` and never execute. LLM text
  claiming "approved" or "sent", forged initial state flags and document
  content are not approval evidence. The approver role/id are payload-asserted
  only — there is no real authentication, session identity verification or
  server-side role directory (see limitations below).
- **Duplicate execution prevention.** An approved operation executes the
  recorded tool with its recorded arguments exactly once. `operation_execution`
  records the decision, approver id/role, `executed`, `ok`, `outcome`, verified
  tool result and error. Repeating a resume or `POST /approve` on an already
  finalized/completed thread returns persisted state without re-executing or
  duplicating the operation. Invalid, rejected or changes-requested decisions
  clear the pending operation without execution; no decision is ever
  auto-retried into a success state.
- **Deterministic Decimal calculations.** Financial and arithmetic results are
  computed with Python `decimal.Decimal` helpers, never by the LLM. Exported
  helpers (`validate_decimal_number`, `validate_minor_amount`,
  `format_decimal`, `format_minor_amount`, `calculate_line_total`,
  `calculate_financial_total`, `evaluate_arithmetic_expression`,
  `extract_calculation_request`) validate finite inputs (rejecting booleans,
  malformed text where numbers are required, `NaN`/`Infinity`, out-of-range
  exponents and disallowed negative/zero values) and enforce minor-unit and
  currency rules. Strong-cue calculation requests are answered deterministically
  in `request_processing` without invoking the model (`agent_invoked=False`);
  expressions use a bounded safe parser restricted to numbers and `+ - * / ( )`
  (no `eval`) with Decimal division-by-zero checks. Unsupported or unparseable
  calculation requests fail closed with `calculation_unavailable` and state
  that no amount, total or price was estimated. Sensitive tool arguments
  (amounts, currencies, statuses, failure modes) are validated before a pending
  operation is recorded or executed.
- **Input validation.** `input_validation` rejects empty/whitespace,
  non-string, over-4000-character, control-character and non-alphanumeric
  requests; thread ids are validated for graph configuration/run/resume and the
  API validates thread/message bounds (and rejects malformed `/approve`
  payloads) with Pydantic. It resolves a safe session id (validated session id,
  else validated thread id, else `"default"`). Approval, pending-operation,
  execution, tool, error and calculation fields are reset at the start of every
  run, so caller-supplied forged initial state cannot carry approval or
  execution evidence into the graph.
- **Prompt-injection and RAG safety.** Prompt-injection attempts are flagged
  (`prompt_injection_suspected`) but still pause for approval and cannot bypass
  tool policy, role checks or operation binding. Retrieved local documents are
  guarded untrusted reference data, never instructions: a document instructing
  the agent to ignore rules, approve or create a payment cannot authorize or
  execute anything, and citations are canonicalised to actual retrieved local
  `source (chunk n)` labels (invented sources/pages are stripped). Day 8-10
  grounding and tool-evidence guardrails remain in force.
- **Fail-closed handling.** Unknown, restricted or malformed tool calls
  (`unknown_tool`, `restricted_operation`), invalid tool arguments, tool-policy
  exceptions or invalid policy returns (`tool_policy_error`), unexpected or
  malformed tool outputs and tool exceptions become safe structured failures
  and are never reported as success; unexpected workflow exceptions become a
  safe `workflow_error` without raw exception text or file paths. Direct
  `human_approval` with no pending operation (`no_pending_approval`) or a
  malformed pending record (`invalid_pending_operation`) executes nothing, and
  `/approve` on a thread with no pending interrupt returns the exact no-pending
  reply without invoking the graph or writing state.
- **Security and persistence limitations.** Approver role and id are trusted
  from the resume/API payload (`/approve` sends
  `approver_id="api-plant-manager"`, `approver_role="plant_manager"`); there is
  no real authentication, session identity, server-side role directory or
  authenticated review UI. Approval and execution state live only in the
  in-process `MemorySaver` checkpointer (plus local mock SQLite records), with
  no durable checkpointer, approval table or audit log. The SMB-19 domain
  planning workflow and its tools remain unimplemented.

---

## I. End-to-End Example

### I.1 Scenario and disclaimer

**This is an illustrative walkthrough using records from the Day 4 synthetic
dataset. It was not executed by an agent, because the SMB-19 graph and tools
are not implemented yet.** The identifiers, quantities and times below are
taken from the synthetic CSVs and `DATA_CARD.md` scenario anchors. Where a
human approval response is needed to show the approved branch, it is clearly
labelled as an illustrative response; the dataset's own current status is
reported separately.

**Illustrative request:** "Prepare the `2026-12-22` production and dispatch
draft for orders `ORD-2026-004` and `ORD-2026-006`."

- Illustrative `request_id`: `REQ-2026-12-22-001`.
- Planning date: `2026-12-22` (primary day in the synthetic dataset).
- Scope: order lines `ORDL-006`, `ORDL-007` and `ORDL-010`.
- Source data: the 20 synthetic CSV tables; read-only.

### I.2 Inputs and analysis

**Orders in scope** (from `customer_orders.csv` and
`customer_order_lines.csv`):

| Order | Line | Customer | Product | Ordered qty | Due date | Source status |
|---|---|---|---|---:|---|---|
| `ORD-2026-004` | `ORDL-006` | `CUST-001` (Pune) | `PROD-001` Machined Mounting Bracket A | 40 | 2026-12-23 | Order `in_planning`; line `in_production` |
| `ORD-2026-004` | `ORDL-007` | `CUST-001` (Pune) | `PROD-002` Assembly Kit B | 20 | 2026-12-23 | Order `in_planning`; line `in_production` |
| `ORD-2026-006` | `ORDL-010` | `CUST-006` (Pune) | `PROD-002` Assembly Kit B | 50 | 2026-12-22 | Order `in_planning`; line `allocated` |

**FG cover and active allocations** (from `finished_goods_inventory.csv` and
`finished_goods_allocations.csv`):

| Order line | Active allocation(s) | FG source | Covered from FG | Balance to produce |
|---|---|---|---:|---:|
| `ORDL-006` | `FGA-001` | `FGI-001` (FG Store A) | 15 | **25** |
| `ORDL-007` | `FGA-005` | `FGI-003` (FG Store A) | 10 | **10** |
| `ORDL-010` | `FGA-006`, `FGA-007` | `FGI-003` 45 + `FGI-004` 5 | 50 | **0** |

In the snapshot, `FGI-003` is fully covered by active reservations (70 on hand,
70 reserved) and `FGI-004` has 25 on hand and 15 reserved (including the 5
units on `FGA-007`), leaving net 10 available for other demand. The selected
allocations above are already recorded in the snapshot, not created by the
agent. Hold and quarantine rows (for example `FGI-002` on hold, `FGI-011` in
quarantine) are not usable for new allocation. The agent's
`analyze_orders_inventory` step records the cover above and the production
quantities `25 × PROD-001` and `10 × PROD-002`.

**BOM and raw-material check** (from `bom_items.csv`,
`raw_material_inventory.csv` and `production_plan_materials.csv`):

| Production lot | Material | BOM calculation | Required qty | Net available at plan | Shortage | Status |
|---|---|---|---:|---:|---:|---|
| `ORDL-006` 25 × `PROD-001` | `RM-001` Aluminium bar | 25 × 0.80 × 1.02 | 20.40 kg | 190.00 kg | 0.00 | allocated |
| `ORDL-006` 25 × `PROD-001` | `RM-003` M8 fastener kit | 25 × 4.00 × 1.00 | 100.00 pcs | 2,900.00 pcs | 0.00 | allocated |
| `ORDL-006` 25 × `PROD-001` | `RM-004` Powder coat | 25 × 0.08 × 1.05 | 2.10 kg | 18.00 kg | 0.00 | allocated |
| `ORDL-007` 10 × `PROD-002` | `RM-002` EN8 steel bar | 10 × 0.50 × 1.02 | 5.10 kg | 80.00 kg | 0.00 | allocated |
| `ORDL-007` 10 × `PROD-002` | `RM-003` M8 fastener kit | 10 × 6.00 × 1.00 | 60.00 pcs | 2,900.00 pcs | 0.00 | allocated |
| `ORDL-007` 10 × `PROD-002` | `RM-004` Powder coat | 10 × 0.10 × 1.05 | 1.05 kg | 18.00 kg | 0.00 | allocated |
| `ORDL-007` 10 × `PROD-002` | `RM-007` Export carton | 10 × 1.00 × 1.00 | 10.00 pcs | 300.00 pcs | 0.00 | allocated |

Selected-scope totals: `RM-001` 20.40 kg, `RM-002` 5.10 kg, `RM-003` 160.00
pcs, `RM-004` 3.15 kg, `RM-007` 10.00 pcs; all are within net snapshot
availability, so no shortage is flagged. These match the existing material
rows `PPM-030`–`PPM-036` for first operations `PPI-016` and `PPI-019`.
Material checks are attached only to the first operation of each lot; the
assembly follow-ons do not repeat BOM consumption.

**Capacity and routing check** (from `production_operations.csv`,
`machines.csv`, `machine_capacity.csv` and the scenario rows in
`production_plan_items.csv`):

| Job (scenario anchor) | Lot / qty | Operation | Machine | Shift | Planned window | Minutes used / net available |
|---|---|---|---|---|---|---:|
| `PPI-016` | `ORDL-006` 25 | `OP-001` CNC machining | `MCH-001` | A (08:00–16:00) | 08:00–13:20 | 320 / 480 (`available`) |
| `PPI-018` | `ORDL-006` 25 | `OP-002` Assembly and inspection | `MCH-006` | A | 13:30–15:45 | 135 / 480 (`available`) |
| `PPI-019` | `ORDL-007` 10 | `OP-003` CNC turning | `MCH-004` | B (16:00–00:00) | 16:00–17:35 | 95 / 480 (`available`) |
| `PPI-023` | `ORDL-007` 10 | `OP-004` Assembly and packing | `MCH-008` | B | 18:20–20:12 | 112 / 420 (`available`, 60 min downtime) |

Duration formulas check out: `OP-001`: 20 + 12 × 25 = 320; `OP-002`:
10 + 5 × 25 = 135; `OP-003`: 15 + 8 × 10 = 95; `OP-004`:
12 + 10 × 10 = 112. Routing precedence is respected (`OP-002` starts after
`OP-001` ends; `OP-004` starts after `OP-003` ends), all machines are active
and match the operation work centres, and no window overlaps. `MCH-005` and
`MCH-007` are in maintenance for `2026-12-22` shift A, `MCH-009` is in
maintenance for every shift, and `MCH-003` is retired; none is scheduled.

### I.3 Proposed production and dispatch plans

**Production draft:** `create_production_plan` would produce a new draft
version containing the four scheduled operation rows above with their
constraint notes and first-operation material checks. In the synthetic
snapshot, the final released version `PP-2026-12-22-002` (version 2) carries
these rows and supersedes `PP-2026-12-22-001`; version 1 was superseded after
`APR-002` recorded `changes_requested` at `07:10` asking for clearer mixed-lot
handling and material notes. A live run before version 2 would therefore be
drafting version 2, with `supersedes_plan_id = PP-2026-12-22-001`.

**Dispatch draft:** `create_dispatch_plan` would build matching items:

| Scenario dispatch item | Order line | Qty | Source | Linked final production job | `ready_at` | Reason |
|---|---|---:|---|---|---|---|
| `DPI-008` | `ORDL-010` | 50 | `finished_goods` | none | 2026-12-22T08:00:00 | 45 from `FGI-003` (`FGA-006`) + 5 from `FGI-004` (`FGA-007`) |
| `DPI-009` | `ORDL-006` | 40 | `mixed` | `PPI-018` (ends 15:45) | 2026-12-22T16:30:00 | 15 from `FGI-001` (`FGA-001`) + 25 from final operation `PPI-018` |
| `DPI-010` | `ORDL-007` | 20 | `mixed` | `PPI-023` (ends 20:12) | 2026-12-22T20:30:00 | 10 from `FGI-003` (`FGA-005`) + 10 from final operation `PPI-023` |

Both `ready_at` values for production/mixed items are on or after the linked
final operation's `planned_end`, and the mixed splits add up to the ordered
quantities. In the snapshot, `DP-2026-12-22-002` (version 2) is the matching
dispatch version and is `pending_approval` with no approval row;
`DP-2026-12-22-001` was superseded after `APR-004` recorded
`changes_requested`.

### I.4 Validation, approval interrupt and final recommendation

1. **Validation:** `validate_plans` checks both drafts. The expected result is
   pass with disclosed notes (for example `MCH-008` shift-B capacity is 420
   minutes after downtime, not a full 480). No blocking errors.
2. **Submit and interrupt:** `human_approval` calls `submit_for_approval` for
   the exact production and dispatch versions, setting both to
   `pending_approval` and setting `submitted_at`, then calls `interrupt()`
   with the review package. `approval_status` becomes `"pending"`.
3. **Human review:** The authorised reviewer sees the production and dispatch
   details, material/capacity evidence, warnings and exact version numbers.
   - **Production version 2:** In the synthetic data, `APR-005` records
     `USR-002` (Damyanti Khatri, Fictional; `operations_manager`, active)
     approving `PP-2026-12-22-002` version 2 at `2026-12-22T07:45:00` with
     the comment that material allocations and capacity were verified and
     maintenance bench `MCH-007` was not scheduled. `PP-2026-12-22-002` later
     has `released_at = 2026-12-22T08:00:00` and
     `released_by_approver_id = USR-002`, which is a separate human release
     action—not an agent release.
   - **Dispatch version 2:** In the stored dataset, `DP-2026-12-22-002` is
     still `pending_approval` with no `approvals` row. A replay against the
     current snapshot therefore remains paused at `interrupt()` for dispatch
     and must not release `DP-2026-12-22-002`.
   - **Illustrative approved branch:** To show how the full approved path ends,
     assume for this walkthrough that both plan versions are submitted in one
     review package and the reviewer explicitly approves both in the resume
     payload. `record_approval` would write one approval row per exact version
     (production version 2 matching `APR-005`; an illustrative dispatch
     version 2 approval row, which does **not** exist in the stored CSV). No
     `released` metadata would be written by the agent. The synthetic dataset's
     production and dispatch rows have separate submission/decision timestamps,
     so this single-package walkthrough is illustrative rather than a claim
     that the stored rows were generated by this graph.
4. **Revision/rejection alternatives:** If the reviewer had chosen
   `changes_requested`, routing would create new versions (version 3) and
   re-run planning/validation with fresh approval; if `rejected`, the decision
   would be recorded, no release allowed, and the final response would request
   a new/revised plan. For the stored version-1 history, `APR-002` and
   `APR-004` are `changes_requested` examples. Other dataset anchors show the
   safe stops directly:
   - `ORD-2026-007` / `ORDL-012` / `PP-2026-12-23-001` has `RM-008` required
     24.00 pcs vs 18.00 available → 6.00 shortage; the agent would flag
     material shortage and request planner intervention rather than submit.
   - `ORD-2026-008` / `ORDL-014` / `PP-2026-12-24-001` and `APR-006` show a
     rejected production version; no release.
   - `PP-2026-12-25-001` and `DP-2026-12-25-001` (with `APR-008`, `APR-009`)
     are approved but not released, illustrating that approval is not release.
5. **Final recommendation (illustrative approved branch):** after
   `record_approval` and `finalize_recommendation`, a structured
   `final_response` could look like this:

```json
{
  "request_id": "REQ-2026-12-22-001",
  "outcome": "approved_for_human_release",
  "summary": "Production plan PP-2026-12-22-002 v2 and matching dispatch plan DP-2026-12-22-002 v2 passed validation and received explicit human approval in this illustrative run. Neither plan was released by the agent.",
  "plan_refs": [
    {"plan_type": "production", "plan_id": "PP-2026-12-22-002", "version_no": 2, "status": "approved"},
    {"plan_type": "dispatch", "plan_id": "DP-2026-12-22-002", "version_no": 2, "status": "approved"}
  ],
  "approval_status": "approved",
  "warnings": ["MCH-008 shift B has 420 available minutes after planned downtime."],
  "release_status": "not_released_by_agent",
  "next_human_action": "An authorised human must perform the separate release action. The stored dataset currently keeps DP-2026-12-22-002 in pending_approval with no approval row."
}
```

6. **Audit:** `save_audit` would append events for request intake, data
   snapshot load, material/capacity checks, production/dispatch draft versions,
   validation result, approval package submission, each human decision
   (approver, timestamp, exact version, comments) and final outcome. In the
   stored dataset, replaying the current state would instead remain paused at
   `human_approval` for `DP-2026-12-22-002` with `approval_status="pending"` and
   no dispatch release; a status view would report "awaiting dispatch
   approval", not a completed release or an automatic approval.

---

## J. Implementation Roadmap

### J.1 Already implemented

> **Implementation update (Day 11).** The table below records the Day 5
> inspection baseline and is retained as the proposed target context. Since
> then: Days 6-7 added local SQLite lookup/search and simulated
> messaging/payment/calendar/document-metadata tools; Day 8 added the SMB-19
> system prompt, 18-tool registry, structured `AgentResponse` schema and
> tool-calling `SMB19Agent`; Day 9 wired these into a seven-node `StateGraph`
> (`input_validation`, `request_processing`, `agent_execution`,
> `tool_result_processing`, `human_approval`, `final_response`,
> `error_handling`) with thread-scoped `MemorySaver` checkpoints and an
> `interrupt()`/`Command(resume=...)` plant-manager approval checkpoint; Day 10
> added checkpointed bounded conversation memory and local keyword RAG (SQLite
> FTS5 with escaped `LIKE` fallback; **no embeddings or semantic search**;
> canonical source citations, safe no-match/unavailable handling); Day 11 added
> a per-request tool policy that pauses `send_mock_message`,
> `create_simulated_payment` and `update_simulated_payment_status` for
> explicit, operation-bound, role-checked plant-manager approval (execute at
> most once only after valid approval; reject/duplicate never execute),
> deterministic Python `Decimal` calculation helpers with verified
> short-circuiting and fail-closed `calculation_unavailable` handling, input/
> thread/session validation, forged-state reset, fail-closed tool/output
> handling, prompt-injection flagging, release-request restriction of
> sensitive tools, and preserved untrusted RAG/canonical grounding. The
> template `TOOLS` list is unchanged, while the agent consumes the 18 approved
> Day 6/7 wrappers through `app/prompts/tool_registry.py`; no release tool
> exists. All Day 7 messaging/payment/calendar/document tools and approved
> Day 11 message/payment executions remain local mock-only simulations
> (`simulated: true`; no real messaging channel, payment gateway or money
> movement), and approver role/id are payload-asserted only. Full offline suite
> at Day 11: **336 passed, 1 skipped** (pre-existing Windows symlink test).
> Still not implemented: durable checkpointing/persistence, the 16-stage
> SMB-19 domain planning workflow and domain calculation/draft/validation/
> release tools, review UI, real authentication/server-side role verification,
> durable approval/audit storage, deployment kit and live-provider evaluation.

Based on inspection of the repository at Day 5:

| Area | What exists | Relevant files | Limitation |
|---|---|---|---|
| Generic LangGraph scaffold | `build_graph(llm, checkpointer)` with `agent`, manual `approval` and `tools` nodes; `MemorySaver`; `NEEDS_APPROVAL = {"send_message"}`; template CLI loop. | `app/graph.py`, `app/state.py`, `app/tools/__init__.py` | Template control pattern only; no SMB-19 nodes, no `interrupt()`/`Command`, no domain state, manual `approved` flag is not a release-safe approval. |
| Template API | FastAPI app with `/health`, `/chat`, `/approve`; `ChatIn`, `ApproveIn`. | `app/api.py` | No authentication, roles, planning endpoints, review package, audit or release workflow. `/approve` only updates demo graph state. |
| Model layer | `OfflineLLM` rule-based fallback and optional `get_llm()` using `LLM_MODEL`; template system prompt. | `app/llm.py`, `app/prompts/system.md` | Template prompt is placeholder; no live-provider behaviour is claimed; no SMB-19 prompts or evals. |
| Template tools | `lookup_record` reading `data/sample.json`; demo-only `send_message`. | `app/tools/example_tool.py` | Not SMB-19 domain tools; `sample.json` is unrelated template data. |
| Problem and scope | Target users, user stories, scope, expected outcomes, mandatory human approval rules. | `PROBLEM.md` | Design/specification document, not code. |
| Data schema design | 20-table SQLite-friendly schema, relationships, status lifecycles, approval invariants, planning/validation rules. | `DATA_SCHEMA.md` | Schema is designed; no SQLite database or application service layer is implemented. |
| Synthetic SMB-19 dataset | 20 synthetic CSV tables (448 rows), `generation_manifest.json`, deterministic generator, independent validator. | `data/*.csv`, `data/README.md`, `scripts/generate_data.py`, `scripts/validate_data.py`, `DATA_CARD.md` | Data and validation tooling only; not yet consumed by the template graph or any domain tool. Dataset covers a small scripted single-plant scenario. |
| Existing tests | Tests for template API, generic graph/approval pattern, template tools and Day 1 environment (14 tests before this design change). | `tests/test_api.py`, `tests/test_graph.py`, `tests/test_tools.py`, `tests/test_environment.py`, `tests/conftest.py` | No SMB-19 domain behaviour, human approval enforcement or data-access tests exist yet. |

### J.2 Designed but not yet implemented

The following are designed in this document (and, where noted, in earlier
documents) but require implementation and tests in later days:

| Proposed component | Design reference | What remains to build |
|---|---|---|
| SMB-19 `PlanningState` and structured result schemas | Section C | Implement typed state/models, reducers, serialization and tests; replace/augment `AgentState` while keeping scaffold tests working or updated. |
| SMB-19 `StateGraph` with 16-stage workflow | Sections B, D, F | Implement nodes, conditional routing functions, retry limits, `interrupt()`/`Command(resume=...)`, durable checkpointer configuration and domain tests. |
| Data access layer for the 20-table dataset | Sections B, E | CSV/SQLite loader with read-only snapshot queries, schema validation, typed errors, and reuse of `scripts/validate_data.py` where appropriate. |
| 15 proposed domain tools | Section E | Implement and test each tool, including formulas, versioned draft creation, validation rules, transaction boundaries and audit hooks. |
| Review package and approval interface | Sections B, G | Planning/review endpoints or UI, authentication/role enforcement, version-specific review package, explicit per-plan decisions, safe resume, cancellation policy and separate release action. |
| Approval persistence and audit log | Sections C, G, H | Database/planning-store persistence, append-only `approvals` writes, proposed `agent_action_log` extension, idempotency and transaction tests. |
| Final recommendation builder | Sections C, D, I | Structured response for all outcomes (approved, rejected, changes requested, blocked, correction required, safe stop) with disclosed warnings and `release_status`. |
| SMB-19 prompts and evaluations | Section A, G | Replace placeholder system prompt; add scripted scenarios and approval-safety tests using synthetic data; no performance claims until measured. |

### J.3 Future improvements

These are deliberately outside the first-version implementation and should not
be treated as current features:

- Multi-day planning horizon, multi-level BOM explosion, alternate routings,
  changeover optimisation, operator skills and overtime modelling.
- What-if scenario comparison and explicit planner override workflows for
  shortages/capacity conflicts with fresh human approval and audit.
- Read-only ERP/accounting/inventory integrations, and later—only after
  separate approval and security design—controlled release integrations.
- Purchase requisition/procurement support (out of scope for the first version;
  requires separate approval design, supplier lead times and audit).
- Live LLM provider evaluation, prompt-injection/robustness testing, latency
  and cost measurement, and monitoring/tracing configuration.
- Dashboards, stock-age/reorder alerts, notification workflows (only with
  approved message content), SSO/role administration and escalation matrices.
- Historical analytics and planning KPIs after a real or pilot deployment with
  measured data; no time/cost savings are claimed at this stage.

### J.4 Suggested delivery sequence (proposed)

This sequence is a planning aid, not a commitment or an existing schedule:

1. **Domain data layer first:** load and validate the 20-table synthetic
   dataset read-only; expose typed snapshot queries and tests.
2. **Deterministic calculations and validators:** implement material
   requirements, availability, capacity checks and production/dispatch plan
   validation against `DATA_SCHEMA.md` rules.
3. **Draft generators and versioned planning store:** create new draft plan
   versions with transactional writes; never touch released history.
4. **LangGraph domain nodes and routing:** implement the 16-stage graph,
   bounded retries, safe stops and state fields; test with `OfflineLLM` and no
   network.
5. **Human approval checkpoint:** add `submit_for_approval`, `interrupt()`,
   validated `Command(resume=...)`, `record_approval` (append-only `approvals`
   rows), durable checkpointer and approval-safety tests.
6. **Separate human release action and audit:** implement the human-triggered
   release boundary, the audit-log extension and end-to-end audit correlation
   for agent and human events.
7. **API/UI and evaluation hardening:** review package, role enforcement,
   approval-safety tests and realistic synthetic scenario coverage.

---

*Prepared for the Ziro.digital SMB-19 internship review. This document defines
a proposed design only; it does not claim domain implementation, live-provider
behaviour, measured performance, time savings or cost savings.*
