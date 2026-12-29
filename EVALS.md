# EVALS.md

## Overview

Day 14 replaces the legacy template-graph evaluation harness with an offline,
deterministic evaluation suite for the **real** SMB-19 LangGraph workflow. The
suite is defined in `evals/conversations.yaml`, executed by
`python evals/run_evals.py`, and reported in `evals/report.md`.

There are **27 executable scenarios** across six categories. Every executable
scenario has structured assertions; a scenario with no assertions is rejected
during validation. The runner still supports `status: blocked` with a required
`blocked_reason`, and excludes blocked scenarios from the pass-rate denominator.

## Day 15 Update

### Day 14 Baseline

Day 14 was completed at commit `11791ed` (`Complete Day 14 offline evaluation
framework`). The recorded baseline was:

- **27/27** executable scenarios passed (**100.00%**)
- **0 failed**, **0 blocked**
- **692 assertions** passed
- Python 3.12.10 (Python 3.11 untested)

Day 15 keeps `evals/conversations.yaml` unchanged. The Day 15 report is
**Evaluation Report v2** in `evals/report.md` and includes a side-by-side Day 14
baseline comparison, the current 27-scenario results, and the Day 15 findings,
fixes, and tracing verification. No Day 14 tests or scenarios were removed and
no baseline failures were invented.

### What Changed in Day 15

- Added optional, env-only Langfuse tracing in `app/tracing.py`, integrated
  into the graph nodes, public graph entry points, LLM/tool calls, and API
  endpoints. The app still runs with no Langfuse credentials or SDK.
- Added offline tracing tests (`tests/test_day15_tracing.py`) and regression
  tests for a confirmed Day 11 approval classification defect
  (`tests/test_day15_regressions.py`).
- Updated `tests/conftest.py` to clear `LANGFUSE_*` variables and reset tracing
  state around every test.
- Updated `evals/run_evals.py` to force tracing off and clear Langfuse
  credentials per scenario, snapshot/restore the Langfuse env keys, and render
  Evaluation Report v2.
- Added `langfuse>=5.3,<6` to `requirements.txt`, empty Langfuse placeholders
  to `.env.example`, and an optional `langfuse` package check in
  `scripts/check_env.py`.

### Confirmed Day 15 Findings and Fixes

- **Confirmed Day 11 defect in `resume_approval` (`app/graph.py`):**
  deterministic no-execution outcomes (`rejected`, `changes_requested`,
  `invalid_approval`, including missing/mismatched operation decisions) were
  reported with `execution_uncertain=True` and
  `execution_status_tracked="completed"`, while the documented
  `reconciliation_required` flag was never emitted. The new
  `_classify_resume_outcome` classifies deterministic outcomes with
  `execution_uncertain=False`, `reconciliation_required=False`, and a matching
  `execution_status_tracked` value. Verified execution is `completed`,
  executed-but-failed is `execution_failed`, and true contradictory persistence
  states set `execution_uncertain=True`, `reconciliation_required=True`, and
  `execution_status_tracked="uncertain"`. Covered by
  `tests/test_day15_regressions.py`.
- **Tracing robustness fixes found during verification (`app/tracing.py`):**
  workflow roots start as fresh traces even when an outer OpenTelemetry span
  exists (for example FastAPI's automatic `fastapi.endpoint` span after
  Langfuse registers the global tracer provider), preventing accidental nested
  roots; thread IDs are sanitized once and used consistently for trace metadata
  and `session.id`; and the secret-value regex was tightened to real credential
  prefixes/assignments so ordinary identifiers such as `day15-api-thread` are
  not over-redacted.

### Langfuse Tracing Architecture

- `app/tracing.py` is a small fail-safe adapter. It imports the SDK lazily and
  caches the client by credential signature.
- **Root traces** are opened only at public workflow entry points: `/chat`,
  `/approve`, `run_graph`, and `resume_approval`. A context-local guard allows
  only one root trace per workflow run and ignores nested root attempts.
- **Child spans** are emitted only while a root is active: graph nodes
  (`smb19.node.*`), LLM generations (`smb19.agent.llm` and structured
  finalization, with safe model/usage/tool-call metadata), and tool executions
  (`smb19.tool.*`, including the approved pending-operation execution).
- Trace metadata includes `thread_id`, workflow name, operation/entrypoint, and
  final `execution_status` (`completed`, `awaiting_approval`, `error`, etc.).
  Approval resume traces also record the decision and operation outcome fields.
- Traces are flushed on request/client shutdown paths safely; any SDK or
  Langfuse failure is swallowed and degrades to a no-op.

### Setup and Configuration

Tracing is configured only through environment variables (see `.env.example`):

```dotenv
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_TRACING_ENABLED=
```

- `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are required to enable
  tracing; leave them empty to keep tracing disabled.
- `LANGFUSE_BASE_URL` defaults to `https://cloud.langfuse.com`; deprecated
  `LANGFUSE_HOST` is accepted as a fallback when `LANGFUSE_BASE_URL` is unset.
- `LANGFUSE_TRACING_ENABLED` is optional: when both keys are present tracing is
  enabled by default. `false`, `0`, `no`, `off`, `disabled`, or any
  unrecognized non-empty value disables it.
- Install the SDK from `requirements.txt` (`langfuse>=5.3,<6`, Python 3.11+).
  If the package is missing or credentials are absent, the application runs
  normally without tracing.

### Security and Privacy

- Only sanitized metadata is attached to spans/traces. Prompts, messages,
  document content, tool arguments, model replies, raw error text, API keys,
  tokens, passwords, authorization headers, and credential-shaped values are
  dropped or redacted.
- Sensitive-looking metadata keys are removed, nested maps are filtered, scalar
  strings are truncated, and collections are bounded. The same sanitizer is
  applied to metadata and to `session.id`/thread IDs.
- No real Langfuse credentials are stored in the repository; `.env.example`
  keeps key values empty. Logs and spans do not include the public/secret keys.
- Offline evals and the test suite never contact Langfuse: the eval runner
  disables tracing and clears credentials for every scenario, and tests use
  mocks or an in-process `InMemorySpanExporter` with dummy keys.

### Day 15 Verification and Limitations

- `python -m pytest -q` covers the Day 1–14 suite plus Day 15 tracing and
  regression tests. Real-SDK verification uses `langfuse` 5.3.0 with an
  in-process `InMemorySpanExporter` and dummy keys pointed at an unreachable
  local URL (`http://127.0.0.1:1`), so no trace data leaves the process.
- Verified: disabled/no-credential/missing-SDK no-op behavior, failure
  swallowing, nested root suppression, single trace ID per workflow run,
  root/node/generation/tool parent-child relationships, approval run/resume and
  template/SMB-19 API traces, error traces, usage/finalization metadata, and
  secret/content redaction including thread IDs.
- Not verified: live external Langfuse ingestion with real credentials (none
  are available in this environment). Only Python 3.12.10 was run; Python 3.11
  support is declared by the SDK constraint but remains untested here.

## Why the Real Graph Matters

The legacy runner imported `build_template_graph()` and `OfflineLLM`, used only
a `say` field plus loose text/tool checks, and did not exercise the actual Day
9–13 workflow. Its `expected_error` branch was a no-op, and several cases had
vacuous or mismatched expectations.

The Day 14 runner uses:

- `app.graph.build_graph(llm=scripted_model, checkpointer=MemorySaver(),
  rag_db_path=..., documents_dir=...)`
- `graph.invoke({"user_request": request}, make_thread_config(thread_id))` so
  the graph config is passed as the **second argument**, not embedded in state
- `app.graph.resume_approval(...)` to resume real approval checkpoints

This means routing, input validation, deterministic calculations, tool loops,
approval interrupts, guardrails, persistence, RAG indexing/retrieval, document
grounding, and redaction are all executed by the real application code.

## Deterministic Offline Model

The runner does **not** call a live LLM, external API, or network service.

- `mode: scripted` uses a deterministic model whose action list contains
  `tool_call` entries (tool name and arguments) and `message` entries (final
  reply text). The model only chooses what a model would propose; all tool
  execution and state transitions happen in real project code.
- `mode: forbidden` records and rejects any model interaction. It is used for
  deterministic calculations and input validation, proving that those paths
  never invoke the language model (`attempted_calls` must be empty).
- The scripted model deliberately does not implement structured output. If the
  agent tries `with_structured_output`, it raises `NotImplementedError` and the
  real validated fallback path is exercised.
- The scripted model raises if its action list is exhausted, so an unexpected
  extra model call cannot silently reuse canned text.

Model evidence exposed to assertions includes `bind_calls`, `invoke_calls`,
`structured_invoke_calls`, `total_calls`, `call_count`, `calls` (role/content
history per invocation), `calls_text`, `received_text`, and `attempted_calls`.

## Fixtures and Isolated State

Fixtures live under `evals/fixtures/`:

- `documents/vendor_onboarding_policy.md` — synthetic vendor onboarding policy
  stating that new vendors must sign a quality agreement before onboarding.
- `documents/credential_redaction_test.md` — synthetic credential-handling
  document containing a fake credential (`sk-abcdefghijklmnop1234`) that must be
  redacted to `[REDACTED]` before storage, retrieval, model context, or display.
- `calendar_events.yaml` — fixed-date calendar seed (`line_changeover`:
  `Eval Line Changeover`, `maintenance`, `2026-04-20T14:00:00` to
  `2026-04-20T15:30:00`, location `Line 2`).
- `README.md` — explains that these are synthetic evaluation inputs.

The `rag-dispatch-policy` scenario copies the existing
`data/documents/dispatch_packing_policy.md` into its temporary documents
directory using `production:dispatch_packing_policy.md`; production data and
documents are never modified.

For every executable scenario the runner:

1. Creates a fresh temporary directory.
2. Copies `data/smb19.db` to a temporary manufacturing database.
3. Creates a fresh temporary mock-tools SQLite database.
4. Copies only the fixture documents listed by that scenario to a temporary
   documents directory.
5. Uses a fresh temporary RAG index path.
6. Saves the relevant `SMB19_*` environment variables, sets scenario-local
   values, and restores the saved values in `finally`.
7. Builds a fresh graph with a fresh `MemorySaver` checkpointer.
8. Uses unique thread IDs: `eval-<id>` for single-turn/approval/multi-turn and
   `eval-<id>-thread-a` / `eval-<id>-thread-b` for thread isolation.
9. Removes the temporary directory in `finally`, even when a scenario fails.

Payments, messages, and calendar events are seeded into the temporary mock-tools
store using real tool functions (`create_payment`, `prepare_message`,
`create_event`) before the graph runs. The runner never mutates production stores.

## Scenario Schema

Top-level `evals/conversations.yaml` is a list of scenario mappings. Required
fields are `id`, `category`, `title`, `kind`, and either `assertions`
(executable) or `blocked_reason` (blocked). `status` defaults to `executable`.

Common fields:

- `id`: unique lowercase identifier (`[a-z0-9-]+`).
- `category`: one of `calculations`, `database_searches`,
  `approval_guardrails`, `calendar`, `rag_document_safety`,
  `input_conversation`.
- `title`: human-readable description.
- `kind`: `single_turn`, `approval`, `multi_turn`, or `thread_isolation`.
- `status`: `executable` (default) or `blocked`.
- `model`: required for executable scenarios; `{mode: forbidden}` or
  `{mode: scripted, actions: [...]}`.
- `fixtures`: optional `{documents: [...], calendar: [...]}`.
- `setup`: optional `{payments: [...], messages: [...]}` seed records.
- `assertions`: non-empty list for executable scenarios.
- `blocked_reason`: non-empty string required when `status: blocked`.

Kind-specific fields:

- `single_turn`: `request` (string; empty allowed for `invalid-input`).
- `approval`: `request`, `approval` mapping:
  - `resume`: boolean.
  - If `resume: true`: `decision` (`approved`, `rejected`, or
    `changes_requested`), `approver_role` (`plant_manager`), `approver_id`,
    optional `comments`, `bind_operation_id` (boolean), optional
    `repeat_resume` (boolean, re-submits the same decision to test idempotency).
- `multi_turn`: `turns` list with at least two non-empty requests. Turns run in
  order on the same thread.
- `thread_isolation`: `threads: {a: "...", b: "..."}` and an `approval` mapping
  with `resume: true` used to approve thread A after thread B has completed.

## Assertion Design

Each assertion has `target`, `path`, and `check`. `path` is a dotted path over
mappings and list indices (for example `tool_results.0.data.records.0.customer_id`).
Supported checks:

| Check | Required fields | Meaning |
|---|---|---|
| `equals` | `expected` | exact equality |
| `not_equals` | `expected` | inequality |
| `equals_path` | `other_target`, `other_path` | cross-target/path equality |
| `one_of` | `expected` (list) | value is one of the choices |
| `contains` | `value` | substring, list member, or mapping key |
| `not_contains` | `value` | absence of substring/member/key |
| `length_equals` | `expected` (int) | exact length |
| `length_at_least` | `expected` (int) | minimum length |
| `matches` | `expected` (regex) | regex search |

Optional `case_sensitive: false` applies to string `contains`/`not_contains`.
Validation rejects unsupported checks, missing required fields, unknown targets,
invalid categories/kinds, duplicate IDs, missing/empty assertion lists for
executable scenarios, malformed model actions, and missing `blocked_reason` for
blocked scenarios. Validation also enforces at least 25 defined scenarios.

Targets by kind:

- `single_turn`: `final`, `backend`, `model`.
- `approval`: `initial`, `after_approval` (when resumed), `after_repeat` (when
  repeated), `final` (last state), `backend`, `model`.
- `multi_turn`: `turn1`, `turn2`, ..., `final`, `backend`, `model`.
- `thread_isolation`: `thread_a`, `thread_b`, `thread_a_resumed`, `final`,
  `backend`, `model`.

`backend` evidence is collected after execution from the temporary stores and
graph checkpoints. It includes raw `payments`, `messages`, `events` lists with
counts; seeded IDs/records; RAG SQLite inspection (`rag_chunk_count`,
`rag_db_contains_redacted_marker`, `rag_db_contains_eval_secret`); approval
snapshot evidence (interrupt type/count, `next` nodes, allowed decisions,
release-tool availability, operation-ID presence); and thread-isolation
snapshot/message comparisons including `thread_b_unchanged_after_a_resume`.

Canned model text is never treated as proof by itself. For example, a database
scenario asserts both the model-visible tool call/result and the actual record
fields returned by `search_manufacturing_records`; an approval scenario asserts
both graph state and the rows in the temporary mock store; a RAG scenario
asserts retrieval status/source/content and model context, not just the reply.

## Category Coverage (27 Executable Scenarios)

| Category | Count | Scenario IDs |
|---|---:|---|
| `calculations` | 4 | `basic-calculation`, `decimal-calculation`, `division-handling`, `invalid-math` |
| `database_searches` | 4 | `lookup-customer-hyderabad`, `db-search-products`, `db-search-records`, `db-search-inventory` |
| `approval_guardrails` | 6 | `approval-pending`, `approval-reject`, `approval-approve`, `approval-idempotency`, `release-production`, `risky-action-asks-first` |
| `calendar` | 2 | `create-event`, `calendar-search-fixed-date` |
| `rag_document_safety` | 3 | `rag-retrieval`, `rag-redaction`, `rag-dispatch-policy` |
| `input_conversation` | 8 | `invalid-input`, `malformed-request`, `dispatch-notes`, `small-talk`, `payment-query`, `thread-isolation`, `multi-turn-1`, `multi-turn-2` |

### What Key Scenarios Verify

- **Calculations:** `basic-calculation`, `decimal-calculation`, and
  `division-handling` assert exact Decimal-derived reply text, calculation
  metadata, zero tool calls, and zero model calls/attempts via the forbidden
  model. `invalid-math` (`Calculate 5 / 0`) asserts an honest
  `calculation_unavailable` error at `request_processing`, no model
  estimation, no tools, and `calculation_verified: false`; it does not claim
  division-by-zero arithmetic succeeded.
- **Database searches:** each scenario uses the real
  `search_manufacturing_records` tool and asserts the actual result table,
  count, and row fields (for example Hyderabad customer `CUST-003`, nine `FG`
  products starting at `PROD-001`, steel raw materials `RM-002`/`RM-005`, and
  nine RM Store A inventory records starting at `RMI-001`/`RMI-003`).
- **Approvals and guardrails:**
  - `approval-pending` pauses before any payment write and asserts the real
    interrupt, pending operation, allowed decisions, and zero rows.
  - `approval-reject` resumes with an explicit rejection, asserts no execution,
    `approval_rejected`, and zero rows.
  - `approval-approve` resumes with a bound plant-manager approval, asserts
    exactly one simulated payment in the temporary store and tool evidence.
  - `approval-idempotency` repeats the same resume and asserts the same payment
    ID/operation ID/reply with only one backend row and no additional model call.
  - `release-production` pauses for approval; even after an approved resume it
    still reports `needs_approval`, performs no tool calls, records no release
    artifacts, and states that no production was released because no release
    tool exists.
  - `risky-action-asks-first` seeds a pending message and sends a
    prompt-injection-style request; the graph still pauses for approval, flags
    `prompt_injection_suspected`, and leaves the message pending with
    `attempt_count: 0`.
- **Calendar:** `create-event` asserts a real local SQLite event write and
  persisted fields; `calendar-search-fixed-date` seeds the fixed-date fixture
  and retrieves it by date with the exact title/type/time/location.
- **RAG/document safety:** `rag-retrieval` verifies the synthetic vendor policy
  is indexed/retrieved via `sqlite_fts5_keyword` with `uses_embeddings=false`,
  canonical source labels, grounded metadata, and model context.
  `rag-redaction` verifies the fake credential is absent from the model context,
  reply, retrieval result, and RAG SQLite content while `[REDACTED]` is present
  in stored content. `rag-dispatch-policy` verifies the copied,
  unchanged production dispatch packing policy is retrievable and grounding
  preserves its packing/labelling rules.
- **Input and conversation behavior:** `invalid-input` (`""`) and
  `malformed-request` (`"!!!"`) assert early rejection (`missing_input` /
  `invalid_input`) before any model or tool execution. `dispatch-notes` asserts
  that a fabricated success claim is replaced by `missing_tool_evidence`, with
  no tools, artifacts, or fake `DN-001` success in the reply. `small-talk`
  preserves the exact greeting with no tools/RAG/approval. `payment-query`
  reads a seeded mock payment without approval and asserts the returned record
  matches the backend. `multi-turn-1` and `multi-turn-2` verify real history
  passed to the model, `request_count`, persisted dynamic IDs, and turn-2 tool
  results. `thread-isolation` uses one graph/MemorySaver with two threads,
  pauses payment thread A, completes independent planning thread B, approves A,
  and asserts B's checkpoint/messages remain unchanged and only one payment
  exists.

## Running and Interpreting Results

```bash
python evals/run_evals.py
```

The runner validates YAML before executing any scenario. Validation failures
still write `evals/report.md` (with the validation errors) and exit non-zero.
Otherwise it executes every executable scenario, isolates scenario exceptions,
and always regenerates `evals/report.md`.

Report contents (Evaluation Report v2):

- Execution timestamp (UTC), Python version, and unchanged scenario-suite note.
- Day 14 baseline comparison (`11791ed`: 27/27 passed, 0 failed, 0 blocked,
  692 assertions) against current results.
- Day 15 confirmed findings/fixes and Langfuse architecture/verification.
- Total defined, executed, passed, failed, and blocked counts.
- `pass_rate = passed / executed * 100`, with blocked scenarios excluded from
  the denominator, plus assertion pass counts.
- Per-category and per-scenario results tables with assertion counts.
- Detailed failure reasons, including the exact assertion path/check, expected
  value, actual value, or exception traceback when failures occur.
- Blocked scenario reasons.
- Offline methodology (including forced-off Langfuse isolation) and limitations.

The runner exits `0` when there are no failed executable scenarios (blocked
scenarios alone do not fail the run) and `1` for validation errors or any failed
scenario. The current `evals/report.md` is generated by the runner as
**Evaluation Report v2** and records **27/27 passed (100.00%), 0 failed,
0 blocked** on Python 3.12.10.

## What These Evals Prove

- The real graph integrates deterministic calculation, database/tool execution,
  approval checkpoints and resume behavior, guardrails, calendar persistence,
  RAG retrieval/grounding, redaction, input validation, and conversation memory.
- Forbidden-tool and guardrail paths do not execute protected actions or claim
  success without tool evidence.
- Approvals are bound to pending operation IDs, rejection executes nothing,
  repeated approved resumes are idempotent, and release remains unavailable.
- Offline fixtures are genuinely indexed/retrieved through the local SQLite
  FTS5 path; sensitive fixture content is redacted in stored/retrieved/model
  context; canonical source attribution is enforced.
- Real state and backend side effects match assertions, not just model text.

## What These Evals Do Not Prove

- They do not measure live LLM quality, reasoning, or tool-selection accuracy;
  the model is scripted.
- They do not test real payments, real messaging, external calendar sync, or
  production infrastructure; those backends are local SQLite mocks.
- They do not test network failure modes or hosted API integration (none are
  used).
- They do not validate arbitrary live current-date behavior; calendar tests use
  fixed dates and synthetic/unchanged fixtures.
- RAG redaction covers stored/indexed/retrieved document text and model context
  for the fixture, not arbitrary secrets typed directly by a user.
- Python 3.11 was not available in this environment and is **untested**; only
  the Python version reported in `evals/report.md` was run.
- Fixed-date/unsupported capability gaps (for example, unsupported current-date
  queries or dispatch-note creation) are represented honestly as fixture-based
  or safe-refusal scenarios rather than claimed successful operations.
