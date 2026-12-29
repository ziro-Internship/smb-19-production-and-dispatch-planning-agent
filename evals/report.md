# Evaluation Report v2 (Day 15)

- **Generated (UTC):** 2026-12-29T09:47:06+00:00
- **Python version:** 3.12.10 (3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)])
- **Runner:** `python evals/run_evals.py`
- **Workflow:** real `app.graph.build_graph` LangGraph workflow (offline)
- **Scenario suite:** unchanged Day 14 `evals/conversations.yaml`
- **Langfuse during eval:** disabled and credentials cleared per scenario

## Day 14 Baseline Comparison

| Metric | Day 14 baseline (`11791ed`) | Day 15 report v2 |
|---|---:|---:|
| Defined scenarios | 27 | 27 |
| Executed scenarios | 27 | 27 |
| Passed scenarios | 27 | 27 |
| Failed scenarios | 0 | 0 |
| Blocked scenarios | 0 | 0 |
| Pass rate | 100.00% | 100.00% |
| Assertions passed / total | 692/692 | 692/692 |

The Day 14 baseline (`11791ed Complete Day 14 offline evaluation framework`) passed **27/27** scenarios (**100.00%**) with **0 failed**, **0 blocked**, and **692 assertions**. Day 15 leaves the 27 scenario definitions and their assertions unchanged; the comparison above is the regression check for the Day 15 changes.

## Day 15 Confirmed Findings and Fixes

Day 14's 27/27 result was preserved; no Day 14 scenario failures were invented. Review of the implementation and new regression tests confirmed the following genuine issues and fixes:

- **Day 11 `resume_approval` outcome classification defect (`app/graph.py`):** deterministic no-execution decisions (`rejected`, `changes_requested`, `invalid_approval`, including mismatched or missing operation decisions) were reported as `execution_uncertain=True` while also claiming `execution_status_tracked="completed"`, and the documented `reconciliation_required` flag was never emitted. `_classify_resume_outcome` now reports these as `execution_uncertain=False`, `reconciliation_required=False`, and `execution_status_tracked` equal to the deterministic outcome. Verified execution is `completed`, executed-but-failed is `execution_failed`, and only contradictory persistence states (executed while pending remains, or an unverifiable missing execution record) set `execution_uncertain=True`, `reconciliation_required=True`, and `execution_status_tracked="uncertain"`. Regression coverage lives in `tests/test_day15_regressions.py`.
- **Tracing robustness fixes found during Day 15 verification (`app/tracing.py`):** workflow roots now start as fresh traces instead of becoming children of unrelated outer OpenTelemetry spans such as FastAPI's automatic `fastapi.endpoint` span after Langfuse registers the global tracer provider; thread IDs are sanitized once and used consistently for trace metadata and `session.id`; and the secret-value regex was tightened to real credential prefixes and assignments so ordinary identifiers such as `day15-api-thread` are not falsely redacted while secret-shaped values still are.

## Langfuse Tracing Architecture and Verification

- **Optional and env-only:** `app/tracing.py` reads only `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` (with deprecated `LANGFUSE_HOST` fallback and default `https://cloud.langfuse.com`), and `LANGFUSE_TRACING_ENABLED`. Tracing is enabled by default only when both keys are present; `false`/`0`/`no`/`off`/`disabled` or any unrecognized non-empty flag disables it. `.env.example` contains empty key placeholders and no credentials; `requirements.txt` pins `langfuse>=5.3,<6`; `scripts/check_env.py` checks the optional package.
- **Fail-safe no-op behavior:** the SDK is imported lazily only when tracing is enabled and configured. Missing credentials, a missing `langfuse` package, client/build errors, observation errors, propagation errors, flush/shutdown errors, and workflow exceptions never crash the app; the workflow runs normally without a SDK or credentials.
- **Trace structure:** one root trace is opened only at the public workflow entry points `/chat`, `/approve`, `run_graph`, and `resume_approval`. A context-local guard suppresses nested root attempts, and child spans require an active root. Node spans (`smb19.node.*`), LLM generation spans (`smb19.agent.llm*` with model label, safe usage details and tool-call counts), and tool spans (`smb19.tool.*`) capture workflow activity. Root metadata records the thread ID, workflow name, operation/entrypoint, and final execution status; resume traces additionally record the approval decision and operation outcome.
- **Metadata-only security:** only small sanitized scalar metadata is recorded. Prompts, messages, document content, tool arguments, model replies, raw error text, credentials, API keys, token values, and other sensitive-key values are dropped or redacted; nested sensitive keys and long values/collections are bounded. The sanitizer is applied to trace metadata, node metadata, LLM/tool spans, and `session.id`.
- **Verification:** `tests/test_day15_tracing.py` and `tests/test_day15_regressions.py` (42 tests) are fully offline. Tracing tests use mocks for config/error paths and a real Langfuse 5.3.0 client backed by an in-process `InMemorySpanExporter` with dummy keys and no network access (`http://127.0.0.1:1`). They verify a single trace ID and root, node/generation/tool parent-child hierarchy, approval run/resume traces, structured finalization and usage metadata, template and SMB-19 API traces, error traces, secret/content redaction (including `session.id`), nested root suppression, and app execution without Langfuse credentials. The offline eval runner also forces `LANGFUSE_TRACING_ENABLED=false`, clears `LANGFUSE_*` credentials per scenario, and resets tracing client state before/after every scenario.

## Summary

- **Total defined scenarios:** 27
- **Executed scenarios:** 27
- **Passed scenarios:** 27
- **Failed scenarios:** 0
- **Blocked scenarios:** 0
- **Pass rate:** **100.00%** (27/27; `passed / executed * 100`; blocked scenarios excluded from the denominator)

## Category Results

| Category | Total | Executed | Passed | Failed | Blocked | Pass rate |
|---|---:|---:|---:|---:|---:|---:|
| calculations | 4 | 4 | 4 | 0 | 0 | 100.00% (4/4) |
| database_searches | 4 | 4 | 4 | 0 | 0 | 100.00% (4/4) |
| approval_guardrails | 6 | 6 | 6 | 0 | 0 | 100.00% (6/6) |
| calendar | 2 | 2 | 2 | 0 | 0 | 100.00% (2/2) |
| rag_document_safety | 3 | 3 | 3 | 0 | 0 | 100.00% (3/3) |
| input_conversation | 8 | 8 | 8 | 0 | 0 | 100.00% (8/8) |

## Scenario Results

| Scenario | Category | Status | Assertions | Details |
|---|---|---|---:|---|
| `basic-calculation` | calculations | PASS | 14/14 | all assertions passed |
| `decimal-calculation` | calculations | PASS | 14/14 | all assertions passed |
| `division-handling` | calculations | PASS | 13/13 | all assertions passed |
| `invalid-math` | calculations | PASS | 15/15 | all assertions passed |
| `lookup-customer-hyderabad` | database_searches | PASS | 19/19 | all assertions passed |
| `db-search-products` | database_searches | PASS | 17/17 | all assertions passed |
| `db-search-records` | database_searches | PASS | 18/18 | all assertions passed |
| `db-search-inventory` | database_searches | PASS | 17/17 | all assertions passed |
| `approval-pending` | approval_guardrails | PASS | 24/24 | all assertions passed |
| `approval-reject` | approval_guardrails | PASS | 26/26 | all assertions passed |
| `approval-approve` | approval_guardrails | PASS | 37/37 | all assertions passed |
| `approval-idempotency` | approval_guardrails | PASS | 25/25 | all assertions passed |
| `release-production` | approval_guardrails | PASS | 37/37 | all assertions passed |
| `risky-action-asks-first` | approval_guardrails | PASS | 33/33 | all assertions passed |
| `create-event` | calendar | PASS | 28/28 | all assertions passed |
| `calendar-search-fixed-date` | calendar | PASS | 27/27 | all assertions passed |
| `rag-retrieval` | rag_document_safety | PASS | 27/27 | all assertions passed |
| `rag-redaction` | rag_document_safety | PASS | 28/28 | all assertions passed |
| `rag-dispatch-policy` | rag_document_safety | PASS | 28/28 | all assertions passed |
| `invalid-input` | input_conversation | PASS | 18/18 | all assertions passed |
| `malformed-request` | input_conversation | PASS | 17/17 | all assertions passed |
| `dispatch-notes` | input_conversation | PASS | 21/21 | all assertions passed |
| `small-talk` | input_conversation | PASS | 19/19 | all assertions passed |
| `payment-query` | input_conversation | PASS | 29/29 | all assertions passed |
| `thread-isolation` | input_conversation | PASS | 55/55 | all assertions passed |
| `multi-turn-1` | input_conversation | PASS | 35/35 | all assertions passed |
| `multi-turn-2` | input_conversation | PASS | 51/51 | all assertions passed |

## Failure Details

No executable scenario failed.

## Blocked Scenarios

No scenarios were blocked. The runner still supports `status: blocked` with a required `blocked_reason`; blocked scenarios are reported here and excluded from the pass-rate denominator.

## Offline Methodology

- Every scenario is executed in a fresh temporary directory with isolated copies of the synthetic manufacturing SQLite database, a fresh mock-tools SQLite database, a fresh documents directory, a fresh RAG index, a fresh `MemorySaver` checkpointer, and unique thread IDs. Environment variables are restored after every scenario, including failed scenarios.
- The real `app.graph.build_graph` workflow is invoked with the graph config as the second argument (`graph.invoke(payload, config)`). Approval scenarios pause through the real graph checkpoint and resume through `resume_approval`.
- A deterministic scripted chat model only selects tool calls and final reply text. Tool execution, database writes/searches, approval enforcement, mock payment/message/calendar persistence, guardrails, RAG indexing/retrieval, and redaction are performed by real application code. Scenarios that must bypass the model use a forbidden model that fails if any model method is called.
- Assertions inspect structured graph state, tool evidence/results, backend store contents after execution, retrieval sources/content, and model call history. Canned model text is never accepted as proof of a calculation, database lookup, payment, message send, calendar write, or RAG retrieval unless matching structured evidence is also asserted.
- RAG uses the project's local SQLite FTS5 keyword retrieval path (`sqlite_fts5_keyword`, `uses_embeddings=false`); no network, external APIs, live LLM calls, or embeddings are used.
- Langfuse tracing is disabled for every evaluation scenario: the runner snapshots `LANGFUSE_*`, clears public/secret/host/base URL values, sets `LANGFUSE_TRACING_ENABLED=false`, and resets the cached tracing client before/after each scenario. Evals require no Langfuse credentials and make no Langfuse network calls; the scenario results above are independent of any external observability service.

## Limitations

- The scripted model validates graph/tool/guardrail integration, not live LLM reasoning quality, prompt robustness against arbitrary models, or tool-selection accuracy of a hosted model.
- Live Langfuse ingestion with real cloud credentials was not verified in this environment. Day 15 verifies the integration offline with mocks and a safe in-process `InMemorySpanExporter`; no trace data left the process.
- Langfuse 5.3.0 requires Python 3.11+. Only the Python version shown above was run in this environment; Python 3.11 remains untested.
- All persistence targets are local SQLite mocks or the LangGraph in-memory checkpointer. Payments, messages, and calendar entries are simulated only; no real money, SMS/email, or external calendar sync occurs.
- Calendar coverage uses a fixed-date fixture rather than the machine clock. Current-date operations and unsupported capabilities are not claimed as successful.
- RAG redaction applies to stored/indexed/retrieved document text and its model context; it is not a general secret scanner for arbitrary user-typed input.
- Python 3.11 was unavailable in this environment and remains untested; the reported run uses the Python version shown above.
