# Evaluation Fixtures

These files are synthetic inputs for the offline Day 14 evaluation suite. They are
copied into per-scenario temporary directories by `evals/run_evals.py`; the runner
never edits production data or production documents.

- `documents/vendor_onboarding_policy.md` — synthetic RAG fixture stating that new
  vendors must sign a quality agreement before onboarding.
- `documents/credential_redaction_test.md` — synthetic RAG fixture containing a
  fake credential that must be redacted before storage, retrieval, or display.
- `calendar_events.yaml` — fixed-date calendar events seeded into a temporary
  local mock-tools SQLite database for deterministic calendar searches.
