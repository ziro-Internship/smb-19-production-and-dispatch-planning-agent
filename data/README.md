# Data

Only **synthetic** (fake) data goes here, made by `scripts/generate_data.py`. Never commit real names, phone numbers or customer records.

## Day 4 SMB-19 dataset

- 20 UTF-8 CSV files, one per table in [`DATA_SCHEMA.md`](../DATA_SCHEMA.md) — 448 rows total.
- `generation_manifest.json` — seed, locale, field sources, LLM/fallback status, currency convention and record counts.
- Regenerate offline: `python scripts/generate_data.py`
- Validate independently: `python scripts/validate_data.py`
- Full description, limitations and agent usage: [`DATA_CARD.md`](../DATA_CARD.md)

`sample.json` is the original template demo asset and is **not** part of the SMB-19 dataset. Do not edit generated CSV files by hand; change the generator and rerun it.

## Day 10 sample documents (local RAG)

`data/documents/` contains four small **fictional** sample documents for offline RAG demonstrations and tests. Each file states that it is a synthetic sample:

- `cnc_safety_sop.md` — CNC PPE, lockout/tagout and housekeeping rules.
- `dispatch_packing_policy.md` — moisture-barrier packing, labelling and carton limits.
- `quality_inspection_checklist.csv` — inspection stages, acceptance criteria and responsible roles.
- `maintenance_procedure.txt` — conveyor inspection, spindle warm-up and coolant checks.

These files are inert reference text only: the Day 10 ingestion code extracts text locally, redacts credential-like strings as a safety net (for example `api_key: ...` becomes `[REDACTED]`), chunks it with metadata and stores it in the generated SQLite FTS5 keyword index (default `data/rag_index.db`, git-ignored via `*.db`). Nothing is executed and nothing is sent externally. Retrieval is keyword/FTS5 (with an escaped `LIKE` fallback), **not** embeddings or semantic search. Keep real company documents, personal data or credentials out of `data/documents/` — the sample files are synthetic placeholders only, not real operating procedures.
