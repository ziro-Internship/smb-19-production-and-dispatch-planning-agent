# Data

Only **synthetic** (fake) data goes here, made by `scripts/generate_data.py`. Never commit real names, phone numbers or customer records.

## Day 4 SMB-19 dataset

- 20 UTF-8 CSV files, one per table in [`DATA_SCHEMA.md`](../DATA_SCHEMA.md) — 448 rows total.
- `generation_manifest.json` — seed, locale, field sources, LLM/fallback status, currency convention and record counts.
- Regenerate offline: `python scripts/generate_data.py`
- Validate independently: `python scripts/validate_data.py`
- Full description, limitations and agent usage: [`DATA_CARD.md`](../DATA_CARD.md)

`sample.json` is the original template demo asset and is **not** part of the SMB-19 dataset. Do not edit generated CSV files by hand; change the generator and rerun it.
