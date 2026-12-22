"""Initialize the local SMB-19 SQLite database from the synthetic CSV files.

Run from the repository root:

    python scripts/init_db.py
    python scripts/init_db.py --db path/to/local.db
    python scripts/init_db.py --force

The CSV files are only read; they are never modified. The database is built in
a temporary file and atomically moved into place only after all 20 tables load,
constraints pass and row counts match ``data/generation_manifest.json``.

The target path comes from ``--db``, then the ``SMB19_DB_PATH`` environment
variable, then the repository default ``data/smb19.db``. Existing databases are
not overwritten unless ``--force`` is passed. The generated database is a local
artifact and is git-ignored; lookup/search tools never create it automatically.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.database import (  # noqa: E402
    TABLE_ORDER,
    DatabaseExistsError,
    DatabaseInitializationError,
    initialize_database,
    resolve_db_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the local SMB-19 SQLite database from the 20 synthetic CSV "
            "tables without modifying the CSVs."
        )
    )
    parser.add_argument(
        "--db",
        metavar="PATH",
        default=None,
        help=(
            "Target SQLite database path. Defaults to SMB19_DB_PATH when set, "
            "otherwise data/smb19.db."
        ),
    )
    parser.add_argument(
        "--data-dir",
        metavar="DIR",
        default=None,
        help="Directory containing the 20 synthetic CSV files (default: data/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild and replace the target database if it already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        target = resolve_db_path(args.db)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        counts = initialize_database(
            target,
            data_dir=args.data_dir,
            overwrite=args.force,
        )
    except DatabaseExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (DatabaseInitializationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Initialized SMB-19 SQLite database: {target}")
    print(f"Loaded {len(counts)} tables and {sum(counts.values())} rows.")
    for table in TABLE_ORDER:
        print(f"  {table}: {counts[table]}")
    print("The CSV source files were not modified. Database is ready for read-only tools.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
