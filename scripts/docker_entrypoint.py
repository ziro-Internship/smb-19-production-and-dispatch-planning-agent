"""Container entrypoint for the SMB-19 Production & Dispatch Planning Agent.

On container start, make sure the read-only manufacturing SQLite database
exists in the configured data directory. It is built deterministically from
the synthetic CSV fixtures copied into the image using the same initializer as
``python scripts/init_db.py``. Existing databases are never overwritten, so
data in the persistent ``/app/data`` volume survives container restarts.

The requested command is then started with ``os.execvp`` so signals such as
SIGTERM are delivered directly to Uvicorn and shutdown stays graceful.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_COMMAND = [
    "uvicorn",
    "app.api:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
]


def ensure_manufacturing_database() -> Path:
    """Create ``data/smb19.db`` (or ``SMB19_DB_PATH``) if it does not exist yet."""
    from app.database import initialize_database, resolve_db_path

    db_path = resolve_db_path(None)
    if not db_path.exists():
        print(
            f"Initializing SMB-19 manufacturing database at {db_path}",
            flush=True,
        )
        initialize_database(db_path)
    return db_path


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv) or list(DEFAULT_COMMAND)
    ensure_manufacturing_database()
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
