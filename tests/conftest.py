import sys
from pathlib import Path

import pytest

# Make "import app" work when running pytest from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_LANGFUSE_ENV_VARS = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
    "LANGFUSE_TRACING_ENABLED",
)


@pytest.fixture(autouse=True)
def _isolate_langfuse_tracing(monkeypatch):
    """Keep every test offline: clear Langfuse env and reset tracing state."""
    from app import tracing

    for name in _LANGFUSE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    tracing.reset_tracing()
    try:
        yield
    finally:
        tracing.shutdown_tracing()
        tracing.reset_tracing()
