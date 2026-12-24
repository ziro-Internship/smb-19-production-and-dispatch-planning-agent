"""Day 1 checks: the repository and development environment are ready."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_python_version_is_supported():
    assert sys.version_info >= (3, 11), f"Python 3.11+ required, got {sys.version}"


def test_core_dependencies_import():
    for module in (
        "langchain",
        "langchain_core",
        "langgraph",
        "fastapi",
        "uvicorn",
        "pydantic",
        "dotenv",
        "yaml",
        "pytest",
        "httpx",
        "faker",
    ):
        importlib.import_module(module)


def test_required_files_exist():
    for rel in (
        "README.md",
        "requirements.txt",
        ".env.example",
        ".gitignore",
        "app/__init__.py",
        "app/graph.py",
        "app/api.py",
        "scripts/check_env.py",
    ):
        path = ROOT / rel
        assert path.is_file(), f"missing {rel}"
        assert path.stat().st_size > 0, f"empty {rel}"


def test_readme_documents_smb19():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "SMB-19" in text
    assert "under development" in text.lower()


def test_env_example_has_no_real_secrets():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().upper().endswith(("_KEY", "_SECRET", "_TOKEN", "_PASSWORD")):
            assert not value.strip(), f"{key} must be empty in .env.example"


def test_gitignore_covers_secrets_and_venv():
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines
    assert ".env.*" in lines
    assert ".venv/" in lines
