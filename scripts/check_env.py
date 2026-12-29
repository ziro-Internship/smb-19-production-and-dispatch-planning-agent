"""Day 1 environment check for the SMB-19 project.

Run from the repository root with the virtual environment active:

    python scripts/check_env.py

It verifies the Python version, the virtual environment, required files,
required packages, and that .env.example contains no real secret values.
It never reads or prints .env.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 11)

REQUIRED_FILES = [
    "README.md",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "app/__init__.py",
    "app/graph.py",
    "app/api.py",
    "tests/conftest.py",
    "scripts/check_env.py",
]

PACKAGES = [
    ("langchain", "langchain"),
    ("langchain-core", "langchain_core"),
    ("langgraph", "langgraph"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("python-dotenv", "dotenv"),
    ("PyYAML", "yaml"),
    ("pytest", "pytest"),
    ("httpx", "httpx"),
    ("Faker", "faker"),
    ("langfuse", "langfuse"),
]

failures: list[str] = []
warnings: list[str] = []


def ok(message: str) -> None:
    print(f"[PASS] {message}")


def fail(message: str) -> None:
    failures.append(message)
    print(f"[FAIL] {message}")


def warn(message: str) -> None:
    warnings.append(message)
    print(f"[WARN] {message}")


def check_python() -> None:
    if sys.version_info >= MIN_PYTHON:
        ok(f"Python {sys.version.split()[0]} (requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
    else:
        fail(f"Python {sys.version.split()[0]} is too old; install Python 3.11+")
    print(f"       interpreter: {sys.executable}")


def check_venv() -> None:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        ok(f"virtual environment active: {sys.prefix}")
    else:
        fail("no virtual environment active; run .venv\\Scripts\\Activate.ps1 first")


def check_files() -> None:
    for rel in REQUIRED_FILES:
        path = ROOT / rel
        if path.is_file() and path.stat().st_size > 0:
            ok(f"file present: {rel}")
        else:
            fail(f"missing or empty file: {rel}")


def check_packages() -> None:
    for dist_name, module_name in PACKAGES:
        try:
            __import__(module_name)
            version = md.version(dist_name)
            ok(f"import {module_name:<16} ({dist_name} {version})")
        except Exception as exc:  # pragma: no cover - reported to the user
            fail(f"cannot import {module_name} ({dist_name}): {exc}")


def check_env_example() -> None:
    path = ROOT / ".env.example"
    if not path.is_file():
        fail(".env.example is missing")
        return

    secret_keys: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.upper().endswith(("_KEY", "_SECRET", "_TOKEN", "_PASSWORD")):
            secret_keys.append(key)
            if value.strip():
                fail(f".env.example contains a non-empty secret placeholder: {key}")
    if secret_keys and not any("non-empty secret" in f for f in failures):
        ok(f".env.example has empty placeholders for: {', '.join(secret_keys)}")
    if (ROOT / ".env").exists():
        ok(".env exists locally (not read, not printed)")
    else:
        warn(".env is not present; offline mode is fine until you choose a model provider")


def check_gitignore() -> None:
    path = ROOT / ".gitignore"
    if not path.is_file():
        fail(".gitignore is missing")
        return
    text = path.read_text(encoding="utf-8")
    lines = {line.strip() for line in text.splitlines()}
    for expected in (".env", ".venv/"):
        if expected in lines:
            ok(f".gitignore covers {expected}")
        else:
            fail(f".gitignore does not cover {expected}")


def check_readme() -> None:
    path = ROOT / "README.md"
    if not path.is_file():
        fail("README.md is missing")
        return
    text = path.read_text(encoding="utf-8")
    if "SMB-19" not in text:
        fail("README.md does not mention SMB-19")
    elif len(text) < 1500:
        fail("README.md is unexpectedly short")
    else:
        ok(f"README.md is readable ({len(text):,} characters) and mentions SMB-19")


def main() -> int:
    print("SMB-19 Day 1 environment check")
    print(f"repository: {ROOT}")
    print("-" * 60)
    check_python()
    check_venv()
    check_files()
    check_packages()
    check_env_example()
    check_gitignore()
    check_readme()
    print("-" * 60)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} problem(s), {len(warnings)} warning(s))")
        return 1
    print(f"RESULT: PASS ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
