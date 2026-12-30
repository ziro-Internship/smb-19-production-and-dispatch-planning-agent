"""Day 16 Docker deployment configuration tests.

These tests validate the deployment files statically (and exercise the
container entrypoint script directly) so regressions in the image/Compose
configuration are caught by the normal offline test suite. They do not require
a Docker daemon.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE_FILE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"
ENTRYPOINT = ROOT / "scripts" / "docker_entrypoint.py"


def _instructions(text: str) -> list[str]:
    instructions: list[str] = []
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if current:
            current = f"{current} {line}"
        else:
            current = line
        if current.endswith("\\"):
            current = current[:-1].rstrip()
            continue
        instructions.append(current)
        current = ""
    if current:
        instructions.append(current)
    return instructions


def _dockerignore_patterns() -> list[str]:
    patterns: list[str] = []
    for raw_line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def test_required_deployment_files_exist():
    for path in (DOCKERFILE, COMPOSE_FILE, DOCKERIGNORE, ENTRYPOINT):
        assert path.is_file(), f"missing {path.name}"
        assert path.stat().st_size > 0, f"empty {path.name}"


def test_dockerfile_is_production_hardened():
    text = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _instructions(text)

    assert instructions[0].startswith(
        "FROM python:3.12.10-slim-bookworm"
    ), "base image should be the pinned stable Python 3.12 slim image"
    assert "WORKDIR /app" in instructions
    assert "COPY . ." not in instructions, "avoid copying the whole build context"
    assert "COPY .env" not in text and ".env " not in text.replace(".env.example", "")

    # Dependencies are installed from requirements.txt before app code is copied.
    pip_index = next(
        index
        for index, line in enumerate(instructions)
        if line.startswith("RUN pip install --no-cache-dir --requirement requirements.txt")
    )
    copy_requirements_index = instructions.index("COPY requirements.txt ./")
    copy_app_index = next(
        index for index, line in enumerate(instructions) if line.startswith("COPY --chown=appuser:appuser app ./app")
    )
    assert copy_requirements_index < pip_index < copy_app_index

    # Non-root runtime user.
    assert any(line.startswith("RUN groupadd") and "appuser" in line for line in instructions)
    assert any("useradd" in line and "appuser" in line for line in instructions)
    assert "USER appuser" in instructions
    assert not any(line.strip() == "USER root" for line in instructions)

    # Correct entry point, port, health check and graceful shutdown.
    assert "EXPOSE 8000" in instructions
    assert (
        'CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]'
        in instructions
    )
    assert 'ENTRYPOINT ["python", "/app/scripts/docker_entrypoint.py"]' in instructions
    assert "STOPSIGNAL SIGTERM" in instructions
    health_line = next(line for line in instructions if line.startswith("HEALTHCHECK"))
    assert "/health" in health_line and "127.0.0.1:8000" in health_line


def test_dockerignore_excludes_secrets_caches_and_local_state():
    patterns = set(_dockerignore_patterns())

    for required in (
        ".git",
        ".venv",
        "venv",
        "**/__pycache__",
        ".pytest_cache",
        ".env",
        ".env.*",
        "**/*.db",
        "**/*.sqlite",
        "**/*.sqlite3",
        "tests",
        "evals",
    ):
        assert required in patterns, f".dockerignore should exclude {required}"

    # Runtime resources must stay in the build context.
    for protected in (
        "app",
        "data",
        "data/documents",
        "data/**/*.csv",
        "**/*.csv",
        "**/*.md",
        "scripts",
        "requirements.txt",
        "*.csv",
    ):
        assert protected not in patterns, f".dockerignore must not exclude {protected}"

    documents_dir = ROOT / "data" / "documents"
    assert documents_dir.is_dir()
    assert any(documents_dir.iterdir()), "RAG source documents must exist"
    assert (ROOT / "data" / "generation_manifest.json").is_file()


def test_compose_config_has_persistence_healthcheck_and_safe_env_loading():
    compose = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    assert isinstance(compose, dict)
    assert "services" in compose and "agent" in compose["services"]

    service = compose["services"]["agent"]
    assert service["build"]["context"] == "."
    assert service["build"]["dockerfile"] == "Dockerfile"
    assert "${SMB19_HOST_PORT:-8000}:8000" in service["ports"]
    assert service["restart"] == "unless-stopped"
    assert service["init"] is True
    assert service.get("stop_grace_period") == "30s"

    # .env is optional at runtime, and no credentials are embedded in YAML.
    env_file = service["env_file"]
    assert isinstance(env_file, list) and len(env_file) == 1
    assert env_file[0]["path"] == ".env"
    assert env_file[0]["required"] is False
    raw_compose = COMPOSE_FILE.read_text(encoding="utf-8")
    for forbidden in ("API_KEY=", "SECRET", "PASSWORD", "sk-", "privileged: true", "docker.sock"):
        assert forbidden not in raw_compose

    # Named volume mounted at /app/data, declared at the top level.
    assert "smb19_data:/app/data" in service["volumes"]
    assert "smb19_data" in compose["volumes"]

    # All persistence paths live inside the mounted volume.
    environment = service["environment"]
    assert environment["SMB19_DB_PATH"] == "/app/data/smb19.db"
    assert environment["SMB19_TOOLS_DB_PATH"] == "/app/data/smb19_tools.db"
    assert environment["SMB19_RAG_DB_PATH"] == "/app/data/rag_index.db"
    assert environment["SMB19_DOCUMENTS_DIR"] == "/app/data/documents"

    # Health check calls the real /health endpoint.
    healthcheck = service["healthcheck"]
    assert healthcheck["test"][0] == "CMD"
    healthcheck_cmd = " ".join(str(part) for part in healthcheck["test"])
    assert "127.0.0.1:8000/health" in healthcheck_cmd
    assert healthcheck["interval"] and healthcheck["timeout"] and healthcheck["retries"]


def test_docker_entrypoint_creates_database_only_when_missing(tmp_path):
    db_path = tmp_path / "smb19.db"
    assert not db_path.exists()

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LANGFUSE_") and key != "SMB19_DB_PATH"
    }
    env["SMB19_DB_PATH"] = str(db_path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os\nprint(os.environ['SMB19_DB_PATH'])\nprint('command-ran')\n",
        encoding="utf-8",
    )
    command = [sys.executable, str(ENTRYPOINT), sys.executable, str(probe)]

    first = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert first.returncode == 0, first.stderr
    assert "Initializing SMB-19 manufacturing database" in first.stdout
    assert "command-ran" in first.stdout
    assert db_path.is_file()

    with sqlite3.connect(db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        products = connection.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    assert len(tables) == 20
    assert products > 0

    digest_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    second = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert second.returncode == 0, second.stderr
    assert "Initializing SMB-19 manufacturing database" not in second.stdout
    assert "command-ran" in second.stdout
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == digest_before


def test_docker_entrypoint_fails_clearly_when_command_missing(tmp_path):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LANGFUSE_") and key != "SMB19_DB_PATH"
    }
    env["SMB19_DB_PATH"] = str(tmp_path / "smb19.db")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(ENTRYPOINT), "__smb19_missing_command__"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0
    assert (tmp_path / "smb19.db").is_file()
