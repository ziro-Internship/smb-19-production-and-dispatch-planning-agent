# syntax=docker/dockerfile:1.7
# SMB-19 Production & Dispatch Planning Agent - Day 16 deployment image.
#
# Build: docker build -t smb19-agent:local .
# Run:   docker run --rm -p 8000:8000 -v smb19_agent_data:/app/data smb19-agent:local
#
# The image runs as an unprivileged user, serves the existing FastAPI app
# (app.api:app) with Uvicorn, and stores all runtime state under /app/data
# (manufacturing DB, mock tools DB, RAG index and source documents).

FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SMB19_DB_PATH=/app/data/smb19.db \
    SMB19_TOOLS_DB_PATH=/app/data/smb19_tools.db \
    SMB19_RAG_DB_PATH=/app/data/rag_index.db \
    SMB19_DOCUMENTS_DIR=/app/data/documents

WORKDIR /app

# Install dependencies first so this layer is reused when application code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir --requirement requirements.txt

# Fixed-UID unprivileged runtime account for predictable volume ownership.
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin appuser

# Copy only runtime code, data fixtures/documents and helper scripts.
# The build context is filtered by .dockerignore (no .env, Git, venvs, caches or local DBs).
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser scripts/init_db.py scripts/docker_entrypoint.py ./scripts/

# /app/data is writable by appuser so the entrypoint can build the initial
# manufacturing DB and the app can persist SQLite state, RAG index and documents.
RUN mkdir -p /app/data \
    && chown -R appuser:appuser /app

# UID/GID 10001 are defined above; the name is kept for readability in `docker exec`.
# hadolint ignore=DL3066
USER appuser

EXPOSE 8000
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if response.status == 200 else 1)"]

# Uvicorn handles SIGTERM and shuts down gracefully; exec-form CMD keeps it as PID 1.
STOPSIGNAL SIGTERM

ENTRYPOINT ["python", "/app/scripts/docker_entrypoint.py"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
