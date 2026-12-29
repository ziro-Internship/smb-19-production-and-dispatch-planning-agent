"""Optional Langfuse tracing for the SMB-19 agent (Day 15).

Tracing is configured exclusively through environment variables:

- ``LANGFUSE_PUBLIC_KEY``
- ``LANGFUSE_SECRET_KEY``
- ``LANGFUSE_BASE_URL`` (or the deprecated ``LANGFUSE_HOST`` fallback)
- ``LANGFUSE_TRACING_ENABLED`` (``true``/``false``; enabled by default when
  both keys are present)

The integration is intentionally fail-safe and optional:

- when credentials or the ``langfuse`` SDK are missing, every helper is a
  no-op and the application runs normally;
- any Langfuse/SDK error is swallowed so tracing never crashes the workflow;
- a context-local guard allows only one root trace per workflow run. Root
  traces are opened only by public entry points (``/chat``, ``/approve``,
  ``run_graph`` and ``resume_approval``); nested root attempts are ignored and
  child spans are emitted only while a root trace is active;
- only metadata is recorded. Prompts, messages, document content, tool
  arguments, credentials, API keys and raw error text are never sent.
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

LANGFUSE_PUBLIC_KEY_ENV = "LANGFUSE_PUBLIC_KEY"
LANGFUSE_SECRET_KEY_ENV = "LANGFUSE_SECRET_KEY"
LANGFUSE_BASE_URL_ENV = "LANGFUSE_BASE_URL"
LANGFUSE_HOST_ENV = "LANGFUSE_HOST"
LANGFUSE_TRACING_ENABLED_ENV = "LANGFUSE_TRACING_ENABLED"
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"

_TRACE_ACTIVE: ContextVar[bool] = ContextVar("smb19_trace_active", default=False)
_CLIENT_LOCK = threading.Lock()
_CLIENT: Any | None = None
_CLIENT_SIGNATURE: tuple[str, str, str] | None = None

_TRUTHY = frozenset({"1", "true", "yes", "on", "enabled"})
_FALSY = frozenset({"0", "false", "no", "off", "disabled"})

_SENSITIVE_KEY_PARTS = (
    "secret",
    "password",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "prompt",
    "message",
    "content",
    "argument",
    "args",
    "document",
    "user_request",
    "request_text",
    "reply",
    "tool_input",
    "tool_output",
)
_SECRET_VALUE_RE = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghu|ghs|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{6,}"
    r"|\bBearer\s+\S+"
    r"|\bAKIA[0-9A-Z]{12,}"
    r"|\b(?:api[_-]?key|access[_-]?token|secret|password|passwd)\s*[=:]\s*\S+",
    re.IGNORECASE,
)
_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_MAX_METADATA_STRING = 200


# ---------------------------------------------------------------------------
# Configuration and client lifecycle
# ---------------------------------------------------------------------------


def _resolve_config() -> dict[str, str] | None:
    """Read Langfuse configuration from environment variables only.

    Returns ``None`` when tracing is disabled or credentials are incomplete.
    """
    raw_enabled = os.getenv(LANGFUSE_TRACING_ENABLED_ENV)
    if raw_enabled is not None:
        normalized = raw_enabled.strip().lower()
        if normalized in _FALSY:
            return None
        if normalized and normalized not in _TRUTHY:
            return None
    public_key = (os.getenv(LANGFUSE_PUBLIC_KEY_ENV) or "").strip()
    secret_key = (os.getenv(LANGFUSE_SECRET_KEY_ENV) or "").strip()
    if not public_key or not secret_key:
        return None
    base_url = (
        (os.getenv(LANGFUSE_BASE_URL_ENV) or "").strip()
        or (os.getenv(LANGFUSE_HOST_ENV) or "").strip()
        or DEFAULT_LANGFUSE_BASE_URL
    )
    return {
        "public_key": public_key,
        "secret_key": secret_key,
        "base_url": base_url,
    }


def _import_langfuse() -> Any:
    """Import the optional SDK lazily so missing packages never break import."""
    import langfuse  # type: ignore[import-not-found]

    return langfuse


def _build_client(config: Mapping[str, str]) -> Any:
    langfuse_module = _import_langfuse()
    return langfuse_module.Langfuse(
        public_key=config["public_key"],
        secret_key=config["secret_key"],
        base_url=config["base_url"],
        tracing_enabled=True,
    )


def _propagate_attributes(**kwargs: Any) -> Any:
    return _import_langfuse().propagate_attributes(**kwargs)


def _get_client() -> Any | None:
    """Return a cached Langfuse client, or ``None`` when tracing is off."""
    config = _resolve_config()
    if config is None:
        return None
    signature = (config["public_key"], config["secret_key"], config["base_url"])
    global _CLIENT, _CLIENT_SIGNATURE
    with _CLIENT_LOCK:
        if _CLIENT is not None and _CLIENT_SIGNATURE == signature:
            return _CLIENT
        try:
            client = _build_client(config)
        except Exception as exc:  # optional dependency / configuration failure
            logger.debug("Langfuse tracing unavailable: %s", type(exc).__name__)
            _CLIENT = None
            _CLIENT_SIGNATURE = None
            return None
        if client is None:
            _CLIENT = None
            _CLIENT_SIGNATURE = None
            return None
        _CLIENT = client
        _CLIENT_SIGNATURE = signature
        return client


def reset_tracing() -> None:
    """Clear the cached client (used by tests and offline eval isolation)."""
    global _CLIENT, _CLIENT_SIGNATURE
    with _CLIENT_LOCK:
        _CLIENT = None
        _CLIENT_SIGNATURE = None
    _TRACE_ACTIVE.set(False)


def flush_tracing() -> bool:
    """Flush pending traces if a Langfuse client exists; never raises."""
    with _CLIENT_LOCK:
        client = _CLIENT
    if client is None:
        return False
    try:
        client.flush()
    except Exception as exc:
        logger.debug("Langfuse flush failed safely: %s", type(exc).__name__)
        return False
    return True


def shutdown_tracing() -> None:
    """Shut down the cached Langfuse client if one exists; never raises."""
    global _CLIENT, _CLIENT_SIGNATURE
    with _CLIENT_LOCK:
        client = _CLIENT
        _CLIENT = None
        _CLIENT_SIGNATURE = None
    if client is None:
        return
    try:
        client.shutdown()
    except Exception as exc:
        logger.debug("Langfuse shutdown failed safely: %s", type(exc).__name__)


# ---------------------------------------------------------------------------
# Sanitisation helpers (metadata-only logging)
# ---------------------------------------------------------------------------


def _sanitize_scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ""
        if _SECRET_VALUE_RE.search(stripped):
            return "[REDACTED]"
        return stripped[:_MAX_METADATA_STRING]
    return None


def sanitize_metadata(metadata: Any, *, _depth: int = 0) -> dict[str, Any]:
    """Keep only small, non-sensitive scalar metadata values.

    Sensitive-looking keys and secret-shaped values are dropped/redacted so
    callers cannot accidentally forward credentials, prompts or content.
    """
    if not isinstance(metadata, Mapping) or _depth > 2:
        return {}
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            continue
        normalized_key = key.strip()
        if not normalized_key or len(normalized_key) > 80:
            continue
        lowered = normalized_key.lower()
        if any(part in lowered for part in _SENSITIVE_KEY_PARTS):
            continue
        if isinstance(value, Mapping):
            nested = sanitize_metadata(value, _depth=_depth + 1)
            if nested:
                clean[normalized_key] = nested
        elif isinstance(value, (list, tuple)):
            items = [
                scalar
                for scalar in (
                    _sanitize_scalar(item) for item in list(value)[:20]
                )
                if scalar is not None
            ]
            if items:
                clean[normalized_key] = items
        else:
            scalar = _sanitize_scalar(value)
            if scalar is not None:
                clean[normalized_key] = scalar
    return clean


def _safe_name(value: Any, *, limit: int = 80) -> str:
    text = value.strip() if isinstance(value, str) else type(value).__name__
    cleaned = _UNSAFE_NAME_RE.sub("_", text)[:limit].strip("_")
    return cleaned or "unknown"


# ---------------------------------------------------------------------------
# Observation handles and context managers
# ---------------------------------------------------------------------------


class _NullHandle:
    active = False

    def update(self, **metadata: Any) -> None:
        return None

    def mark_error(self, status_message: str = "operation_failed", **metadata: Any) -> None:
        return None

    def record_llm_response(self, response: Any) -> None:
        return None


_NULL_HANDLE = _NullHandle()


class _ObservationHandle:
    active = True

    def __init__(self, observation: Any, initial_metadata: Mapping[str, Any] | None = None) -> None:
        self._observation = observation
        self._metadata: dict[str, Any] = dict(sanitize_metadata(initial_metadata or {}))

    @property
    def execution_status(self) -> Any:
        return self._metadata.get("execution_status")

    def update(self, **metadata: Any) -> None:
        cleaned = sanitize_metadata(metadata)
        if not cleaned:
            return None
        self._metadata.update(cleaned)
        try:
            self._observation.update(metadata=cleaned)
        except Exception:
            pass
        return None

    def mark_error(
        self, status_message: str = "operation_failed", **metadata: Any
    ) -> None:
        self.update(**metadata)
        safe_message = _sanitize_scalar(status_message)
        if not isinstance(safe_message, str) or not safe_message:
            safe_message = "operation_failed"
        try:
            self._observation.update(level="ERROR", status_message=safe_message)
        except Exception:
            pass
        return None

    def record_llm_response(self, response: Any) -> None:
        """Record only structural/usage fields from a model response."""
        usage_details: dict[str, int] = {}
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, Mapping):
            for source_key, target_key in (
                ("input_tokens", "input"),
                ("output_tokens", "output"),
                ("total_tokens", "total"),
            ):
                value = usage.get(source_key)
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                ):
                    usage_details[target_key] = value
        metadata: dict[str, Any] = {}
        tool_calls = getattr(response, "tool_calls", None)
        if isinstance(tool_calls, (list, tuple)):
            metadata["tool_call_count"] = len(tool_calls)
        invalid_calls = getattr(response, "invalid_tool_calls", None)
        if isinstance(invalid_calls, (list, tuple)):
            metadata["invalid_tool_call_count"] = len(invalid_calls)
        content = getattr(response, "content", None)
        if content is not None:
            metadata["response_has_content"] = bool(content)
        self.update(**metadata)
        if usage_details:
            try:
                self._observation.update(usage_details=usage_details)
            except Exception:
                pass
        return None


@contextmanager
def _observation(
    name: str,
    as_type: str,
    *,
    model: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[_ObservationHandle | _NullHandle]:
    client = _get_client()
    if client is None:
        yield _NULL_HANDLE
        return
    safe_metadata = sanitize_metadata(metadata or {})
    kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
    if safe_metadata:
        kwargs["metadata"] = safe_metadata
    if model:
        kwargs["model"] = model
    manager = None
    try:
        manager = client.start_as_current_observation(**kwargs)
        observation = manager.__enter__()
    except Exception:
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass
        yield _NULL_HANDLE
        return
    handle = _ObservationHandle(observation, safe_metadata)
    try:
        yield handle
    except BaseException:
        handle.mark_error("operation_exception")
        try:
            manager.__exit__(None, None, None)
        except Exception:
            pass
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            pass
    # The generator ends after the finally-style cleanup above.


@contextmanager
def trace_workflow(
    operation: str,
    *,
    thread_id: str | None,
    workflow_name: str,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[_ObservationHandle | _NullHandle]:
    """Open the single root trace for one workflow invocation.

    If a root trace is already active in this context, this yields a no-op
    handle so nested entry points never create duplicate traces.
    """
    if _TRACE_ACTIVE.get():
        yield _NULL_HANDLE
        return
    client = _get_client()
    if client is None:
        yield _NULL_HANDLE
        return

    operation_name = _safe_name(operation)
    safe_workflow = _safe_name(workflow_name, limit=120)
    trace_name = f"smb19.{operation_name}"
    safe_thread_id: str | None = None
    if isinstance(thread_id, str) and thread_id.strip():
        cleaned_thread_id = _sanitize_scalar(thread_id.strip())
        if isinstance(cleaned_thread_id, str) and cleaned_thread_id:
            safe_thread_id = cleaned_thread_id
    root_metadata: dict[str, Any] = {
        "workflow": safe_workflow,
        "operation": operation_name,
        "execution_status": "in_progress",
    }
    if safe_thread_id is not None:
        root_metadata["thread_id"] = safe_thread_id
    if metadata:
        root_metadata.update(dict(metadata))
    root_metadata = sanitize_metadata(root_metadata)

    attribute_kwargs: dict[str, Any] = {
        "trace_name": trace_name,
        # The final execution status is propagated to trace metadata when the
        # root trace closes, so child spans do not carry a transient status.
        "metadata": {
            key: value
            for key, value in root_metadata.items()
            if key != "execution_status"
        },
        "tags": ["smb19", trace_name],
    }
    if safe_thread_id is not None:
        attribute_kwargs["session_id"] = safe_thread_id

    # Start each workflow root as a fresh trace even when an outer OTel span
    # exists (for example FastAPI's automatic endpoint span once Langfuse has
    # registered the global TracerProvider). Without detaching, the workflow
    # root becomes a child of an unrelated request span and the trace tree is
    # not self-contained.
    outer_context_token: Any = None
    otel_context: Any = None
    try:
        from opentelemetry import context as otel_context_module

        otel_context = otel_context_module
        outer_context_token = otel_context.attach(otel_context.Context())
    except Exception:
        otel_context = None
        outer_context_token = None

    propagate_manager = None
    observation_manager = None
    try:
        propagate_manager = _propagate_attributes(**attribute_kwargs)
        propagate_manager.__enter__()
        observation_manager = client.start_as_current_observation(
            name=f"smb19.workflow.{operation_name}",
            as_type="span",
            metadata=root_metadata,
        )
        observation = observation_manager.__enter__()
    except Exception:
        if observation_manager is not None:
            try:
                observation_manager.__exit__(None, None, None)
            except Exception:
                pass
        if propagate_manager is not None:
            try:
                propagate_manager.__exit__(None, None, None)
            except Exception:
                pass
        if outer_context_token is not None and otel_context is not None:
            try:
                otel_context.detach(outer_context_token)
            except Exception:
                pass
        yield _NULL_HANDLE
        return

    token = _TRACE_ACTIVE.set(True)
    handle = _ObservationHandle(observation, root_metadata)
    try:
        try:
            yield handle
        except BaseException:
            handle.update(execution_status="error")
            handle.mark_error("workflow_exception")
            raise
        else:
            if handle.execution_status == "in_progress":
                handle.update(execution_status="unknown")
    finally:
        # Propagate the final status to trace-level metadata while the root
        # observation is still current. Fail-safe: ignore any SDK error.
        final_status = handle.execution_status
        if isinstance(final_status, str) and final_status:
            update_manager = None
            try:
                update_manager = _propagate_attributes(
                    metadata={"execution_status": final_status}
                )
                update_manager.__enter__()
            except Exception:
                update_manager = None
            finally:
                if update_manager is not None:
                    try:
                        update_manager.__exit__(None, None, None)
                    except Exception:
                        pass
        try:
            observation_manager.__exit__(None, None, None)
        except Exception:
            pass
        try:
            propagate_manager.__exit__(None, None, None)
        except Exception:
            pass
        if outer_context_token is not None and otel_context is not None:
            try:
                otel_context.detach(outer_context_token)
            except Exception:
                pass
        _TRACE_ACTIVE.reset(token)


@contextmanager
def trace_node(
    node_name: str, *, metadata: Mapping[str, Any] | None = None
) -> Iterator[_ObservationHandle | _NullHandle]:
    if not _TRACE_ACTIVE.get():
        yield _NULL_HANDLE
        return
    safe_node = _safe_name(node_name)
    combined = {"node": safe_node}
    if metadata:
        combined.update(dict(metadata))
    with _observation(
        f"smb19.node.{safe_node}",
        "span",
        metadata=combined,
    ) as handle:
        yield handle


@contextmanager
def trace_llm_call(
    name: str = "agent.llm",
    *,
    model: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[_ObservationHandle | _NullHandle]:
    if not _TRACE_ACTIVE.get():
        yield _NULL_HANDLE
        return
    safe_call_name = _safe_name(name)
    safe_model = _safe_name(model, limit=120) if model else "unknown"
    combined = {"call_name": safe_call_name}
    if metadata:
        combined.update(dict(metadata))
    with _observation(
        f"smb19.{safe_call_name}",
        "generation",
        model=safe_model,
        metadata=combined,
    ) as handle:
        yield handle


@contextmanager
def trace_tool_call(
    tool_name: str, *, metadata: Mapping[str, Any] | None = None
) -> Iterator[_ObservationHandle | _NullHandle]:
    if not _TRACE_ACTIVE.get():
        yield _NULL_HANDLE
        return
    safe_tool = _safe_name(tool_name)
    combined = {"tool_name": safe_tool}
    if metadata:
        combined.update(dict(metadata))
    with _observation(
        f"smb19.tool.{safe_tool}",
        "tool",
        metadata=combined,
    ) as handle:
        yield handle


# ---------------------------------------------------------------------------
# Small application-facing helpers
# ---------------------------------------------------------------------------


def llm_model_label(llm: Any = None) -> str:
    """Return a safe model label for trace metadata (never credentials)."""
    if llm is not None:
        for attribute in ("model_name", "model"):
            value = getattr(llm, attribute, None)
            if isinstance(value, str) and value.strip():
                return _safe_name(value, limit=80)
    env_model = (os.getenv("LLM_MODEL") or "").strip()
    if env_model:
        return _safe_name(env_model, limit=80)
    if llm is not None:
        return _safe_name(type(llm).__name__, limit=80)
    return "unknown"


def summarize_workflow_result(result: Any) -> dict[str, Any]:
    """Extract safe metadata fields from a graph result for trace summaries."""
    summary: dict[str, Any] = {}
    if not isinstance(result, Mapping):
        summary["execution_status"] = "unknown"
        return summary
    interrupted = bool(result.get("__interrupt__")) or bool(
        result.get("pending_action")
    )
    raw_status = result.get("execution_status")
    if interrupted:
        summary["execution_status"] = "awaiting_approval"
    elif isinstance(raw_status, str) and raw_status.strip():
        summary["execution_status"] = raw_status.strip()
    else:
        final = result.get("final_response")
        final_status = final.get("status") if isinstance(final, Mapping) else None
        if isinstance(final_status, str) and final_status.strip():
            summary["execution_status"] = (
                "completed" if final_status == "ok" else final_status.strip()
            )
        else:
            summary["execution_status"] = (
                "completed" if result.get("messages") else "unknown"
            )
    approval_status = result.get("approval_status")
    if isinstance(approval_status, str) and approval_status.strip():
        summary["approval_status"] = approval_status.strip()
    if isinstance(result.get("requires_human_approval"), bool):
        summary["requires_human_approval"] = result["requires_human_approval"]
    summary["has_pending_approval"] = interrupted or isinstance(
        result.get("pending_operation"), Mapping
    )
    error = result.get("error")
    if isinstance(error, Mapping):
        code = error.get("code")
        if isinstance(code, str) and code.strip():
            summary["error_code"] = code.strip()
    operation_execution = result.get("operation_execution")
    if isinstance(operation_execution, Mapping):
        outcome = operation_execution.get("outcome")
        if isinstance(outcome, str) and outcome.strip():
            summary["operation_outcome"] = outcome.strip()
        if isinstance(operation_execution.get("executed"), bool):
            summary["operation_executed"] = operation_execution["executed"]
        if isinstance(operation_execution.get("ok"), bool):
            summary["operation_ok"] = operation_execution["ok"]
    return summary


__all__ = [
    "DEFAULT_LANGFUSE_BASE_URL",
    "LANGFUSE_PUBLIC_KEY_ENV",
    "LANGFUSE_SECRET_KEY_ENV",
    "LANGFUSE_BASE_URL_ENV",
    "LANGFUSE_HOST_ENV",
    "LANGFUSE_TRACING_ENABLED_ENV",
    "sanitize_metadata",
    "reset_tracing",
    "flush_tracing",
    "shutdown_tracing",
    "trace_workflow",
    "trace_node",
    "trace_llm_call",
    "trace_tool_call",
    "llm_model_label",
    "summarize_workflow_result",
]
