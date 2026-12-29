"""Day 15 offline tests: optional Langfuse tracing, security and failure safety.

All tests here are offline and use dummy credentials only. Real-SDK tests use an
``InMemorySpanExporter`` so no trace data leaves the process.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

import app.api as api_module
import app.tracing as tracing
from app.database import DB_PATH_ENV_VAR
from app.graph import build_graph, build_template_graph, run_graph, resume_approval
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.prompts.agent import SMB19Agent
from app.prompts.structured_output import AgentResponse
from app.rag.retrieval import RAG_AUTO_INDEX_ENV_VAR, RAG_TOP_K_ENV_VAR
from app.rag.store import DOCUMENTS_DIR_ENV_VAR, RAG_DB_PATH_ENV_VAR
from tests._day8_helpers import ScriptedChatModel, create_temp_smb19_db

TEST_PUBLIC_KEY = "pk-lf-day15-public-test-key-0001"
TEST_SECRET_KEY = "sk-lf-day15-secret-test-key-0001"


def _enable_langfuse_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(tracing.LANGFUSE_PUBLIC_KEY_ENV, TEST_PUBLIC_KEY)
    monkeypatch.setenv(tracing.LANGFUSE_SECRET_KEY_ENV, TEST_SECRET_KEY)
    monkeypatch.setenv(tracing.LANGFUSE_BASE_URL_ENV, "http://127.0.0.1:1")
    monkeypatch.setenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, "true")


@pytest.fixture
def memory_tracing(monkeypatch: pytest.MonkeyPatch):
    """Provide a real Langfuse 5.x client backed by an in-memory exporter."""
    in_memory_module = pytest.importorskip(
        "opentelemetry.sdk.trace.export.in_memory_span_exporter"
    )
    langfuse_module = pytest.importorskip("langfuse")
    exporter = in_memory_module.InMemorySpanExporter()
    _enable_langfuse_env(monkeypatch)

    def _build_in_memory_client(config: dict[str, str]) -> Any:
        return langfuse_module.Langfuse(
            public_key=config["public_key"],
            secret_key=config["secret_key"],
            base_url=config["base_url"],
            tracing_enabled=True,
            span_exporter=exporter,
        )

    monkeypatch.setattr(tracing, "_build_client", _build_in_memory_client)
    tracing.reset_tracing()
    yield exporter
    tracing.flush_tracing()
    tracing.shutdown_tracing()
    # Langfuse caches resource managers by public key. Reset the registry so the
    # next test builds a fresh in-memory client instead of reusing a shut-down
    # manager whose spans would never reach the new exporter.
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()
    tracing.reset_tracing()
    exporter.clear()


@pytest.fixture
def tracing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = create_temp_smb19_db(tmp_path / "smb19.db")
    tools_db = tmp_path / "smb19_tools.db"
    docs = tmp_path / "documents"
    docs.mkdir()
    rag_db = tmp_path / "rag_index.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))
    monkeypatch.setenv(DOCUMENTS_DIR_ENV_VAR, str(docs))
    monkeypatch.setenv(RAG_DB_PATH_ENV_VAR, str(rag_db))
    for name in ("SMB19_MAX_HISTORY_MESSAGES", RAG_TOP_K_ENV_VAR, RAG_AUTO_INDEX_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(
        tmp_path=tmp_path,
        db_path=db_path,
        tools_db=tools_db,
        docs=docs,
        rag_db=rag_db,
    )


def _attr(span: Any, key: str, default: Any = None) -> Any:
    attributes = dict(span.attributes or {})
    if key not in attributes:
        return default
    value = attributes[key]
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _attrs_blob(spans: list[Any]) -> str:
    parts: list[str] = []
    for span in spans:
        parts.append(f"span:{span.name}")
        for key, value in (span.attributes or {}).items():
            parts.append(f"{key}={value!r}")
        for event in getattr(span, "events", ()) or ():
            parts.append(f"event:{event!r}")
    return "\n".join(parts)


def _by_name(spans: list[Any], name: str) -> list[Any]:
    return [span for span in spans if span.name == name]


def _roots(spans: list[Any]) -> list[Any]:
    return [span for span in spans if span.parent is None]


def test_tracing_config_is_env_only_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    tracing.reset_tracing()
    monkeypatch.delenv(tracing.LANGFUSE_PUBLIC_KEY_ENV, raising=False)
    monkeypatch.delenv(tracing.LANGFUSE_SECRET_KEY_ENV, raising=False)
    monkeypatch.delenv(tracing.LANGFUSE_BASE_URL_ENV, raising=False)
    monkeypatch.delenv(tracing.LANGFUSE_HOST_ENV, raising=False)
    monkeypatch.delenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, raising=False)
    assert tracing._resolve_config() is None

    monkeypatch.setenv(tracing.LANGFUSE_PUBLIC_KEY_ENV, "pk-lf-test-key")
    assert tracing._resolve_config() is None
    monkeypatch.delenv(tracing.LANGFUSE_PUBLIC_KEY_ENV, raising=False)
    monkeypatch.setenv(tracing.LANGFUSE_SECRET_KEY_ENV, "sk-lf-test-key")
    assert tracing._resolve_config() is None

    monkeypatch.setenv(tracing.LANGFUSE_PUBLIC_KEY_ENV, "  pk-lf-test-key  ")
    monkeypatch.setenv(tracing.LANGFUSE_SECRET_KEY_ENV, "  sk-lf-test-key  ")
    assert tracing._resolve_config() == {
        "public_key": "pk-lf-test-key",
        "secret_key": "sk-lf-test-key",
        "base_url": "https://cloud.langfuse.com",
    }

    monkeypatch.setenv(
        tracing.LANGFUSE_HOST_ENV, "https://langfuse.internal.example"
    )
    assert (
        tracing._resolve_config()["base_url"]
        == "https://langfuse.internal.example"
    )
    monkeypatch.setenv(
        tracing.LANGFUSE_BASE_URL_ENV, "https://langfuse.override.example"
    )
    assert (
        tracing._resolve_config()["base_url"]
        == "https://langfuse.override.example"
    )

    for raw in ("false", "0", "no", "off", "disabled", " FALSE ", "unexpected"):
        monkeypatch.setenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, raw)
        assert tracing._resolve_config() is None, raw
    for raw in ("true", "1", "yes", "on", "enabled", " TRUE ", ""):
        monkeypatch.setenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, raw)
        assert tracing._resolve_config() is not None, raw


def test_disabled_tracing_never_imports_sdk_or_emits(
    monkeypatch: pytest.MonkeyPatch,
):
    def _explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "Langfuse SDK must not be imported while tracing is disabled"
        )

    monkeypatch.setattr(tracing, "_import_langfuse", _explode)
    monkeypatch.setattr(tracing, "_build_client", _explode)
    monkeypatch.setattr(tracing, "_propagate_attributes", _explode)
    assert tracing._get_client() is None

    with tracing.trace_workflow(
        "run_graph", thread_id="thread-day15", workflow_name="smb19_day9_agent_graph"
    ) as root:
        assert root.active is False
        with tracing.trace_node("agent_execution") as node:
            assert node.active is False
        with tracing.trace_llm_call("agent.llm", model="test-model") as generation:
            assert generation.active is False
        with tracing.trace_tool_call("search_manufacturing_records") as tool:
            assert tool.active is False
        root.update(execution_status="completed")
        root.mark_error("ignored")
        root.record_llm_response(AIMessage(content="private content"))
    assert tracing.flush_tracing() is False
    tracing.shutdown_tracing()

    # Keys without explicit enabling are still disabled when the flag is off.
    _enable_langfuse_env(monkeypatch)
    monkeypatch.setenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, "false")
    assert tracing._get_client() is None


def test_missing_langfuse_sdk_is_safe_noop(monkeypatch: pytest.MonkeyPatch):
    _enable_langfuse_env(monkeypatch)

    def _missing_sdk() -> Any:
        raise ImportError("No module named langfuse")

    monkeypatch.setattr(tracing, "_import_langfuse", _missing_sdk)
    assert tracing._get_client() is None
    with tracing.trace_workflow(
        "run_graph", thread_id="thread-day15", workflow_name="smb19_day9_agent_graph"
    ) as root:
        assert root.active is False
        with tracing.trace_node("agent_execution") as node:
            assert node.active is False
            node.update(secret="never-sent")
            node.mark_error("ignored")
    assert tracing.flush_tracing() is False
    tracing.shutdown_tracing()


def test_client_observation_and_propagation_failures_never_escape(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable_langfuse_env(monkeypatch)

    class _BrokenManager:
        def __enter__(self) -> Any:
            raise RuntimeError("manager exploded")

        def __exit__(self, *exc_info: Any) -> bool:
            return False

    class _RecordingManager:
        def __init__(self, observation: Any) -> None:
            self.observation = observation

        def __enter__(self) -> Any:
            return self.observation

        def __exit__(self, *exc_info: Any) -> bool:
            return False

    class _BrokenObservation:
        def update(self, **kwargs: Any) -> None:
            raise RuntimeError("observation update exploded")

    class _BrokenStartClient:
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            raise RuntimeError("observation start exploded")

        def flush(self) -> None:
            raise RuntimeError("flush exploded")

        def shutdown(self) -> None:
            raise RuntimeError("shutdown exploded")

    class _UpdateFailingClient:
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            return _RecordingManager(_BrokenObservation())

        def flush(self) -> None:
            return None

        def shutdown(self) -> None:
            return None

    broken_client = _BrokenStartClient()
    monkeypatch.setattr(tracing, "_build_client", lambda config: broken_client)
    monkeypatch.setattr(tracing, "_propagate_attributes", lambda **kw: nullcontext())
    assert tracing._get_client() is broken_client
    with tracing.trace_workflow(
        "run_graph", thread_id="thread-day15", workflow_name="smb19_day9_agent_graph"
    ) as root:
        assert root.active is False
        root.update(execution_status="completed")
    assert tracing.flush_tracing() is False
    tracing.shutdown_tracing()

    tracing.reset_tracing()
    update_failing_client = _UpdateFailingClient()
    monkeypatch.setattr(
        tracing, "_build_client", lambda config: update_failing_client
    )
    with tracing.trace_workflow(
        "run_graph", thread_id="thread-day15", workflow_name="smb19_day9_agent_graph"
    ) as root:
        assert root.active is True
        root.update(execution_status="completed", safe="value")
        root.mark_error("safe_status")
        with tracing.trace_node("agent_execution") as node:
            assert node.active is True
            node.update(ok=True)
        assert root.execution_status == "completed"
    assert tracing.flush_tracing() is True
    tracing.shutdown_tracing()

    tracing.reset_tracing()
    monkeypatch.setattr(
        tracing, "_build_client", lambda config: _UpdateFailingClient()
    )

    def _broken_propagate(**kwargs: Any) -> Any:
        raise RuntimeError("propagation exploded")

    monkeypatch.setattr(tracing, "_propagate_attributes", _broken_propagate)
    with tracing.trace_workflow(
        "run_graph", thread_id="thread-day15", workflow_name="smb19_day9_agent_graph"
    ) as root:
        assert root.active is False

    tracing.reset_tracing()

    def _broken_build(config: dict[str, str]) -> Any:
        raise RuntimeError("client build exploded")

    monkeypatch.setattr(tracing, "_build_client", _broken_build)
    assert tracing._get_client() is None


def test_nested_workflow_trace_is_suppressed_and_children_require_root(
    memory_tracing: Any,
):
    with tracing.trace_node("orphan_node") as orphan_node:
        assert orphan_node.active is False
    with tracing.trace_llm_call("orphan_llm") as orphan_llm:
        assert orphan_llm.active is False
    with tracing.trace_tool_call("orphan_tool") as orphan_tool:
        assert orphan_tool.active is False
    tracing.flush_tracing()
    assert list(memory_tracing.get_finished_spans()) == []

    with tracing.trace_workflow(
        "outer",
        thread_id="thread-day15-api",
        workflow_name="smb19_day9_agent_graph",
        metadata={"entrypoint": "test"},
    ) as outer:
        assert outer.active is True
        with tracing.trace_workflow(
            "inner",
            thread_id="thread-day15-api",
            workflow_name="smb19_day9_agent_graph",
        ) as inner:
            assert inner.active is False
            inner.update(execution_status="completed")
        with tracing.trace_node("agent_execution") as node:
            assert node.active is True
            node.update(ok=True)
        with tracing.trace_llm_call("agent.llm", model="test-model") as generation:
            assert generation.active is True
            generation.update(ok=True)
        with tracing.trace_tool_call("search_manufacturing_records") as tool:
            assert tool.active is True
            tool.update(ok=True)
        outer.update(execution_status="completed")

    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    roots = _roots(spans)
    assert [span.name for span in roots] == ["smb19.workflow.outer"]
    assert _by_name(spans, "smb19.workflow.inner") == []
    assert len({format(span.context.trace_id, "032x") for span in spans}) == 1
    root = roots[0]
    root_id = format(root.context.span_id, "016x")
    for child in spans:
        if child is root:
            continue
        assert format(child.parent.span_id, "016x") == root_id
    assert {span.name for span in spans} == {
        "smb19.workflow.outer",
        "smb19.node.agent_execution",
        "smb19.agent.llm",
        "smb19.tool.search_manufacturing_records",
    }
    assert _attr(root, "langfuse.trace.name") == "smb19.outer"
    assert _attr(root, "langfuse.trace.metadata.workflow") == "smb19_day9_agent_graph"
    assert _attr(root, "langfuse.trace.metadata.operation") == "outer"
    assert _attr(root, "langfuse.trace.metadata.thread_id") == "thread-day15-api"
    assert _attr(root, "langfuse.trace.metadata.entrypoint") == "test"
    assert _attr(root, "langfuse.trace.metadata.execution_status") == "completed"
    assert _attr(root, "session.id") == "thread-day15-api"


def test_sanitize_metadata_drops_sensitive_keys_redacts_secrets_and_truncates():
    long_text = "x" * 300
    payload: dict[Any, Any] = {
        "thread_id": "day15-api-thread",
        "workflow": "wf",
        "ok_flag": True,
        "count": 3,
        "ratio": 1.5,
        "nan": float("nan"),
        "inf": float("inf"),
        "none": None,
        "api_key": "should-drop",
        "secret_key": "sk-lf-dropme-123456",
        "password": "hunter2",
        "access_token": "tok",
        "authorization": "Bearer abc",
        "user_request": "private user text",
        "prompt": "system prompt",
        "messages": ["hi"],
        "document_content": "confidential document",
        "tool_args": {"amount": 1},
        "reply": "private reply",
        "note": long_text,
        "value_a": "sk-abcdefghijklmnop1234",
        "value_b": "Bearer abc.def.ghi",
        "value_c": "api_key=verysecret",
        "hash_like": "sha256:abcdef1234567890",
        "nested": {"allowed": "yes", "token": "drop", "prompt_text": "drop"},
        "deep": {"a": {"b": {"c": 1}}},
        "list": list(range(30)),
        "long_key_" + "k" * 80: "drop key",
        3: "drop non-string key",
        "obj": object(),
    }
    clean = tracing.sanitize_metadata(payload)
    assert clean["thread_id"] == "day15-api-thread"
    assert clean["workflow"] == "wf"
    assert clean["ok_flag"] is True
    assert clean["count"] == 3
    assert clean["ratio"] == 1.5
    for dropped in (
        "nan",
        "inf",
        "none",
        "api_key",
        "secret_key",
        "password",
        "access_token",
        "authorization",
        "user_request",
        "prompt",
        "messages",
        "document_content",
        "tool_args",
        "reply",
        "deep",
        "obj",
    ):
        assert dropped not in clean, dropped
    assert clean["note"] == "x" * 200
    assert clean["value_a"] == "[REDACTED]"
    assert clean["value_b"] == "[REDACTED]"
    assert clean["value_c"] == "[REDACTED]"
    assert clean["hash_like"] == "sha256:abcdef1234567890"
    assert clean["nested"] == {"allowed": "yes"}
    assert clean["list"] == list(range(20))
    assert not any(isinstance(key, int) for key in clean)
    assert not any(len(str(key)) > 80 for key in clean)
    rendered = repr(clean)
    for secret in (
        "should-drop",
        "sk-lf-dropme-123456",
        "hunter2",
        "tok",
        "private user text",
        "system prompt",
        "confidential document",
        "private reply",
        "sk-abcdefghijklmnop1234",
        "Bearer abc.def.ghi",
        "verysecret",
    ):
        assert secret not in rendered
    assert tracing.sanitize_metadata("not a mapping") == {}
    assert tracing.sanitize_metadata(None) == {}


def test_trace_spans_never_include_sensitive_metadata_or_content(
    memory_tracing: Any,
):
    with tracing.trace_workflow(
        "run_graph",
        thread_id="day15-api-thread",
        workflow_name="smb19_day9_agent_graph",
        metadata={
            "api_key": "raw-key-value",
            "user_request": "private request text",
            "note": "sk-abcdefghijklmnop1234",
            "safe": "kept",
        },
    ) as root:
        root.update(
            secret_key="sk-lf-raw-secret",
            safe_update="also-kept",
            execution_status="completed",
        )
        with tracing.trace_node(
            "agent_execution",
            metadata={
                "prompt": "private prompt text",
                "document_content": "confidential policy text",
            },
        ) as node:
            node.mark_error("tool_failed", password="hunter2", error_code="safe_code")

    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    blob = _attrs_blob(spans)
    for forbidden in (
        TEST_PUBLIC_KEY,
        TEST_SECRET_KEY,
        "raw-key-value",
        "private request text",
        "sk-abcdefghijklmnop1234",
        "sk-lf-raw-secret",
        "private prompt text",
        "confidential policy text",
        "hunter2",
    ):
        assert forbidden not in blob
    root = _by_name(spans, "smb19.workflow.run_graph")[0]
    assert _attr(root, "langfuse.observation.metadata.safe") == "kept"
    assert _attr(root, "langfuse.observation.metadata.safe_update") == "also-kept"
    assert _attr(root, "langfuse.observation.metadata.note") == "[REDACTED]"
    assert _attr(root, "langfuse.trace.metadata.thread_id") == "day15-api-thread"
    assert _attr(root, "langfuse.trace.metadata.execution_status") == "completed"
    assert _attr(root, "session.id") == "day15-api-thread"
    node = _by_name(spans, "smb19.node.agent_execution")[0]
    assert _attr(node, "langfuse.observation.metadata.error_code") == "safe_code"
    assert _attr(node, "langfuse.observation.status_message") == "tool_failed"
    assert _attr(node, "langfuse.observation.level") == "ERROR"


def test_secret_shaped_thread_id_is_redacted_in_session_and_metadata(
    memory_tracing: Any,
):
    secret_thread_id = "sk-lf-threadsecret-1234567890"
    with tracing.trace_workflow(
        "run_graph", thread_id=secret_thread_id, workflow_name="smb19_day9_agent_graph"
    ) as root:
        root.update(execution_status="completed")
    tracing.flush_tracing()
    secret_spans = list(memory_tracing.get_finished_spans())
    memory_tracing.clear()

    with tracing.trace_workflow(
        "run_graph", thread_id="day15-api-thread", workflow_name="smb19_day9_agent_graph"
    ) as root:
        root.update(execution_status="completed")
    tracing.flush_tracing()
    normal_spans = list(memory_tracing.get_finished_spans())

    secret_blob = _attrs_blob(secret_spans)
    assert secret_thread_id not in secret_blob
    secret_root = _by_name(secret_spans, "smb19.workflow.run_graph")[0]
    assert _attr(secret_root, "langfuse.trace.metadata.thread_id") == "[REDACTED]"
    assert _attr(secret_root, "session.id") == "[REDACTED]"

    normal_root = _by_name(normal_spans, "smb19.workflow.run_graph")[0]
    assert _attr(normal_root, "langfuse.trace.metadata.thread_id") == "day15-api-thread"
    assert _attr(normal_root, "session.id") == "day15-api-thread"


def test_real_graph_run_emits_one_trace_with_nodes_llm_and_tool_spans(
    memory_tracing: Any, tracing_env: Any
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_manufacturing_records",
                        "args": {"table": "customers", "query": "Hyderabad"},
                        "id": "call-day15-search",
                    }
                ],
            ),
            AIMessage(content="Found the customer record."),
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    out = run_graph(
        "Look up customers in Hyderabad.",
        thread_id="trace-day15-graph",
        graph=graph,
    )
    assert out["execution_status"] == "completed"
    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    assert len({format(span.context.trace_id, "032x") for span in spans}) == 1
    roots = _roots(spans)
    assert [span.name for span in roots] == ["smb19.workflow.run_graph"]
    root = roots[0]
    root_id = format(root.context.span_id, "016x")
    assert _attr(root, "langfuse.trace.name") == "smb19.run_graph"
    assert _attr(root, "langfuse.trace.metadata.workflow") == "smb19_day9_agent_graph"
    assert _attr(root, "langfuse.trace.metadata.operation") == "run_graph"
    assert _attr(root, "langfuse.trace.metadata.thread_id") == "trace-day15-graph"
    assert _attr(root, "langfuse.trace.metadata.entrypoint") == "run_graph"
    assert _attr(root, "langfuse.trace.metadata.execution_status") == "completed"
    assert _attr(root, "langfuse.observation.metadata.execution_status") == "completed"
    assert _attr(root, "session.id") == "trace-day15-graph"

    node_spans = [span for span in spans if span.name.startswith("smb19.node.")]
    assert {span.name for span in node_spans} == {
        "smb19.node.input_validation",
        "smb19.node.request_processing",
        "smb19.node.agent_execution",
        "smb19.node.tool_result_processing",
        "smb19.node.final_response",
    }
    for node in node_spans:
        assert format(node.parent.span_id, "016x") == root_id
    agent_node = _by_name(spans, "smb19.node.agent_execution")[0]
    agent_node_id = format(agent_node.context.span_id, "016x")

    generation_spans = _by_name(spans, "smb19.agent.llm")
    assert len(generation_spans) == 2
    for generation in generation_spans:
        assert format(generation.parent.span_id, "016x") == agent_node_id
        assert _attr(generation, "langfuse.observation.type") == "generation"
        assert _attr(generation, "langfuse.observation.model.name") == "ScriptedChatModel"
    ordered_generations = sorted(
        generation_spans,
        key=lambda span: _attr(span, "langfuse.observation.metadata.call_number"),
    )
    assert [
        _attr(span, "langfuse.observation.metadata.call_number")
        for span in ordered_generations
    ] == [1, 2]
    assert [
        _attr(span, "langfuse.observation.metadata.call_kind")
        for span in ordered_generations
    ] == ["tool_loop", "tool_loop"]
    assert [
        _attr(span, "langfuse.observation.metadata.tool_call_count")
        for span in ordered_generations
    ] == [1, 0]
    assert [
        _attr(span, "langfuse.observation.metadata.ok")
        for span in ordered_generations
    ] == [True, True]

    tool_spans = _by_name(spans, "smb19.tool.search_manufacturing_records")
    assert len(tool_spans) == 1
    tool = tool_spans[0]
    assert format(tool.parent.span_id, "016x") == agent_node_id
    assert _attr(tool, "langfuse.observation.type") == "tool"
    assert (
        _attr(tool, "langfuse.observation.metadata.tool_name")
        == "search_manufacturing_records"
    )
    assert _attr(tool, "langfuse.observation.metadata.phase") == "agent_tool_call"
    assert _attr(tool, "langfuse.observation.metadata.ok") is True
    assert _attr(tool, "langfuse.observation.metadata.status") == "ok"

    blob = _attrs_blob(spans)
    for private in (
        "Hyderabad",
        "CUST-003",
        "Found the customer record.",
        "call-day15-search",
    ):
        assert private not in blob
    assert "langfuse.observation.input" not in blob
    assert "langfuse.observation.output" not in blob


def test_approval_run_and_resume_traces_record_status_and_tool(
    memory_tracing: Any, tracing_env: Any
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_simulated_payment",
                        "args": {
                            "payee": "Acme Components (Fictional)",
                            "amount_minor": 250000,
                            "currency": "INR",
                            "reference": "INV-DAY15-PAY",
                        },
                        "id": "call-day15-pay",
                    }
                ],
            ),
            AIMessage(content="Follow-up after the blocked payment."),
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    paused = run_graph(
        "Create a simulated payment for invoice INV-DAY15-PAY.",
        thread_id="trace-day15-approval",
        graph=graph,
    )
    assert paused["execution_status"] == "awaiting_approval"
    op_id = paused["pending_operation"]["operation_id"]
    tracing.flush_tracing()
    run_spans = list(memory_tracing.get_finished_spans())
    memory_tracing.clear()
    assert run_spans
    run_trace_ids = {format(span.context.trace_id, "032x") for span in run_spans}
    assert len(run_trace_ids) == 1
    run_roots = _roots(run_spans)
    assert [span.name for span in run_roots] == ["smb19.workflow.run_graph"]
    run_root = run_roots[0]
    assert (
        _attr(run_root, "langfuse.trace.metadata.execution_status")
        == "awaiting_approval"
    )
    assert _attr(run_root, "langfuse.observation.metadata.has_pending_approval") is True
    assert _attr(run_root, "langfuse.observation.metadata.approval_status") == "pending"
    assert "smb19.node.human_approval" in {span.name for span in run_spans}
    run_blob = _attrs_blob(run_spans)
    assert "INV-DAY15-PAY" not in run_blob
    assert "Acme Components (Fictional)" not in run_blob

    resumed = resume_approval(
        graph,
        "trace-day15-approval",
        {
            "decision": "approved",
            "operation_id": op_id,
            "approver_id": "PM-DAY15",
            "approver_role": "plant_manager",
        },
    )
    assert resumed["execution_status"] == "completed"
    tracing.flush_tracing()
    resume_spans = list(memory_tracing.get_finished_spans())
    assert resume_spans
    resume_trace_ids = {
        format(span.context.trace_id, "032x") for span in resume_spans
    }
    assert len(resume_trace_ids) == 1
    assert resume_trace_ids != run_trace_ids
    resume_roots = _roots(resume_spans)
    assert [span.name for span in resume_roots] == ["smb19.workflow.resume_approval"]
    resume_root = resume_roots[0]
    assert _attr(resume_root, "langfuse.trace.name") == "smb19.resume_approval"
    assert (
        _attr(resume_root, "langfuse.trace.metadata.workflow")
        == "smb19_day9_agent_graph"
    )
    assert (
        _attr(resume_root, "langfuse.trace.metadata.thread_id")
        == "trace-day15-approval"
    )
    assert _attr(resume_root, "langfuse.trace.metadata.decision") == "approved"
    assert (
        _attr(resume_root, "langfuse.trace.metadata.execution_status") == "completed"
    )
    assert (
        _attr(resume_root, "langfuse.observation.metadata.operation_outcome")
        == "executed"
    )
    assert _attr(resume_root, "langfuse.observation.metadata.operation_executed") is True
    assert _attr(resume_root, "langfuse.observation.metadata.operation_ok") is True
    assert _attr(resume_root, "langfuse.observation.metadata.execution_uncertain") is False
    assert (
        _attr(resume_root, "langfuse.observation.metadata.reconciliation_required")
        is False
    )
    tool_spans = _by_name(resume_spans, "smb19.tool.create_simulated_payment")
    assert len(tool_spans) == 1
    assert (
        _attr(tool_spans[0], "langfuse.observation.metadata.phase")
        == "approved_pending_operation"
    )
    assert _attr(tool_spans[0], "langfuse.observation.metadata.ok") is True
    assert _attr(tool_spans[0], "langfuse.observation.metadata.status") == "ok"
    resume_blob = _attrs_blob(resume_spans)
    assert "INV-DAY15-PAY" not in resume_blob
    assert "Acme Components (Fictional)" not in resume_blob


def test_rejected_resume_trace_is_deterministic_and_has_no_tool_span(
    memory_tracing: Any, tracing_env: Any
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_simulated_payment",
                        "args": {
                            "payee": "Acme Components (Fictional)",
                            "amount_minor": 250000,
                            "currency": "INR",
                            "reference": "INV-DAY15-REJECT",
                        },
                        "id": "call-day15-reject",
                    }
                ],
            ),
            AIMessage(content="Follow-up after rejection."),
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    paused = run_graph(
        "Create a simulated payment for invoice INV-DAY15-REJECT.",
        thread_id="trace-day15-reject",
        graph=graph,
    )
    op_id = paused["pending_operation"]["operation_id"]
    tracing.flush_tracing()
    memory_tracing.clear()

    resumed = resume_approval(
        graph,
        "trace-day15-reject",
        {
            "decision": "rejected",
            "operation_id": op_id,
            "approver_id": "PM-DAY15",
            "approver_role": "plant_manager",
        },
    )
    assert resumed["approval_status"] == "rejected"
    assert resumed["execution_uncertain"] is False
    assert resumed["reconciliation_required"] is False
    assert resumed["execution_status_tracked"] == "rejected"
    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    roots = _roots(spans)
    assert [span.name for span in roots] == ["smb19.workflow.resume_approval"]
    root = roots[0]
    assert _attr(root, "langfuse.observation.metadata.execution_uncertain") is False
    assert _attr(root, "langfuse.observation.metadata.reconciliation_required") is False
    assert _attr(root, "langfuse.observation.metadata.execution_status_tracked") == "rejected"
    assert _by_name(spans, "smb19.tool.create_simulated_payment") == []


def test_agent_records_llm_usage_and_structured_finalize_generation(
    memory_tracing: Any,
):
    structured = AgentResponse(
        status="ok",
        intent="general",
        message="Private greeting reply.",
        tool_used=[],
        tool_result=[],
        requires_human_approval=False,
        approval_reason=None,
        next_action=None,
    )
    fake = ScriptedChatModel(
        responses=[
            AIMessage(
                content="Private greeting reply.",
                usage_metadata={
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "total_tokens": 18,
                },
            )
        ],
        structured_responses=[structured],
    )
    agent = SMB19Agent(llm=fake)
    with tracing.trace_workflow(
        "agent_test",
        thread_id="trace-day15-agent",
        workflow_name="manual_agent_workflow",
    ) as root:
        result = agent.invoke("Say a private greeting.")
        root.update(execution_status="completed")
    assert result.message == "Private greeting reply."
    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    root_span = _by_name(spans, "smb19.workflow.agent_test")[0]
    root_id = format(root_span.context.span_id, "016x")
    generation_spans = [span for span in spans if span.name.startswith("smb19.agent.llm")]
    assert {span.name for span in generation_spans} == {
        "smb19.agent.llm",
        "smb19.agent.llm.structured_finalize",
    }
    for generation in generation_spans:
        assert format(generation.parent.span_id, "016x") == root_id
        assert _attr(generation, "langfuse.observation.type") == "generation"
    loop_span = _by_name(spans, "smb19.agent.llm")[0]
    assert _attr(loop_span, "langfuse.observation.metadata.call_kind") == "tool_loop"
    assert _attr(loop_span, "langfuse.observation.usage_details") == {
        "input": 11,
        "output": 7,
        "total": 18,
    }
    structured_span = _by_name(spans, "smb19.agent.llm.structured_finalize")[0]
    assert (
        _attr(structured_span, "langfuse.observation.metadata.call_kind")
        == "structured_finalize"
    )
    assert _attr(structured_span, "langfuse.observation.metadata.ok") is True
    assert _attr(structured_span, "langfuse.observation.metadata.status") == "parsed"
    blob = _attrs_blob(spans)
    assert "Private greeting reply." not in blob
    assert "Say a private greeting." not in blob


def test_llm_failure_marks_generation_error_without_leaking_exception_text(
    memory_tracing: Any,
):
    fake = ScriptedChatModel(
        responses=[RuntimeError("secret-token provider stack detail")]
    )
    agent = SMB19Agent(llm=fake)
    with tracing.trace_workflow(
        "agent_test",
        thread_id="trace-day15-llm-fail",
        workflow_name="manual_agent_workflow",
    ) as root:
        result = agent.invoke("Trigger a provider failure.")
        root.update(execution_status="error")
    assert result.status == "error"
    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    generation = _by_name(spans, "smb19.agent.llm")[0]
    assert _attr(generation, "langfuse.observation.metadata.ok") is False
    assert _attr(generation, "langfuse.observation.metadata.status") == "provider_error"
    assert _attr(generation, "langfuse.observation.level") == "ERROR"
    assert _attr(generation, "langfuse.observation.status_message") == "llm_request_failed"
    blob = _attrs_blob(spans)
    assert "secret-token" not in blob
    assert "Trigger a provider failure." not in blob


def test_api_chat_and_approve_emit_single_root_traces(
    memory_tracing: Any, tracing_env: Any, monkeypatch: pytest.MonkeyPatch
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_simulated_payment",
                        "args": {
                            "payee": "Acme Components (Fictional)",
                            "amount_minor": 250000,
                            "currency": "INR",
                            "reference": "INV-DAY15-API",
                        },
                        "id": "call-day15-api-pay",
                    }
                ],
            )
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    monkeypatch.setattr(api_module, "graph", graph)
    client = TestClient(api_module.app)
    thread_id = "day15-api-thread"

    chat = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "Create a simulated payment for invoice INV-DAY15-API.",
        },
    )
    assert chat.status_code == 200
    op_id = chat.json()["pending_action"]["operation_id"]
    tracing.flush_tracing()
    chat_spans = list(memory_tracing.get_finished_spans())
    memory_tracing.clear()
    assert chat_spans
    chat_trace_ids = {format(span.context.trace_id, "032x") for span in chat_spans}
    assert len(chat_trace_ids) == 1
    assert [span.name for span in _roots(chat_spans)] == ["smb19.workflow.chat"]
    assert len(_by_name(chat_spans, "smb19.workflow.chat")) == 1
    chat_root = _roots(chat_spans)[0]
    assert _attr(chat_root, "langfuse.trace.name") == "smb19.chat"
    assert (
        _attr(chat_root, "langfuse.trace.metadata.workflow")
        == "smb19_day9_agent_graph"
    )
    assert _attr(chat_root, "langfuse.trace.metadata.operation") == "chat"
    assert _attr(chat_root, "langfuse.trace.metadata.thread_id") == thread_id
    assert _attr(chat_root, "langfuse.trace.metadata.entrypoint") == "api.chat"
    assert (
        _attr(chat_root, "langfuse.trace.metadata.execution_status")
        == "awaiting_approval"
    )
    assert _attr(chat_root, "session.id") == thread_id
    assert "smb19.node.agent_execution" in {span.name for span in chat_spans}
    assert "smb19.agent.llm" in {span.name for span in chat_spans}

    approved = client.post(
        "/approve",
        json={"thread_id": thread_id, "approve": True, "operation_id": op_id},
    )
    assert approved.status_code == 200
    assert approved.json()["pending_action"] is None
    tracing.flush_tracing()
    approve_spans = list(memory_tracing.get_finished_spans())
    assert approve_spans
    approve_trace_ids = {
        format(span.context.trace_id, "032x") for span in approve_spans
    }
    assert len(approve_trace_ids) == 1
    assert approve_trace_ids != chat_trace_ids
    assert [span.name for span in _roots(approve_spans)] == ["smb19.workflow.approve"]
    assert len(_by_name(approve_spans, "smb19.workflow.approve")) == 1
    approve_root = _roots(approve_spans)[0]
    assert _attr(approve_root, "langfuse.trace.name") == "smb19.approve"
    assert (
        _attr(approve_root, "langfuse.trace.metadata.workflow")
        == "smb19_day9_agent_graph"
    )
    assert _attr(approve_root, "langfuse.trace.metadata.operation") == "approve"
    assert _attr(approve_root, "langfuse.trace.metadata.thread_id") == thread_id
    assert _attr(approve_root, "langfuse.trace.metadata.entrypoint") == "api.approve"
    assert _attr(approve_root, "langfuse.trace.metadata.decision") == "approved"
    assert (
        _attr(approve_root, "langfuse.trace.metadata.execution_status") == "completed"
    )
    assert (
        _attr(approve_root, "langfuse.observation.metadata.operation_outcome")
        == "executed"
    )
    assert "smb19.tool.create_simulated_payment" in {
        span.name for span in approve_spans
    }
    blob = _attrs_blob(chat_spans + approve_spans)
    for private in ("INV-DAY15-API", "Acme Components (Fictional)"):
        assert private not in blob


def test_template_api_traces_identify_template_workflow(
    memory_tracing: Any, monkeypatch: pytest.MonkeyPatch
):
    template_graph = build_template_graph()
    monkeypatch.setattr(api_module, "graph", template_graph)
    client = TestClient(api_module.app)
    thread_id = "day15-template-thread"

    chat = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "send Asha: meeting at 5"},
    )
    assert chat.status_code == 200
    tracing.flush_tracing()
    chat_spans = list(memory_tracing.get_finished_spans())
    memory_tracing.clear()
    assert len(chat_spans) == 1
    chat_root = chat_spans[0]
    assert chat_root.name == "smb19.workflow.chat"
    assert chat_root.parent is None
    assert _attr(chat_root, "langfuse.trace.name") == "smb19.chat"
    assert _attr(chat_root, "langfuse.trace.metadata.workflow") == "smb19_template_graph"
    assert _attr(chat_root, "langfuse.trace.metadata.operation") == "chat"
    assert _attr(chat_root, "langfuse.trace.metadata.thread_id") == thread_id
    assert _attr(chat_root, "langfuse.trace.metadata.entrypoint") == "api.chat"
    assert (
        _attr(chat_root, "langfuse.trace.metadata.execution_status")
        == "awaiting_approval"
    )

    approved = client.post(
        "/approve", json={"thread_id": thread_id, "approve": True}
    )
    assert approved.status_code == 200
    tracing.flush_tracing()
    approve_spans = list(memory_tracing.get_finished_spans())
    assert len(approve_spans) == 1
    approve_root = approve_spans[0]
    assert approve_root.name == "smb19.workflow.approve"
    assert approve_root.parent is None
    assert _attr(approve_root, "langfuse.trace.name") == "smb19.approve"
    assert (
        _attr(approve_root, "langfuse.trace.metadata.workflow")
        == "smb19_template_graph"
    )
    assert _attr(approve_root, "langfuse.trace.metadata.operation") == "approve"
    assert _attr(approve_root, "langfuse.trace.metadata.thread_id") == thread_id
    assert _attr(approve_root, "langfuse.trace.metadata.entrypoint") == "api.approve"
    assert _attr(approve_root, "langfuse.trace.metadata.decision") == "approved"
    assert (
        _attr(approve_root, "langfuse.trace.metadata.execution_status") == "completed"
    )


def test_api_trace_marks_failed_workflow_invocation_error(
    memory_tracing: Any, monkeypatch: pytest.MonkeyPatch
):
    template_graph = build_template_graph()

    class _FailingInvokeGraph:
        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.invoke_calls = 0

        def get_graph(self) -> Any:
            return self.inner.get_graph()

        def get_state(self, config: Any) -> Any:
            return self.inner.get_state(config)

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            self.invoke_calls += 1
            raise RuntimeError("RuntimeError secret-token C:/secret")

    failing = _FailingInvokeGraph(template_graph)
    monkeypatch.setattr(api_module, "graph", failing)
    client = TestClient(api_module.app, raise_server_exceptions=False)
    response = client.post(
        "/chat",
        json={"thread_id": "day15-api-error-thread", "message": "Hello"},
    )
    assert response.status_code == 503
    assert failing.invoke_calls == 1
    tracing.flush_tracing()
    spans = list(memory_tracing.get_finished_spans())
    assert spans
    roots = _roots(spans)
    assert [span.name for span in roots] == ["smb19.workflow.chat"]
    root = roots[0]
    assert _attr(root, "langfuse.trace.metadata.execution_status") == "error"
    assert _attr(root, "langfuse.observation.metadata.execution_status") == "error"
    assert _attr(root, "langfuse.observation.metadata.error_code") == "workflow_invoke_failed"
    blob = _attrs_blob(spans)
    assert "secret-token" not in blob
    assert "C:/secret" not in blob


def test_app_runs_normally_without_langfuse_sdk_or_credentials(
    monkeypatch: pytest.MonkeyPatch, tracing_env: Any
):
    def _explode() -> Any:
        raise AssertionError(
            "Langfuse SDK must not be imported when credentials are absent"
        )

    monkeypatch.setattr(tracing, "_import_langfuse", _explode)
    fake = ScriptedChatModel([AIMessage(content="No tools needed.")])
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    out = run_graph(
        "Just answer without tools.", thread_id="trace-day15-no-creds", graph=graph
    )
    assert out["execution_status"] == "completed"
    assert out["final_response"]["message"] == "No tools needed."

    _enable_langfuse_env(monkeypatch)
    monkeypatch.setenv(tracing.LANGFUSE_TRACING_ENABLED_ENV, "false")
    tracing.reset_tracing()
    fake2 = ScriptedChatModel([AIMessage(content="Still offline.")])
    graph2 = build_graph(
        llm=fake2,
        checkpointer=MemorySaver(),
        rag_db_path=tracing_env.rag_db,
        documents_dir=tracing_env.docs,
    )
    out2 = run_graph(
        "Just answer again.", thread_id="trace-day15-disabled", graph=graph2
    )
    assert out2["execution_status"] == "completed"
    assert out2["final_response"]["message"] == "Still offline."


def test_env_example_and_requirements_document_optional_langfuse():
    root = Path(__file__).resolve().parents[1]
    env_text = (root / ".env.example").read_text(encoding="utf-8")
    values: dict[str, str] = {}
    for raw in env_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    assert values.get("LANGFUSE_PUBLIC_KEY") == ""
    assert values.get("LANGFUSE_SECRET_KEY") == ""
    assert values.get("LANGFUSE_BASE_URL") == "https://cloud.langfuse.com"
    assert "LANGFUSE_TRACING_ENABLED" in values
    assert values["LANGFUSE_TRACING_ENABLED"] == ""
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "langfuse" in requirements.lower()
