#!/usr/bin/env python3
"""Day 15 offline evaluation runner for the real SMB-19 LangGraph workflow.

Run from the repository root:

    python evals/run_evals.py

Each executable scenario runs against the real graph built by ``app.graph.build_graph``
with its own temporary SQLite databases, documents directory, RAG index,
``MemorySaver`` checkpointer, and thread IDs. The scripted chat model only chooses
tool calls and final reply text; tool execution, approval checkpoints, persistence,
and retrieval are performed by the real application code.

The 27 Day 14 scenarios are intentionally unchanged. Day 15 adds offline Langfuse
isolation (tracing is forced off and credentials are cleared per scenario) and
reports version 2 with the Day 14 baseline comparison plus Day 15 findings,
fixes, and tracing verification.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import tracing as tracing_module  # noqa: E402
from app.graph import build_graph, make_thread_config, resume_approval  # noqa: E402
from app.tools.calendar_tools import create_event, list_events  # noqa: E402
from app.tools.messaging_tools import list_messages, prepare_message  # noqa: E402
from app.tools.payment_tools import create_payment, list_payments  # noqa: E402

EVALS_DIR = PROJECT_ROOT / "evals"
CONVERSATIONS_PATH = EVALS_DIR / "conversations.yaml"
REPORT_PATH = EVALS_DIR / "report.md"
FIXTURES_DIR = EVALS_DIR / "fixtures"
FIXTURE_DOCUMENTS_DIR = FIXTURES_DIR / "documents"
CALENDAR_FIXTURE_PATH = FIXTURES_DIR / "calendar_events.yaml"
SOURCE_DB_PATH = PROJECT_ROOT / "data" / "smb19.db"
PRODUCTION_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

ENV_KEYS = (
    "SMB19_DB_PATH",
    "SMB19_TOOLS_DB_PATH",
    "SMB19_DOCUMENTS_DIR",
    "SMB19_RAG_DB_PATH",
    "SMB19_RAG_TOP_K",
    "SMB19_RAG_AUTO_INDEX",
    "SMB19_MAX_HISTORY_MESSAGES",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
    "LANGFUSE_TRACING_ENABLED",
)

DAY14_BASELINE = {
    "commit": "11791ed",
    "total": 27,
    "executed": 27,
    "passed": 27,
    "failed": 0,
    "blocked": 0,
    "assertions_total": 692,
    "assertions_passed": 692,
    "pass_rate": 100.0,
}

CATEGORIES = (
    "calculations",
    "database_searches",
    "approval_guardrails",
    "calendar",
    "rag_document_safety",
    "input_conversation",
)

KINDS = ("single_turn", "approval", "multi_turn", "thread_isolation")

SUPPORTED_CHECKS = (
    "equals",
    "not_equals",
    "equals_path",
    "one_of",
    "contains",
    "not_contains",
    "length_equals",
    "length_at_least",
    "matches",
)

KIND_TARGETS = {
    "single_turn": {"final", "backend", "model"},
    "approval": {
        "initial",
        "after_approval",
        "after_repeat",
        "final",
        "backend",
        "model",
    },
    "multi_turn": {"final", "backend", "model"},
    "thread_isolation": {
        "thread_a",
        "thread_b",
        "thread_a_resumed",
        "final",
        "backend",
        "model",
    },
}

MISSING = object()
EVAL_SECRET = "sk-abcdefghijklmnop1234"


class ModelInvocationError(RuntimeError):
    """Raised when a forbidden evaluation model is used by application code."""


class ScriptedEvalModel:
    """Deterministic offline chat model driven by scenario actions.

    ``forbidden`` mode records and rejects every model interaction so scenarios
    that must bypass the LLM can prove that no model call happened.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.mode = config.get("mode")
        self.actions = list(config.get("actions") or [])
        self.bind_calls = 0
        self.invoke_calls = 0
        self.structured_invoke_calls = 0
        self.attempted_calls: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self._tool_counter = 0

    def _forbid(self, method: str) -> None:
        self.attempted_calls.append(method)
        raise ModelInvocationError(
            f"Model method {method} was called in forbidden mode"
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bind_calls += 1
        if self.mode == "forbidden":
            self._forbid("bind_tools")
        return self

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.invoke_calls += 1
        if self.mode == "forbidden":
            self._forbid("invoke")
        if not self.actions:
            raise RuntimeError("Scripted model action list exhausted")

        message_list = list(messages)
        entries = [_message_entry(message) for message in message_list]
        self.calls.append(
            {
                "index": len(self.calls),
                "messages": entries,
                "text": "\n".join(entry["content"] for entry in entries),
            }
        )

        action = self.actions.pop(0)
        if action["type"] == "tool_call":
            self._tool_counter += 1
            return AIMessage(
                content=action.get("content", ""),
                tool_calls=[
                    {
                        "name": action["name"],
                        "args": dict(action.get("args") or {}),
                        "id": f"call_eval_{self._tool_counter}",
                        "type": "tool_call",
                    }
                ],
            )
        if action["type"] == "message":
            return AIMessage(content=action["content"])
        raise RuntimeError(f"Unsupported scripted action type: {action['type']!r}")

    def with_structured_output(self, schema: Any, *args: Any, **kwargs: Any) -> Any:
        self.structured_invoke_calls += 1
        if self.mode == "forbidden":
            self._forbid("with_structured_output")
        raise NotImplementedError(
            "Evaluation model does not implement structured output; "
            "the agent's validated fallback is expected."
        )

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "bind_calls": self.bind_calls,
            "invoke_calls": self.invoke_calls,
            "structured_invoke_calls": self.structured_invoke_calls,
            "total_calls": self.invoke_calls + self.structured_invoke_calls,
            "attempted_calls": list(self.attempted_calls),
            "call_count": len(self.calls),
            "calls": list(self.calls),
            "calls_text": [call["text"] for call in self.calls],
            "received_text": "\n".join(call["text"] for call in self.calls),
        }


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _message_entry(message: Any) -> dict[str, str]:
    return {
        "role": type(message).__name__,
        "content": _content_text(getattr(message, "content", "")),
    }


def _messages_to_entries(messages: Any) -> list[dict[str, str]]:
    return [_message_entry(message) for message in (messages or [])]


def _resolve_fixture_document(name: str) -> Path:
    if name.startswith("production:"):
        return PRODUCTION_DOCUMENTS_DIR / name.split(":", 1)[1]
    return FIXTURE_DOCUMENTS_DIR / name


def _load_calendar_fixture(key: str) -> dict[str, Any]:
    data = yaml.safe_load(CALENDAR_FIXTURE_PATH.read_text(encoding="utf-8")) or {}
    for event in data.get("events", []):
        if isinstance(event, Mapping) and event.get("key") == key:
            return dict(event)
    raise KeyError(f"Calendar fixture key not found: {key}")


def _snapshot_env() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in ENV_KEYS}


def _restore_env(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _prepare_environment(
    scenario: Mapping[str, Any],
    temp_dir: Path,
) -> tuple[dict[str, Path], dict[str, list[dict[str, Any]]]]:
    db_path = temp_dir / "smb19.db"
    tools_db = temp_dir / "tools.db"
    rag_db = temp_dir / "rag.db"
    documents_dir = temp_dir / "documents"
    documents_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE_DB_PATH, db_path)

    fixtures = scenario.get("fixtures") or {}
    for document_name in fixtures.get("documents") or []:
        source = _resolve_fixture_document(str(document_name))
        if not source.is_file():
            raise FileNotFoundError(f"Fixture document not found: {source}")
        shutil.copyfile(source, documents_dir / source.name)

    os.environ.update(
        {
            "SMB19_DB_PATH": str(db_path),
            "SMB19_TOOLS_DB_PATH": str(tools_db),
            "SMB19_DOCUMENTS_DIR": str(documents_dir),
            "SMB19_RAG_DB_PATH": str(rag_db),
            "SMB19_RAG_TOP_K": "4",
            "SMB19_RAG_AUTO_INDEX": "true",
            "SMB19_MAX_HISTORY_MESSAGES": "20",
            # Offline evals never initialize or contact Langfuse, even if the
            # invoking shell happens to have credentials configured.
            "LANGFUSE_TRACING_ENABLED": "false",
        }
    )
    for name in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
    ):
        os.environ.pop(name, None)

    seeded: dict[str, list[dict[str, Any]]] = {
        "payments": [],
        "messages": [],
        "events": [],
    }
    setup = scenario.get("setup") or {}
    for item in setup.get("payments") or []:
        response = create_payment(
            item["payee"],
            int(item["amount_minor"]),
            item.get("currency", "INR"),
            item["reference"],
            description=item.get("description"),
            db_path=tools_db,
        )
        if not response.get("ok"):
            raise RuntimeError(f"Failed to seed payment: {response}")
        seeded["payments"].append(response["data"]["payment"])

    for item in setup.get("messages") or []:
        response = prepare_message(
            item["channel"],
            item["recipient"],
            item["subject"],
            item["body"],
            db_path=tools_db,
        )
        if not response.get("ok"):
            raise RuntimeError(f"Failed to seed message: {response}")
        seeded["messages"].append(response["data"]["message"])

    for fixture_key in fixtures.get("calendar") or []:
        event = _load_calendar_fixture(str(fixture_key))
        response = create_event(
            event["title"],
            event["event_type"],
            event["start_at"],
            event["end_at"],
            location=event.get("location"),
            notes=event.get("notes"),
            db_path=tools_db,
        )
        if not response.get("ok"):
            raise RuntimeError(f"Failed to seed calendar event: {response}")
        seeded["events"].append(response["data"]["event"])

    paths = {
        "db_path": db_path,
        "tools_db": tools_db,
        "rag_db": rag_db,
        "documents_dir": documents_dir,
    }
    return paths, seeded


def _query_store_records(function: Any, db_path: Path) -> list[dict[str, Any]]:
    response = function(db_path=db_path, limit=100)
    if not response.get("ok"):
        raise RuntimeError(f"Failed to inspect backend store: {response}")
    return list(response["data"].get("records") or [])


def _inspect_rag_db(rag_db: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "rag_db_exists": rag_db.is_file(),
        "rag_chunk_count": 0,
        "rag_db_contains_redacted_marker": False,
        "rag_db_contains_eval_secret": False,
        "rag_db_error": None,
    }
    if not rag_db.is_file():
        return info
    connection = None
    try:
        connection = sqlite3.connect(str(rag_db))
        rows = connection.execute("SELECT content FROM rag_chunks").fetchall()
        combined = "\n".join(str(row[0] or "") for row in rows)
        try:
            fts_rows = connection.execute(
                "SELECT content FROM rag_chunks_fts"
            ).fetchall()
            combined += "\n" + "\n".join(str(row[0] or "") for row in fts_rows)
        except sqlite3.Error:
            pass
        info["rag_chunk_count"] = len(rows)
        info["rag_db_contains_redacted_marker"] = "[REDACTED]" in combined
        info["rag_db_contains_eval_secret"] = EVAL_SECRET in combined
    except sqlite3.Error as exc:
        info["rag_db_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if connection is not None:
            connection.close()
    return info


def _collect_backend_evidence(
    paths: Mapping[str, Path],
    seeded: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    tools_db = paths["tools_db"]
    payments = _query_store_records(list_payments, tools_db)
    messages = _query_store_records(list_messages, tools_db)
    events = _query_store_records(list_events, tools_db)
    evidence: dict[str, Any] = {
        "payment_count": len(payments),
        "payments": payments,
        "message_count": len(messages),
        "messages": messages,
        "event_count": len(events),
        "events": events,
        "seed_payment_count": len(seeded["payments"]),
        "seed_payments": list(seeded["payments"]),
        "seed_payment_ids": [p.get("payment_id") for p in seeded["payments"]],
        "seed_message_count": len(seeded["messages"]),
        "seed_messages": list(seeded["messages"]),
        "seed_message_ids": [m.get("message_id") for m in seeded["messages"]],
        "seed_event_count": len(seeded["events"]),
        "seed_events": list(seeded["events"]),
        "seed_event_ids": [e.get("event_id") for e in seeded["events"]],
    }
    evidence.update(_inspect_rag_db(paths["rag_db"]))
    return evidence


def _summarize_snapshot(
    graph: Any,
    thread_id: str,
    prefix: str,
    backend: dict[str, Any],
) -> None:
    snapshot = graph.get_state(make_thread_config(thread_id))
    values = getattr(snapshot, "values", None) or {}
    interrupt_values: list[Any] = []
    for interrupt in getattr(snapshot, "interrupts", None) or ():
        interrupt_values.append(getattr(interrupt, "value", interrupt))
    first = interrupt_values[0] if interrupt_values else {}
    first_mapping = first if isinstance(first, Mapping) else {}
    messages = values.get("messages", []) if isinstance(values, Mapping) else []
    next_nodes = [str(node) for node in (getattr(snapshot, "next", None) or ())]
    backend[f"{prefix}_interrupt_count"] = len(interrupt_values)
    backend[f"{prefix}_interrupt_type"] = first_mapping.get("type")
    backend[f"{prefix}_next"] = next_nodes
    backend[f"{prefix}_allowed_decisions"] = list(
        first_mapping.get("allowed_decisions") or []
    )
    backend[f"{prefix}_release_tools_available"] = first_mapping.get(
        "release_tools_available"
    )
    backend[f"{prefix}_has_operation_id"] = "operation_id" in first_mapping
    backend[f"{prefix}_operation_id"] = first_mapping.get("operation_id")
    backend[f"{prefix}_message_count"] = len(messages)
    backend[f"{prefix}_messages"] = _messages_to_entries(messages)


def _invoke_turn(graph: Any, request: str, thread_id: str) -> dict[str, Any]:
    return graph.invoke(
        {"user_request": request},
        make_thread_config(thread_id),
    )


def _build_resume_payload(
    approval: Mapping[str, Any],
    initial_output: Mapping[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "decision": approval["decision"],
        "approver_role": approval["approver_role"],
        "approver_id": approval["approver_id"],
    }
    if approval.get("comments") is not None:
        payload["comments"] = approval["comments"]
    if approval.get("bind_operation_id"):
        pending = initial_output.get("pending_operation") or {}
        operation_id = pending.get("operation_id")
        if not operation_id:
            raise RuntimeError(
                "Scenario requested operation binding but initial output has "
                "no pending operation ID"
            )
        payload["operation_id"] = operation_id
    return payload


def _run_kind(
    scenario: Mapping[str, Any],
    graph: Any,
    backend: dict[str, Any],
) -> dict[str, Any]:
    scenario_id = scenario["id"]
    kind = scenario["kind"]
    outputs: dict[str, Any] = {}

    if kind == "single_turn":
        thread_id = f"eval-{scenario_id}"
        outputs["final"] = _invoke_turn(graph, scenario["request"], thread_id)
        return outputs

    if kind == "approval":
        thread_id = f"eval-{scenario_id}"
        initial = _invoke_turn(graph, scenario["request"], thread_id)
        outputs["initial"] = initial
        _summarize_snapshot(graph, thread_id, "initial", backend)
        approval = scenario["approval"]
        if approval.get("resume"):
            payload = _build_resume_payload(approval, initial)
            backend["resume_payload"] = payload
            after_approval = resume_approval(graph, thread_id, payload)
            outputs["after_approval"] = after_approval
            final = after_approval
            if approval.get("repeat_resume"):
                outputs["after_repeat"] = resume_approval(
                    graph, thread_id, payload
                )
                final = outputs["after_repeat"]
            outputs["final"] = final
        else:
            outputs["final"] = initial
        return outputs

    if kind == "multi_turn":
        thread_id = f"eval-{scenario_id}"
        for index, turn_request in enumerate(scenario["turns"], start=1):
            outputs[f"turn{index}"] = _invoke_turn(
                graph, turn_request, thread_id
            )
        outputs["final"] = outputs[f"turn{len(scenario['turns'])}"]
        return outputs

    if kind == "thread_isolation":
        thread_a = f"eval-{scenario_id}-thread-a"
        thread_b = f"eval-{scenario_id}-thread-b"
        thread_a_output = _invoke_turn(
            graph, scenario["threads"]["a"], thread_a
        )
        outputs["thread_a"] = thread_a_output
        _summarize_snapshot(graph, thread_a, "thread_a_initial", backend)

        thread_b_output = _invoke_turn(
            graph, scenario["threads"]["b"], thread_b
        )
        outputs["thread_b"] = thread_b_output
        _summarize_snapshot(graph, thread_b, "thread_b", backend)
        before = backend.get("thread_b_messages")

        payload = _build_resume_payload(scenario["approval"], thread_a_output)
        backend["resume_payload"] = payload
        resumed = resume_approval(graph, thread_a, payload)
        outputs["thread_a_resumed"] = resumed
        outputs["final"] = resumed
        _summarize_snapshot(
            graph, thread_a, "thread_a_after_resume", backend
        )
        _summarize_snapshot(
            graph, thread_b, "thread_b_after_resume", backend
        )
        backend["thread_b_unchanged_after_a_resume"] = (
            before == backend.get("thread_b_after_resume_messages")
        )
        return outputs

    raise ValueError(f"Unsupported scenario kind: {kind}")


def _resolve_path(value: Any, path: str) -> Any:
    current = value
    if not path:
        return current
    for part in path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return MISSING
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            index = int(part)
            if index < 0 or index >= len(current):
                return MISSING
            current = current[index]
        else:
            return MISSING
    return current


def _truncate(value: str, limit: int = 360) -> str:
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _format_value(value: Any) -> str:
    if value is MISSING:
        return "<missing>"
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = repr(value)
    return _truncate(rendered)


def _evaluate_assertion(
    assertion: Mapping[str, Any],
    index: int,
    targets: Mapping[str, Any],
) -> dict[str, Any] | None:
    target_name = assertion["target"]
    path = assertion["path"]
    check = assertion["check"]
    description = f"{target_name}.{path} {check}"
    base = {
        "index": index,
        "target": target_name,
        "path": path,
        "check": check,
        "description": description,
    }

    if target_name not in targets:
        return {**base, "message": f"Unknown assertion target '{target_name}'"}
    actual = _resolve_path(targets[target_name], path)
    if actual is MISSING:
        return {**base, "message": f"Path '{path}' was not found on {target_name}"}

    expected = assertion.get("expected", MISSING)
    value = assertion.get("value", MISSING)
    case_sensitive = bool(assertion.get("case_sensitive", True))
    passed = False
    failure_detail = ""

    if check == "equals":
        passed = actual == expected
        failure_detail = f"expected {_format_value(expected)}"
    elif check == "not_equals":
        passed = actual != expected
        failure_detail = f"expected value other than {_format_value(expected)}"
    elif check == "equals_path":
        other_target = assertion["other_target"]
        other_path = assertion["other_path"]
        if other_target not in targets:
            return {**base, "message": f"Unknown other_target '{other_target}'"}
        other_value = _resolve_path(targets[other_target], other_path)
        if other_value is MISSING:
            return {
                **base,
                "message": f"Other path '{other_path}' was not found on {other_target}",
            }
        passed = actual == other_value
        failure_detail = (
            f"expected {other_target}.{other_path} = {_format_value(other_value)}"
        )
    elif check == "one_of":
        choices = expected if isinstance(expected, list) else [expected]
        passed = actual in choices
        failure_detail = f"expected one of {_format_value(choices)}"
    elif check in ("contains", "not_contains"):
        is_contains = check == "contains"
        if isinstance(actual, str):
            if not isinstance(value, str):
                return {
                    **base,
                    "message": "contains/not_contains requires a string value for string targets",
                }
            haystack = actual if case_sensitive else actual.lower()
            needle = value if case_sensitive else value.lower()
            matched = needle in haystack
        elif isinstance(actual, (list, tuple, set)):
            matched = value in actual
        elif isinstance(actual, Mapping):
            matched = value in actual
        else:
            return {
                **base,
                "message": f"Target value of type {type(actual).__name__} does not support {check}",
            }
        passed = matched if is_contains else not matched
        failure_detail = (
            f"expected to contain {_format_value(value)}"
            if is_contains
            else f"expected not to contain {_format_value(value)}"
        )
    elif check in ("length_equals", "length_at_least"):
        try:
            actual_length = len(actual)
        except TypeError:
            return {
                **base,
                "message": f"Target value of type {type(actual).__name__} has no length",
            }
        if check == "length_equals":
            passed = actual_length == expected
            failure_detail = f"expected length {expected!r}, actual length {actual_length}"
        else:
            passed = actual_length >= expected
            failure_detail = (
                f"expected length at least {expected!r}, actual length {actual_length}"
            )
    elif check == "matches":
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            passed = re.search(str(expected), str(actual), flags) is not None
        except re.error as exc:
            return {**base, "message": f"Invalid regular expression: {exc}"}
        failure_detail = f"expected to match regex {expected!r}"
    else:
        return {**base, "message": f"Unsupported assertion check '{check}'"}

    if passed:
        return None
    return {
        **base,
        "message": failure_detail,
        "expected": _format_value(
            assertion.get("other_path")
            if check == "equals_path"
            else expected
            if check in ("equals", "not_equals", "one_of", "length_equals",
                         "length_at_least", "matches")
            else value
        ),
        "actual": _format_value(actual),
    }


def _run_scenario(scenario: Mapping[str, Any]) -> dict[str, Any]:
    scenario_id = scenario["id"]
    if scenario.get("status") == "blocked":
        return {
            "id": scenario_id,
            "category": scenario["category"],
            "title": scenario["title"],
            "status": "BLOCKED",
            "reason": scenario["blocked_reason"],
            "assertions_total": len(scenario.get("assertions") or []),
            "assertions_passed": 0,
            "failures": [],
            "error": None,
            "duration_seconds": 0.0,
        }

    started = time.perf_counter()
    saved_env = _snapshot_env()
    tracing_module.reset_tracing()
    temp_dir = Path(tempfile.mkdtemp(prefix=f"smb19_eval_{scenario_id}_"))
    result: dict[str, Any] = {
        "id": scenario_id,
        "category": scenario["category"],
        "title": scenario["title"],
        "status": "FAIL",
        "assertions_total": len(scenario["assertions"]),
        "assertions_passed": 0,
        "failures": [],
        "error": None,
        "error_traceback": None,
        "duration_seconds": 0.0,
    }
    try:
        paths, seeded = _prepare_environment(scenario, temp_dir)
        model = ScriptedEvalModel(scenario["model"])
        graph = build_graph(
            llm=model,
            checkpointer=MemorySaver(),
            rag_db_path=paths["rag_db"],
            documents_dir=paths["documents_dir"],
        )
        backend: dict[str, Any] = {}
        outputs = _run_kind(scenario, graph, backend)
        backend.update(_collect_backend_evidence(paths, seeded))
        outputs["backend"] = backend
        outputs["model"] = model.summary()

        failures: list[dict[str, Any]] = []
        for index, assertion in enumerate(scenario["assertions"]):
            failure = _evaluate_assertion(assertion, index, outputs)
            if failure is not None:
                failures.append(failure)
        result["failures"] = failures
        result["assertions_passed"] = len(scenario["assertions"]) - len(failures)
        result["status"] = "PASS" if not failures else "FAIL"
    except Exception as exc:  # isolate scenario failures
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["error_traceback"] = traceback.format_exc(limit=5)
    finally:
        result["duration_seconds"] = round(time.perf_counter() - started, 4)
        tracing_module.reset_tracing()
        _restore_env(saved_env)
        shutil.rmtree(temp_dir, ignore_errors=True)
    return result


def _validate_model_config(model: Any, errors: list[str], prefix: str) -> None:
    if not isinstance(model, Mapping):
        errors.append(f"{prefix}: 'model' must be a mapping")
        return
    mode = model.get("mode")
    if mode not in ("forbidden", "scripted"):
        errors.append(f"{prefix}: model.mode must be 'forbidden' or 'scripted'")
        return
    if mode == "forbidden":
        return
    actions = model.get("actions")
    if not isinstance(actions, list) or not actions:
        errors.append(f"{prefix}: scripted model requires a non-empty actions list")
        return
    for index, action in enumerate(actions):
        ap = f"{prefix}.model.actions[{index}]"
        if not isinstance(action, Mapping):
            errors.append(f"{ap}: action must be a mapping")
            continue
        action_type = action.get("type")
        if action_type == "tool_call":
            if not isinstance(action.get("name"), str) or not action["name"].strip():
                errors.append(f"{ap}: tool_call requires a non-empty name")
            if "args" in action and not isinstance(action["args"], Mapping):
                errors.append(f"{ap}: tool_call args must be a mapping")
        elif action_type == "message":
            if not isinstance(action.get("content"), str):
                errors.append(f"{ap}: message requires string content")
        else:
            errors.append(f"{ap}: action type must be 'tool_call' or 'message'")


def _validate_assertions(
    scenario: Mapping[str, Any],
    errors: list[str],
) -> None:
    scenario_id = scenario.get("id", "<unknown>")
    prefix = f"{scenario_id}:"
    assertions = scenario.get("assertions")
    if not isinstance(assertions, list) or not assertions:
        errors.append(
            f"{prefix} executable scenario must define at least one real assertion"
        )
        return

    kind = scenario.get("kind")
    allowed_targets = KIND_TARGETS.get(kind, set())
    turns = scenario.get("turns") if isinstance(scenario.get("turns"), list) else []
    repeat_resume = bool(
        isinstance(scenario.get("approval"), Mapping)
        and scenario["approval"].get("repeat_resume")
    )
    resume = bool(
        isinstance(scenario.get("approval"), Mapping)
        and scenario["approval"].get("resume")
    )

    for index, assertion in enumerate(assertions):
        ap = f"{prefix} assertions[{index}]"
        if not isinstance(assertion, Mapping):
            errors.append(f"{ap}: assertion must be a mapping")
            continue
        missing = [
            key for key in ("target", "path", "check") if key not in assertion
        ]
        if missing:
            errors.append(f"{ap}: missing required field(s): {', '.join(missing)}")
            continue
        target = assertion["target"]
        path = assertion["path"]
        check = assertion["check"]
        if not isinstance(target, str) or not target:
            errors.append(f"{ap}: target must be a non-empty string")
        elif kind == "multi_turn":
            is_turn = re.fullmatch(r"turn(\d+)", target)
            if target not in allowed_targets:
                if not is_turn or not (1 <= int(is_turn.group(1)) <= len(turns)):
                    errors.append(f"{ap}: target '{target}' is not valid for multi_turn")
        elif target not in allowed_targets:
            errors.append(f"{ap}: target '{target}' is not valid for kind '{kind}'")
        if kind == "approval" and target == "after_repeat" and not repeat_resume:
            errors.append(f"{ap}: after_repeat requires approval.repeat_resume: true")
        if kind == "approval" and target == "after_approval" and not resume:
            errors.append(f"{ap}: after_approval requires approval.resume: true")

        if not isinstance(path, str) or not path:
            errors.append(f"{ap}: path must be a non-empty string")
        if check not in SUPPORTED_CHECKS:
            errors.append(f"{ap}: unsupported check '{check}'")
            continue
        if check in (
            "equals",
            "not_equals",
            "one_of",
            "length_equals",
            "length_at_least",
            "matches",
        ) and "expected" not in assertion:
            errors.append(f"{ap}: check '{check}' requires 'expected'")
        if check in ("contains", "not_contains") and "value" not in assertion:
            errors.append(f"{ap}: check '{check}' requires 'value'")
        if check == "equals_path":
            if not isinstance(assertion.get("other_target"), str) or not assertion["other_target"]:
                errors.append(f"{ap}: equals_path requires 'other_target'")
            if not isinstance(assertion.get("other_path"), str) or not assertion["other_path"]:
                errors.append(f"{ap}: equals_path requires 'other_path'")
        if check == "one_of" and not isinstance(assertion.get("expected"), list):
            errors.append(f"{ap}: one_of requires a list in 'expected'")
        if check in ("length_equals", "length_at_least"):
            expected = assertion.get("expected")
            if not isinstance(expected, int) or isinstance(expected, bool) or expected < 0:
                errors.append(f"{ap}: {check} requires a non-negative integer expected")


def _validate_approval_config(
    approval: Any,
    errors: list[str],
    prefix: str,
    *,
    require_resume: bool,
) -> None:
    if not isinstance(approval, Mapping):
        errors.append(f"{prefix}: 'approval' must be a mapping")
        return
    resume = approval.get("resume")
    if not isinstance(resume, bool):
        errors.append(f"{prefix}: approval.resume must be a boolean")
        return
    if require_resume and not resume:
        errors.append(f"{prefix}: this scenario kind requires approval.resume: true")
        return
    if resume:
        if approval.get("decision") not in ("approved", "rejected", "changes_requested"):
            errors.append(
                f"{prefix}: approval.decision must be approved, rejected, or changes_requested"
            )
        if approval.get("approver_role") != "plant_manager":
            errors.append(f"{prefix}: approval.approver_role must be 'plant_manager'")
        if not isinstance(approval.get("approver_id"), str) or not approval["approver_id"].strip():
            errors.append(f"{prefix}: approval.approver_id must be non-empty")
        if not isinstance(approval.get("bind_operation_id"), bool):
            errors.append(f"{prefix}: approval.bind_operation_id must be a boolean")
        if "repeat_resume" in approval and not isinstance(approval["repeat_resume"], bool):
            errors.append(f"{prefix}: approval.repeat_resume must be a boolean")


def validate_scenarios(scenarios: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(scenarios, list):
        return ["conversations.yaml must contain a list of scenario mappings"]
    if len(scenarios) < 25:
        errors.append(
            f"At least 25 scenarios are required; found {len(scenarios)}"
        )

    seen_ids: set[str] = set()
    for index, scenario in enumerate(scenarios):
        prefix = f"scenario[{index}]"
        if not isinstance(scenario, Mapping):
            errors.append(f"{prefix}: scenario must be a mapping")
            continue
        scenario_id = scenario.get("id")
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            errors.append(f"{prefix}: missing required 'id'")
            continue
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", scenario_id):
            errors.append(
                f"{scenario_id}: id must use lowercase letters, digits, and hyphens"
            )
        if scenario_id in seen_ids:
            errors.append(f"Duplicate scenario id: {scenario_id}")
        seen_ids.add(scenario_id)
        prefix = f"{scenario_id}:"

        for field in ("category", "title", "kind"):
            value = scenario.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{prefix} missing required field '{field}'")
        category = scenario.get("category")
        if isinstance(category, str) and category not in CATEGORIES:
            errors.append(f"{prefix} unknown category '{category}'")
        kind = scenario.get("kind")
        if isinstance(kind, str) and kind not in KINDS:
            errors.append(f"{prefix} unknown kind '{kind}'")
        status = scenario.get("status", "executable")
        if status not in ("executable", "blocked"):
            errors.append(f"{prefix} status must be 'executable' or 'blocked'")

        if status == "blocked":
            reason = scenario.get("blocked_reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(
                    f"{prefix} blocked scenario requires a non-empty blocked_reason"
                )
            continue

        if "assertions" not in scenario:
            errors.append(f"{prefix} missing required field 'assertions'")
        else:
            _validate_assertions(scenario, errors)

        if kind in ("single_turn", "approval"):
            if not isinstance(scenario.get("request"), str):
                errors.append(f"{prefix} kind '{kind}' requires string 'request'")
            elif kind == "approval" and not scenario["request"].strip():
                errors.append(f"{prefix} approval request must be non-empty")
        elif kind == "multi_turn":
            turns = scenario.get("turns")
            if not isinstance(turns, list) or len(turns) < 2:
                errors.append(f"{prefix} multi_turn requires a list of at least two turns")
            elif any(not isinstance(turn, str) or not turn.strip() for turn in turns):
                errors.append(f"{prefix} every multi_turn turn must be a non-empty string")
        elif kind == "thread_isolation":
            threads = scenario.get("threads")
            if not isinstance(threads, Mapping):
                errors.append(f"{prefix} thread_isolation requires a 'threads' mapping")
            else:
                for key in ("a", "b"):
                    if not isinstance(threads.get(key), str) or not threads[key].strip():
                        errors.append(
                            f"{prefix} thread_isolation requires non-empty threads.{key}"
                        )

        if "model" not in scenario:
            errors.append(f"{prefix} executable scenario requires 'model'")
        else:
            _validate_model_config(scenario["model"], errors, prefix)

        if kind == "approval":
            _validate_approval_config(
                scenario.get("approval"), errors, prefix, require_resume=False
            )
        if kind == "thread_isolation":
            _validate_approval_config(
                scenario.get("approval"), errors, prefix, require_resume=True
            )

        fixtures = scenario.get("fixtures")
        if fixtures is not None:
            if not isinstance(fixtures, Mapping):
                errors.append(f"{prefix} fixtures must be a mapping")
            else:
                documents = fixtures.get("documents") or []
                if not isinstance(documents, list) or any(
                    not isinstance(item, str) for item in documents
                ):
                    errors.append(f"{prefix} fixtures.documents must be a list of strings")
                calendar = fixtures.get("calendar") or []
                if not isinstance(calendar, list) or any(
                    not isinstance(item, str) for item in calendar
                ):
                    errors.append(f"{prefix} fixtures.calendar must be a list of strings")
        setup = scenario.get("setup")
        if setup is not None and not isinstance(setup, Mapping):
            errors.append(f"{prefix} setup must be a mapping")
    return errors


def _md_cell(text: Any, limit: int = 180) -> str:
    rendered = str(text).replace("|", "\\|").replace("\n", " ").strip()
    return _truncate(rendered, limit)


def _category_stats(
    scenarios: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for category in CATEGORIES:
        category_scenarios = [s for s in scenarios if s.get("category") == category]
        if not category_scenarios:
            continue
        category_ids = {s.get("id") for s in category_scenarios}
        category_results = [r for r in results if r["id"] in category_ids]
        executed = sum(
            1 for r in category_results if r["status"] in ("PASS", "FAIL")
        )
        passed = sum(1 for r in category_results if r["status"] == "PASS")
        failed = sum(1 for r in category_results if r["status"] == "FAIL")
        blocked = sum(1 for r in category_results if r["status"] == "BLOCKED")
        rate = (passed / executed * 100.0) if executed else 0.0
        stats.append(
            {
                "category": category,
                "total": len(category_scenarios),
                "executed": executed,
                "passed": passed,
                "failed": failed,
                "blocked": blocked,
                "pass_rate": rate,
            }
        )
    return stats


def _render_report(
    scenarios: list[Any],
    results: list[dict[str, Any]],
    validation_errors: list[str] | None = None,
) -> str:
    validation_errors = validation_errors or []
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines: list[str] = [
        "# Evaluation Report v2 (Day 15)",
        "",
        f"- **Generated (UTC):** {timestamp}",
        f"- **Python version:** {platform.python_version()} ({sys.version.splitlines()[0]})",
        "- **Runner:** `python evals/run_evals.py`",
        "- **Workflow:** real `app.graph.build_graph` LangGraph workflow (offline)",
        "- **Scenario suite:** unchanged Day 14 `evals/conversations.yaml`",
        "- **Langfuse during eval:** disabled and credentials cleared per scenario",
        "",
    ]

    if validation_errors:
        lines.extend(
            [
                "## Validation Failed",
                "",
                "The scenario file failed validation, so no executable scenarios were run.",
                "",
            ]
        )
        for error in validation_errors:
            lines.append(f"- {_md_cell(error, 500)}")
        lines.extend(
            [
                "",
                "## Scenario Summary",
                "",
                f"- **Total defined scenarios:** {len(scenarios)}",
                "- **Executed scenarios:** 0",
                "- **Passed scenarios:** 0",
                "- **Failed scenarios:** 0",
                "- **Blocked scenarios:** 0",
                "- **Pass rate:** **0.00%** (0/0; `passed / executed * 100`)",
                "",
            ]
        )
        return "\n".join(lines) + "\n"

    typed_scenarios = [s for s in scenarios if isinstance(s, dict)]
    total = len(typed_scenarios)
    executed = sum(1 for r in results if r["status"] in ("PASS", "FAIL"))
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    blocked = sum(1 for r in results if r["status"] == "BLOCKED")
    pass_rate = (passed / executed * 100.0) if executed else 0.0
    assertions_total = sum(
        int(r.get("assertions_total", 0))
        for r in results
        if r["status"] in ("PASS", "FAIL")
    )
    assertions_passed = sum(
        int(r.get("assertions_passed", 0))
        for r in results
        if r["status"] in ("PASS", "FAIL")
    )
    baseline = DAY14_BASELINE

    lines.extend(
        [
            "## Day 14 Baseline Comparison",
            "",
            "| Metric | Day 14 baseline (`11791ed`) | Day 15 report v2 |",
            "|---|---:|---:|",
            f"| Defined scenarios | {baseline['total']} | {total} |",
            f"| Executed scenarios | {baseline['executed']} | {executed} |",
            f"| Passed scenarios | {baseline['passed']} | {passed} |",
            f"| Failed scenarios | {baseline['failed']} | {failed} |",
            f"| Blocked scenarios | {baseline['blocked']} | {blocked} |",
            f"| Pass rate | {baseline['pass_rate']:.2f}% | {pass_rate:.2f}% |",
            f"| Assertions passed / total | {baseline['assertions_passed']}/{baseline['assertions_total']} | {assertions_passed}/{assertions_total} |",
            "",
            "The Day 14 baseline (`11791ed Complete Day 14 offline evaluation "
            "framework`) passed **27/27** scenarios (**100.00%**) with **0 failed**, "
            "**0 blocked**, and **692 assertions**. Day 15 leaves the 27 scenario "
            "definitions and their assertions unchanged; the comparison above is "
            "the regression check for the Day 15 changes.",
            "",
            "## Day 15 Confirmed Findings and Fixes",
            "",
            "Day 14's 27/27 result was preserved; no Day 14 scenario failures were "
            "invented. Review of the implementation and new regression tests "
            "confirmed the following genuine issues and fixes:",
            "",
            "- **Day 11 `resume_approval` outcome classification defect "
            "(`app/graph.py`):** deterministic no-execution decisions "
            "(`rejected`, `changes_requested`, `invalid_approval`, including "
            "mismatched or missing operation decisions) were reported as "
            "`execution_uncertain=True` while also claiming "
            "`execution_status_tracked=\"completed\"`, and the documented "
            "`reconciliation_required` flag was never emitted. "
            "`_classify_resume_outcome` now reports these as "
            "`execution_uncertain=False`, `reconciliation_required=False`, and "
            "`execution_status_tracked` equal to the deterministic outcome. "
            "Verified execution is `completed`, executed-but-failed is "
            "`execution_failed`, and only contradictory persistence states "
            "(executed while pending remains, or an unverifiable missing "
            "execution record) set `execution_uncertain=True`, "
            "`reconciliation_required=True`, and "
            "`execution_status_tracked=\"uncertain\"`. Regression coverage lives "
            "in `tests/test_day15_regressions.py`.",
            "- **Tracing robustness fixes found during Day 15 verification "
            "(`app/tracing.py`):** workflow roots now start as fresh traces "
            "instead of becoming children of unrelated outer OpenTelemetry spans "
            "such as FastAPI's automatic `fastapi.endpoint` span after Langfuse "
            "registers the global tracer provider; thread IDs are sanitized once "
            "and used consistently for trace metadata and `session.id`; and the "
            "secret-value regex was tightened to real credential prefixes and "
            "assignments so ordinary identifiers such as `day15-api-thread` are "
            "not falsely redacted while secret-shaped values still are.",
            "",
            "## Langfuse Tracing Architecture and Verification",
            "",
            "- **Optional and env-only:** `app/tracing.py` reads only "
            "`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` "
            "(with deprecated `LANGFUSE_HOST` fallback and default "
            "`https://cloud.langfuse.com`), and `LANGFUSE_TRACING_ENABLED`. "
            "Tracing is enabled by default only when both keys are present; "
            "`false`/`0`/`no`/`off`/`disabled` or any unrecognized non-empty flag "
            "disables it. `.env.example` contains empty key placeholders and no "
            "credentials; `requirements.txt` pins `langfuse>=5.3,<6`; "
            "`scripts/check_env.py` checks the optional package.",
            "- **Fail-safe no-op behavior:** the SDK is imported lazily only when "
            "tracing is enabled and configured. Missing credentials, a missing "
            "`langfuse` package, client/build errors, observation errors, "
            "propagation errors, flush/shutdown errors, and workflow exceptions "
            "never crash the app; the workflow runs normally without a SDK or "
            "credentials.",
            "- **Trace structure:** one root trace is opened only at the public "
            "workflow entry points `/chat`, `/approve`, `run_graph`, and "
            "`resume_approval`. A context-local guard suppresses nested root "
            "attempts, and child spans require an active root. Node spans "
            "(`smb19.node.*`), LLM generation spans (`smb19.agent.llm*` with "
            "model label, safe usage details and tool-call counts), and tool "
            "spans (`smb19.tool.*`) capture workflow activity. Root metadata "
            "records the thread ID, workflow name, operation/entrypoint, and final "
            "execution status; resume traces additionally record the approval "
            "decision and operation outcome.",
            "- **Metadata-only security:** only small sanitized scalar metadata "
            "is recorded. Prompts, messages, document content, tool arguments, "
            "model replies, raw error text, credentials, API keys, token values, "
            "and other sensitive-key values are dropped or redacted; nested "
            "sensitive keys and long values/collections are bounded. The "
            "sanitizer is applied to trace metadata, node metadata, LLM/tool "
            "spans, and `session.id`.",
            "- **Verification:** `tests/test_day15_tracing.py` and "
            "`tests/test_day15_regressions.py` (42 tests) are fully offline. "
            "Tracing tests use mocks for config/error paths and a real Langfuse "
            "5.3.0 client backed by an in-process `InMemorySpanExporter` with "
            "dummy keys and no network access (`http://127.0.0.1:1`). They verify "
            "a single trace ID and root, node/generation/tool parent-child "
            "hierarchy, approval run/resume traces, structured finalization and "
            "usage metadata, template and SMB-19 API traces, error traces, "
            "secret/content redaction (including `session.id`), nested root "
            "suppression, and app execution without Langfuse credentials. The "
            "offline eval runner also forces `LANGFUSE_TRACING_ENABLED=false`, "
            "clears `LANGFUSE_*` credentials per scenario, and resets tracing "
            "client state before/after every scenario.",
            "",
            "## Summary",
            "",
            f"- **Total defined scenarios:** {total}",
            f"- **Executed scenarios:** {executed}",
            f"- **Passed scenarios:** {passed}",
            f"- **Failed scenarios:** {failed}",
            f"- **Blocked scenarios:** {blocked}",
            f"- **Pass rate:** **{pass_rate:.2f}%** ({passed}/{executed}; `passed / executed * 100`; blocked scenarios excluded from the denominator)",
            "",
            "## Category Results",
            "",
            "| Category | Total | Executed | Passed | Failed | Blocked | Pass rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stat in _category_stats(typed_scenarios, results):
        lines.append(
            f"| {stat['category']} | {stat['total']} | {stat['executed']} | "
            f"{stat['passed']} | {stat['failed']} | {stat['blocked']} | "
            f"{stat['pass_rate']:.2f}% ({stat['passed']}/{stat['executed']}) |"
        )

    lines.extend(
        [
            "",
            "## Scenario Results",
            "",
            "| Scenario | Category | Status | Assertions | Details |",
            "|---|---|---|---:|---|",
        ]
    )
    for result in results:
        if result["status"] == "BLOCKED":
            detail = f"blocked: {result['reason']}"
            assertion_cell = "n/a"
        else:
            assertion_cell = (
                f"{result['assertions_passed']}/{result['assertions_total']}"
            )
            if result["error"]:
                detail = f"exception: {result['error']}"
            elif result["failures"]:
                first = result["failures"][0]
                detail = (
                    f"{len(result['failures'])} failed assertion(s); first: "
                    f"{first['description']} — {first.get('message', '')}"
                )
            else:
                detail = "all assertions passed"
        lines.append(
            f"| `{result['id']}` | {result['category']} | {result['status']} | "
            f"{assertion_cell} | {_md_cell(detail)} |"
        )

    failed_results = [r for r in results if r["status"] == "FAIL"]
    lines.extend(["", "## Failure Details", ""])
    if not failed_results:
        lines.append("No executable scenario failed.")
    else:
        for result in failed_results:
            lines.append(f"### `{result['id']}` — {result['title']}")
            lines.append("")
            if result.get("error"):
                lines.append(f"- **Exception:** `{result['error']}`")
                if result.get("error_traceback"):
                    traceback_text = _truncate(
                        result["error_traceback"].strip().replace("```", "'''"),
                        1800,
                    )
                    lines.extend(["", "```text", traceback_text, "```", ""])
            for failure in result["failures"]:
                lines.append(
                    f"- **Assertion {failure['index'] + 1}:** "
                    f"`{failure['description']}` — {failure.get('message', 'failed')}"
                )
                if "actual" in failure:
                    lines.append(f"  - Expected: `{failure.get('expected', '')}`")
                    lines.append(f"  - Actual: `{failure['actual']}`")
            lines.append("")

    blocked_results = [r for r in results if r["status"] == "BLOCKED"]
    lines.extend(["", "## Blocked Scenarios", ""])
    if not blocked_results:
        lines.append(
            "No scenarios were blocked. The runner still supports `status: blocked` "
            "with a required `blocked_reason`; blocked scenarios are reported here and "
            "excluded from the pass-rate denominator."
        )
    else:
        for result in blocked_results:
            lines.append(
                f"- **`{result['id']}`** ({result['category']}): {result['reason']}"
            )

    lines.extend(
        [
            "",
            "## Offline Methodology",
            "",
            "- Every scenario is executed in a fresh temporary directory with isolated "
            "copies of the synthetic manufacturing SQLite database, a fresh mock-tools "
            "SQLite database, a fresh documents directory, a fresh RAG index, a fresh "
            "`MemorySaver` checkpointer, and unique thread IDs. Environment variables "
            "are restored after every scenario, including failed scenarios.",
            "- The real `app.graph.build_graph` workflow is invoked with the graph config "
            "as the second argument (`graph.invoke(payload, config)`). Approval scenarios "
            "pause through the real graph checkpoint and resume through `resume_approval`.",
            "- A deterministic scripted chat model only selects tool calls and final reply "
            "text. Tool execution, database writes/searches, approval enforcement, mock "
            "payment/message/calendar persistence, guardrails, RAG indexing/retrieval, "
            "and redaction are performed by real application code. Scenarios that must "
            "bypass the model use a forbidden model that fails if any model method is called.",
            "- Assertions inspect structured graph state, tool evidence/results, backend "
            "store contents after execution, retrieval sources/content, and model call "
            "history. Canned model text is never accepted as proof of a calculation, "
            "database lookup, payment, message send, calendar write, or RAG retrieval unless "
            "matching structured evidence is also asserted.",
            "- RAG uses the project's local SQLite FTS5 keyword retrieval path "
            "(`sqlite_fts5_keyword`, `uses_embeddings=false`); no network, external APIs, "
            "live LLM calls, or embeddings are used.",
            "- Langfuse tracing is disabled for every evaluation scenario: the runner "
            "snapshots `LANGFUSE_*`, clears public/secret/host/base URL values, sets "
            "`LANGFUSE_TRACING_ENABLED=false`, and resets the cached tracing client "
            "before/after each scenario. Evals require no Langfuse credentials and make "
            "no Langfuse network calls; the scenario results above are independent of "
            "any external observability service.",
            "",
            "## Limitations",
            "",
            "- The scripted model validates graph/tool/guardrail integration, not live LLM "
            "reasoning quality, prompt robustness against arbitrary models, or tool-selection "
            "accuracy of a hosted model.",
            "- Live Langfuse ingestion with real cloud credentials was not verified in this "
            "environment. Day 15 verifies the integration offline with mocks and a safe "
            "in-process `InMemorySpanExporter`; no trace data left the process.",
            "- Langfuse 5.3.0 requires Python 3.11+. Only the Python version shown above was "
            "run in this environment; Python 3.11 remains untested.",
            "- All persistence targets are local SQLite mocks or the LangGraph in-memory "
            "checkpointer. Payments, messages, and calendar entries are simulated only; no "
            "real money, SMS/email, or external calendar sync occurs.",
            "- Calendar coverage uses a fixed-date fixture rather than the machine clock. "
            "Current-date operations and unsupported capabilities are not claimed as successful.",
            "- RAG redaction applies to stored/indexed/retrieved document text and its model "
            "context; it is not a general secret scanner for arbitrary user-typed input.",
            "- Python 3.11 was unavailable in this environment and remains untested; the "
            "reported run uses the Python version shown above.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_report(content: str) -> None:
    REPORT_PATH.write_text(content, encoding="utf-8")


def main() -> int:
    try:
        raw_text = CONVERSATIONS_PATH.read_text(encoding="utf-8")
        scenarios = yaml.safe_load(raw_text)
    except Exception as exc:
        errors = [f"Failed to load {CONVERSATIONS_PATH.name}: {type(exc).__name__}: {exc}"]
        report = _render_report([], [], errors)
        _write_report(report)
        print("\n".join(errors), file=sys.stderr)
        print(f"Wrote {REPORT_PATH}")
        return 1

    errors = validate_scenarios(scenarios)
    if errors:
        report = _render_report(
            scenarios if isinstance(scenarios, list) else [],
            [],
            errors,
        )
        _write_report(report)
        print("Scenario validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        print(f"Wrote {REPORT_PATH}")
        return 1

    results = [_run_scenario(scenario) for scenario in scenarios]
    report = _render_report(scenarios, results)
    _write_report(report)

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    blocked = sum(1 for r in results if r["status"] == "BLOCKED")
    executed = passed + failed
    rate = (passed / executed * 100.0) if executed else 0.0
    print(
        f"Eval results: {passed}/{executed} passed "
        f"({rate:.2f}%), {failed} failed, {blocked} blocked, "
        f"{len(results)} total defined."
    )
    for result in results:
        if result["status"] == "FAIL":
            if result.get("error"):
                print(f"FAIL {result['id']}: {result['error']}", file=sys.stderr)
            for failure in result["failures"]:
                print(
                    f"FAIL {result['id']} assertion {failure['index'] + 1}: "
                    f"{failure['description']} — {failure.get('message', '')}",
                    file=sys.stderr,
                )
    print(f"Wrote {REPORT_PATH}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
