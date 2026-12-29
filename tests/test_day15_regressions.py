"""Day 15 regression tests for the confirmed Day 11 resume-approval defect.

Confirmed defect: deterministic outcomes (rejected, changes_requested,
invalid_approval) were reported as ``execution_uncertain=True`` with
``execution_status_tracked="completed"``, and the documented
``reconciliation_required`` flag was never emitted.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.database import DB_PATH_ENV_VAR
from app.graph import (
    _classify_resume_outcome,
    build_graph,
    resume_approval,
    run_graph,
)
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.rag.retrieval import RAG_AUTO_INDEX_ENV_VAR, RAG_TOP_K_ENV_VAR
from app.rag.store import DOCUMENTS_DIR_ENV_VAR, RAG_DB_PATH_ENV_VAR
from app.tools.payment_tools import list_payments
from tests._day8_helpers import (
    ScriptedChatModel,
    assert_no_internal_leak,
    create_temp_smb19_db,
)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _paths(env: Any) -> dict[str, Path]:
    return {"rag_db_path": env.rag_db, "documents_dir": env.docs}


def _pause_for_tool(
    env: Any,
    thread_id: str,
    tool_name: str,
    args: Any,
    request: str,
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": tool_name, "args": args, "id": "call-day15"}],
            ),
            AIMessage(content="Follow-up after the blocked tool call."),
        ]
    )
    graph = build_graph(
        llm=fake, checkpointer=MemorySaver(), **_paths(env)
    )
    out = run_graph(request, thread_id=thread_id, graph=graph)
    assert out["execution_status"] == "awaiting_approval"
    assert out["pending_operation"]["tool_name"] == tool_name
    return graph, fake, out


def _pause_payment(
    env: Any, thread_id: str, reference: str = "INV-DAY15-001"
):
    return _pause_for_tool(
        env,
        thread_id,
        "create_simulated_payment",
        {
            "payee": "Acme Components (Fictional)",
            "amount_minor": 250000,
            "currency": "INR",
            "reference": reference,
        },
        f"Create a simulated payment for invoice {reference}.",
    )


def _approval(
    operation_id: str,
    *,
    decision: Any = "approved",
    approver_id: Any = "PM-DAY15",
    approver_role: Any = "plant_manager",
) -> dict[str, Any]:
    return {
        "decision": decision,
        "operation_id": operation_id,
        "approver_id": approver_id,
        "approver_role": approver_role,
    }


@pytest.mark.parametrize(
    ("decision", "expected_tracked", "expected_error_code"),
    [
        ("rejected", "rejected", "approval_rejected"),
        ("changes_requested", "changes_requested", "changes_requested"),
    ],
)
def test_rejected_and_changes_requested_are_deterministic_not_uncertain(
    env: Any,
    decision: str,
    expected_tracked: str,
    expected_error_code: str,
):
    thread_id = f"day15-{decision}"
    graph, fake, paused = _pause_payment(env, thread_id)
    operation_id = paused["pending_operation"]["operation_id"]

    out = resume_approval(
        graph, thread_id, _approval(operation_id, decision=decision)
    )

    assert out["execution_status"] == "error"
    assert out["approval_status"] == expected_tracked
    assert out["error"]["code"] == expected_error_code
    assert out["execution_uncertain"] is False
    assert out["reconciliation_required"] is False
    assert out["execution_status_tracked"] == expected_tracked
    assert out["pending_before_operation_id"] == operation_id
    assert out["pending_after_operation_id"] is None
    assert out["operation_execution_before"] is None
    assert out["operation_execution_after"]["executed"] is False
    assert out["operation_execution_after"]["outcome"] == expected_tracked
    assert out["pending_operation"] is None
    assert out["approval_status"] != "approved"
    assert list_payments()["data"]["count"] == 0
    assert fake.invoke_calls == 1
    assert_no_internal_leak(str(out))


def test_invalid_approval_resume_is_deterministic_not_uncertain(env: Any):
    thread_id = "day15-invalid-approval"
    graph, fake, paused = _pause_payment(env, thread_id)
    operation_id = paused["pending_operation"]["operation_id"]

    missing_decision = resume_approval(graph, thread_id)

    assert missing_decision["execution_status"] == "needs_approval"
    assert missing_decision["approval_status"] == "invalid"
    assert missing_decision["error"]["code"] == "invalid_approval"
    assert missing_decision["approval_feedback"]["reason"] == "missing_decision"
    assert missing_decision["execution_uncertain"] is False
    assert missing_decision["reconciliation_required"] is False
    assert missing_decision["execution_status_tracked"] == "invalid_approval"
    assert missing_decision["pending_before_operation_id"] == operation_id
    assert missing_decision["pending_after_operation_id"] is None
    assert missing_decision["operation_execution_after"]["executed"] is False
    assert (
        missing_decision["operation_execution_after"]["outcome"]
        == "invalid_approval"
    )
    assert missing_decision["pending_operation"] is None
    assert list_payments()["data"]["count"] == 0
    assert fake.invoke_calls == 1


def test_mismatched_operation_approval_is_deterministic_not_uncertain(env: Any):
    thread_id = "day15-mismatch-approval"
    graph, fake, paused = _pause_payment(env, thread_id)
    operation_id = paused["pending_operation"]["operation_id"]

    out = resume_approval(
        graph,
        thread_id,
        _approval("op-0000000000000000", decision="approved"),
    )

    assert out["execution_status"] == "needs_approval"
    assert out["approval_status"] == "invalid"
    assert out["approval_feedback"]["reason"] == "operation_mismatch"
    assert out["execution_uncertain"] is False
    assert out["reconciliation_required"] is False
    assert out["execution_status_tracked"] == "invalid_approval"
    assert out["pending_before_operation_id"] == operation_id
    assert out["pending_after_operation_id"] is None
    assert out["pending_operation"] is None
    assert list_payments()["data"]["count"] == 0
    assert fake.invoke_calls == 1


def test_verified_approved_resume_is_completed_and_not_uncertain(env: Any):
    thread_id = "day15-approved"
    graph, fake, paused = _pause_payment(env, thread_id, "INV-DAY15-APPROVED")
    operation_id = paused["pending_operation"]["operation_id"]

    out = resume_approval(graph, thread_id, _approval(operation_id))

    assert out["execution_status"] == "completed"
    assert out["approval_status"] == "approved"
    assert out["execution_uncertain"] is False
    assert out["reconciliation_required"] is False
    assert out["execution_status_tracked"] == "completed"
    assert out["pending_before_operation_id"] == operation_id
    assert out["pending_after_operation_id"] is None
    assert out["operation_execution_after"]["executed"] is True
    assert out["operation_execution_after"]["ok"] is True
    assert out["operation_execution_after"]["outcome"] == "executed"
    payments = list_payments()["data"]
    assert payments["count"] == 1
    assert payments["records"][0]["payment_reference"] == "INV-DAY15-APPROVED"
    assert fake.invoke_calls == 1


def test_executed_but_failed_operation_is_deterministic_not_uncertain(env: Any):
    thread_id = "day15-send-fails"
    graph, fake, paused = _pause_for_tool(
        env,
        thread_id,
        "send_mock_message",
        {"message_id": "msg-day15-missing"},
        "Send the prepared mock message msg-day15-missing.",
    )
    operation_id = paused["pending_operation"]["operation_id"]

    out = resume_approval(graph, thread_id, _approval(operation_id))

    assert out["operation_execution"]["executed"] is True
    assert out["operation_execution"]["ok"] is False
    assert out["operation_execution"]["outcome"] == "execution_failed"
    assert out["execution_uncertain"] is False
    assert out["reconciliation_required"] is False
    assert out["execution_status_tracked"] == "execution_failed"
    assert out["pending_after_operation_id"] is None
    assert out["final_response"]["status"] == "not_found"
    assert fake.invoke_calls == 1


class _ResumeStubGraph:
    def __init__(
        self,
        before_values: dict[str, Any],
        after_values: dict[str, Any],
        result: Any,
    ) -> None:
        self.before_values = before_values
        self.after_values = after_values
        self.result = result
        self.invoked = False
        self.invoke_calls = 0

    def get_state(self, config: Any) -> Any:
        values = self.after_values if self.invoked else self.before_values
        return SimpleNamespace(values=values)

    def invoke(self, command: Any = None, config: Any = None) -> Any:
        self.invoke_calls += 1
        self.invoked = True
        return self.result


def test_contradictory_resume_state_requires_reconciliation():
    pending = {"operation_id": "op-contradiction", "status": "pending"}
    execution = {
        "operation_id": "op-contradiction",
        "executed": True,
        "ok": True,
        "outcome": "executed",
    }
    graph = _ResumeStubGraph(
        before_values={
            "pending_operation": dict(pending),
            "operation_execution": None,
        },
        after_values={
            "pending_operation": dict(pending),
            "operation_execution": dict(execution),
        },
        result={"execution_status": "completed"},
    )

    out = resume_approval(
        graph, "day15-contradiction", _approval("op-contradiction")
    )

    assert graph.invoke_calls == 1
    assert out["execution_uncertain"] is True
    assert out["reconciliation_required"] is True
    assert out["execution_status_tracked"] == "uncertain"
    assert out["pending_before_operation_id"] == "op-contradiction"
    assert out["pending_after_operation_id"] == "op-contradiction"
    assert out["operation_execution_before"] is None
    assert out["operation_execution_after"] == execution


def test_contradictory_execution_metadata_attribute_branch_requires_reconciliation():
    class _ObjectResult:
        def __init__(self) -> None:
            self.execution_metadata: dict[str, Any] = {}

    pending = {"operation_id": "op-attr"}
    result = _ObjectResult()
    graph = _ResumeStubGraph(
        before_values={"pending_operation": pending, "operation_execution": None},
        after_values={"pending_operation": None, "operation_execution": None},
        result=result,
    )

    out = resume_approval(graph, "day15-attr", _approval("op-attr"))

    assert out is result
    assert result.execution_metadata["execution_uncertain"] is True
    assert result.execution_metadata["reconciliation_required"] is True
    assert result.execution_metadata["execution_status_tracked"] == "uncertain"
    assert result.execution_metadata["pending_before_operation_id"] == "op-attr"
    assert result.execution_metadata["pending_after_operation_id"] is None


@pytest.mark.parametrize(
    ("result", "pending_before", "pending_after", "exec_after", "expected"),
    [
        # Verified execution with pending cleared -> completed.
        (
            {"execution_status": "completed"},
            {"operation_id": "op-a"},
            None,
            {"executed": True, "ok": True, "outcome": "executed"},
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "completed",
            },
        ),
        # Executed but failed -> deterministic execution_failed.
        (
            {"execution_status": "not_found"},
            {"operation_id": "op-a"},
            None,
            {"executed": True, "ok": False, "outcome": "execution_failed"},
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "execution_failed",
            },
        ),
        # Rejection / change request / invalid approval are deterministic.
        (
            {"execution_status": "error"},
            {"operation_id": "op-a"},
            None,
            {"executed": False, "ok": False, "outcome": "rejected"},
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "rejected",
            },
        ),
        (
            {"execution_status": "error"},
            {"operation_id": "op-a"},
            None,
            {"executed": False, "ok": False, "outcome": "changes_requested"},
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "changes_requested",
            },
        ),
        (
            {"execution_status": "needs_approval"},
            {"operation_id": "op-a"},
            None,
            {"executed": False, "ok": False, "outcome": "invalid_approval"},
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "invalid_approval",
            },
        ),
        # Executed with an unverified/unknown outcome -> reconciliation required.
        (
            {"execution_status": "completed"},
            {"operation_id": "op-a"},
            None,
            {"executed": True, "ok": True, "outcome": "mystery"},
            {
                "execution_uncertain": True,
                "reconciliation_required": True,
                "execution_status_tracked": "uncertain",
            },
        ),
        # Not executed but with an unknown non-deterministic outcome -> uncertain.
        (
            {"execution_status": "completed"},
            {"operation_id": "op-a"},
            None,
            {"executed": False, "ok": False, "outcome": "mystery"},
            {
                "execution_uncertain": True,
                "reconciliation_required": True,
                "execution_status_tracked": "uncertain",
            },
        ),
        # Executed while the pending record is still present -> contradiction.
        (
            {"execution_status": "completed"},
            {"operation_id": "op-a"},
            {"operation_id": "op-a"},
            {"executed": True, "ok": True, "outcome": "executed"},
            {
                "execution_uncertain": True,
                "reconciliation_required": True,
                "execution_status_tracked": "uncertain",
            },
        ),
        # Pending remains and nothing executed -> deterministic needs_approval.
        (
            {"execution_status": "needs_approval"},
            {"operation_id": "op-a"},
            {"operation_id": "op-a"},
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "needs_approval",
            },
        ),
        # Pending cleared without an execution record and a deterministic
        # malformed-pending error -> deterministic error.
        (
            {"execution_status": "error", "error": {"code": "invalid_pending_operation"}},
            {"operation_id": "op-a"},
            None,
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "error",
            },
        ),
        # Pending cleared without an execution record and an error status ->
        # deterministic error.
        (
            {"execution_status": "error"},
            {"operation_id": "op-a"},
            None,
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "error",
            },
        ),
        # Pending cleared without any execution record or error -> ambiguous.
        (
            {"execution_status": "completed"},
            {"operation_id": "op-a"},
            None,
            None,
            {
                "execution_uncertain": True,
                "reconciliation_required": True,
                "execution_status_tracked": "uncertain",
            },
        ),
        (
            {},
            {"operation_id": "op-a"},
            None,
            None,
            {
                "execution_uncertain": True,
                "reconciliation_required": True,
                "execution_status_tracked": "uncertain",
            },
        ),
        # No pending operation existed before resume -> report result status.
        (
            {"execution_status": "error", "final_response": {"status": "error"}},
            None,
            None,
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "error",
            },
        ),
        (
            {"execution_status": "completed", "final_response": {"status": "ok"}},
            None,
            None,
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "completed",
            },
        ),
        (
            {"__interrupt__": [{"value": {"type": "plant_manager_approval"}}]},
            None,
            None,
            None,
            {
                "execution_uncertain": False,
                "reconciliation_required": False,
                "execution_status_tracked": "awaiting_approval",
            },
        ),
    ],
)
def test_classify_resume_outcome_table(
    result: Any,
    pending_before: Any,
    pending_after: Any,
    exec_after: Any,
    expected: dict[str, Any],
):
    assert (
        _classify_resume_outcome(
            result, pending_before, pending_after, exec_after
        )
        == expected
    )
