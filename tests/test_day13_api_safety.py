"""Day 13 Phase 2A offline tests: approval and API safety edge cases."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

import app.api as api_module
from app.database import DB_PATH_ENV_VAR
from app.graph import (
    build_graph,
    build_template_graph,
    make_thread_config,
    resume_approval,
)
from app.llm import OfflineLLM
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.rag.retrieval import RAG_AUTO_INDEX_ENV_VAR, RAG_TOP_K_ENV_VAR
from app.rag.store import DOCUMENTS_DIR_ENV_VAR, RAG_DB_PATH_ENV_VAR
from app.tools.payment_tools import list_payments
from tests._day8_helpers import (
    ScriptedChatModel,
    assert_no_internal_leak,
    create_temp_smb19_db,
)

NO_PENDING_REPLY = (
    "No pending approval exists for this thread. No operation was executed."
)
PENDING_CHAT_DETAIL = (
    "A human approval decision is pending for this thread. Approve or reject it "
    "before sending another message."
)
OPERATION_REQUIRED_DETAIL = (
    "A pending simulated operation requires the matching operation_id. "
    "No operation was executed; the pending approval is unchanged."
)
OPERATION_MISMATCH_DETAIL = (
    "The supplied operation_id does not match the pending operation. "
    "No operation was executed; the pending approval is unchanged."
)
INSPECTION_ERROR_DETAIL = (
    "The workflow could not be inspected safely. No operation was executed."
)
REQUEST_FAILED_DETAIL = "The request could not be completed safely. Please try again."


def _thread(prefix: str) -> str:
    return f"day13-{prefix}-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def template_graph(monkeypatch):
    graph = build_template_graph(OfflineLLM(), checkpointer=MemorySaver())
    monkeypatch.setattr(api_module, "graph", graph)
    return graph


@pytest.fixture
def smb_env(tmp_path: Path, monkeypatch):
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
        db_path=db_path,
        tools_db=tools_db,
        docs=docs,
        rag_db=rag_db,
    )


def _payment_graph(env) -> tuple[Any, ScriptedChatModel]:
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
                            "reference": "INV-DAY13-001",
                            "description": "CNC tooling",
                        },
                        "id": "call-day13-payment",
                    }
                ],
            )
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=env.rag_db,
        documents_dir=env.docs,
    )
    return graph, fake


def _tool_messages(graph, thread_id: str) -> list[Any]:
    state = graph.get_state(make_thread_config(thread_id)).values
    return [message for message in state.get("messages", []) if message.type == "tool"]


class _FailingInvokeGraph:
    def __init__(self, inner, message: str):
        self.inner = inner
        self.message = message
        self.invoke_calls = 0
        self.update_calls = 0

    def get_graph(self):
        return self.inner.get_graph()

    def get_state(self, config):
        return self.inner.get_state(config)

    def update_state(self, config, values=None, as_node=None):
        self.update_calls += 1
        return self.inner.update_state(config, values, as_node=as_node)

    def invoke(self, *args, **kwargs):
        self.invoke_calls += 1
        raise RuntimeError(self.message)


class _InspectionGraph:
    def __init__(
        self,
        *,
        graph_error: bool = False,
        nodes: set[str] | None = None,
        state_error: bool = False,
        values: dict[str, Any] | None = None,
    ):
        self.graph_error = graph_error
        self.nodes = nodes if nodes is not None else set()
        self.state_error = state_error
        self.values = values if values is not None else {}
        self.invoke_calls = 0
        self.update_calls = 0

    def get_graph(self):
        if self.graph_error:
            raise RuntimeError("RuntimeError secret-token C:/secret")
        return SimpleNamespace(nodes={name: object() for name in self.nodes})

    def get_state(self, config):
        if self.state_error:
            raise RuntimeError("RuntimeError secret-token C:/secret")
        return SimpleNamespace(values=self.values, interrupts=(), tasks=())

    def update_state(self, *args, **kwargs):
        self.update_calls += 1
        raise AssertionError("update_state must not be called")

    def invoke(self, *args, **kwargs):
        self.invoke_calls += 1
        raise AssertionError("invoke must not be called")


class _ExplodingResumeGraph:
    def invoke(self, *args, **kwargs):
        raise RuntimeError("RuntimeError secret-token C:/secret")


def test_template_pending_reply_reject_clears_state_and_blocks_replacement_chat(
    template_graph,
):
    client = TestClient(api_module.app)
    thread_id = _thread("template-reject")

    pending = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "send Asha: meeting at 5"},
    )
    assert pending.status_code == 200
    pending_body = pending.json()
    assert pending_body["pending_action"]["name"] == "send_message"
    assert pending_body["reply"].strip()
    assert "(demo) message to Asha" not in pending_body["reply"]

    config = make_thread_config(thread_id)
    before = template_graph.get_state(config)
    human_before = [
        message for message in before.values["messages"] if message.type == "human"
    ]
    assert before.values["pending_action"]["name"] == "send_message"

    blocked = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "A new message must not silently cancel the pending approval.",
        },
    )
    assert blocked.status_code == 409
    assert blocked.json() == {"detail": PENDING_CHAT_DETAIL}
    after_blocked = template_graph.get_state(config)
    assert after_blocked.values["pending_action"] == before.values["pending_action"]
    human_after = [
        message
        for message in after_blocked.values["messages"]
        if message.type == "human"
    ]
    assert len(human_after) == len(human_before) == 1

    rejected = client.post(
        "/approve", json={"thread_id": thread_id, "approve": False}
    )
    assert rejected.status_code == 200
    assert rejected.json() == {
        "reply": "Okay, I won't do that.",
        "pending_action": None,
    }
    rejected_state = template_graph.get_state(config).values
    assert rejected_state.get("pending_action") is None
    assert rejected_state.get("approved") is False
    assert _tool_messages(template_graph, thread_id) == []

    # A rejected template action cannot be approved later by replaying the flag.
    approve_after_reject = client.post(
        "/approve", json={"thread_id": thread_id, "approve": True}
    )
    assert approve_after_reject.status_code == 200
    assert approve_after_reject.json() == {
        "reply": NO_PENDING_REPLY,
        "pending_action": None,
    }
    assert _tool_messages(template_graph, thread_id) == []


def test_template_duplicate_spurious_and_unknown_approvals_never_prearm_actions(
    template_graph,
):
    client = TestClient(api_module.app)

    # Spurious approve on an ordinary completed thread must not set approved=True.
    plain_thread = _thread("template-plain")
    plain_chat = client.post(
        "/chat", json={"thread_id": plain_thread, "message": "Hello there"}
    )
    assert plain_chat.status_code == 200
    assert plain_chat.json()["pending_action"] is None
    spurious = client.post(
        "/approve", json={"thread_id": plain_thread, "approve": True}
    )
    assert spurious.status_code == 200
    assert spurious.json() == {"reply": NO_PENDING_REPLY, "pending_action": None}
    plain_state = template_graph.get_state(make_thread_config(plain_thread)).values
    assert not plain_state.get("approved")

    next_risky = client.post(
        "/chat",
        json={"thread_id": plain_thread, "message": "send Asha: meeting at 6"},
    )
    assert next_risky.status_code == 200
    assert next_risky.json()["pending_action"]["name"] == "send_message"
    assert "(demo) message to Asha" not in next_risky.json()["reply"]
    assert _tool_messages(template_graph, plain_thread) == []

    # Approve the pending action once, then duplicate approval must not pre-arm
    # another risky request on the same thread.
    approved = client.post(
        "/approve", json={"thread_id": plain_thread, "approve": True}
    )
    assert approved.status_code == 200
    assert "(demo) message to Asha: meeting at 6" in approved.json()["reply"]
    assert approved.json()["pending_action"] is None
    assert len(_tool_messages(template_graph, plain_thread)) == 1

    duplicate = client.post(
        "/approve", json={"thread_id": plain_thread, "approve": True}
    )
    assert duplicate.status_code == 200
    assert duplicate.json() == {"reply": NO_PENDING_REPLY, "pending_action": None}
    assert len(_tool_messages(template_graph, plain_thread)) == 1

    another_risky = client.post(
        "/chat",
        json={"thread_id": plain_thread, "message": "send Asha: meeting at 7"},
    )
    assert another_risky.status_code == 200
    assert another_risky.json()["pending_action"]["name"] == "send_message"
    assert "(demo) message to Asha: meeting at 7" not in another_risky.json()["reply"]
    assert len(_tool_messages(template_graph, plain_thread)) == 1

    # Unknown threads are handled safely for both approve and reject with no writes.
    for approve_value in (True, False):
        unknown_thread = _thread(f"template-unknown-{approve_value}")
        response = client.post(
            "/approve",
            json={"thread_id": unknown_thread, "approve": approve_value},
        )
        assert response.status_code == 200
        assert response.json() == {
            "reply": NO_PENDING_REPLY,
            "pending_action": None,
        }
        assert not template_graph.get_state(
            make_thread_config(unknown_thread)
        ).values


def test_template_thread_state_endpoint_is_read_only_and_safe(template_graph):
    client = TestClient(api_module.app)
    thread_id = _thread("template-state")
    pending = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "send Asha: meeting at 5"},
    ).json()

    first = client.get(f"/threads/{thread_id}/state")
    assert first.status_code == 200
    body = first.json()
    assert body["thread_id"] == thread_id
    assert body["pending_action"] == pending["pending_action"]
    assert body["approval_status"] == "pending"
    assert body["execution_status"] is None
    assert body["reply"].strip()

    second = client.get(f"/threads/{thread_id}/state")
    assert second.status_code == 200
    assert second.json() == body
    assert template_graph.get_state(make_thread_config(thread_id)).values[
        "pending_action"
    ] == pending["pending_action"]

    unknown_thread = _thread("template-state-unknown")
    unknown = client.get(f"/threads/{unknown_thread}/state")
    assert unknown.status_code == 200
    assert unknown.json() == {
        "thread_id": unknown_thread,
        "reply": "",
        "pending_action": None,
        "approval_status": None,
        "execution_status": None,
    }
    assert not template_graph.get_state(make_thread_config(unknown_thread)).values

    invalid = client.get("/threads/%20%20/state")
    assert invalid.status_code == 422
    assert "detail" in invalid.json()


def test_smb19_api_operation_binding_strict_schema_and_pending_chat_protection(
    smb_env, monkeypatch
):
    graph, fake = _payment_graph(smb_env)
    monkeypatch.setattr(api_module, "graph", graph)
    client = TestClient(api_module.app)
    thread_id = _thread("smb19-binding")
    config = make_thread_config(thread_id)

    pending = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "Create a simulated payment for invoice INV-DAY13-001.",
        },
    )
    assert pending.status_code == 200
    pending_body = pending.json()
    pending_action = pending_body["pending_action"]
    assert pending_action is not None
    operation_id = pending_action["operation_id"]
    assert fake.invoke_calls == 1
    assert list_payments()["data"]["count"] == 0

    # Strict approval schema validation cannot consume the pending interrupt.
    invalid_payloads = [
        {"thread_id": thread_id, "approve": "yes", "operation_id": operation_id},
        {"thread_id": thread_id, "approve": 1, "operation_id": operation_id},
        {"thread_id": thread_id, "approve": "true", "operation_id": operation_id},
        {"thread_id": thread_id, "approve": True, "operation_id": ""},
        {"thread_id": thread_id, "approve": True, "operation_id": "   "},
        {
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
            "approver_role": "plant_manager",
        },
        {
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
            "approver_id": "forged",
        },
    ]
    for payload in invalid_payloads:
        response = client.post("/approve", json=payload)
        assert response.status_code == 422, payload
        snapshot = graph.get_state(config)
        assert snapshot.interrupts
        assert snapshot.values["pending_operation"]["operation_id"] == operation_id

    # Missing and mismatched operation ids are rejected before graph resume.
    for payload, expected_detail in (
        (
            {"thread_id": thread_id, "approve": True},
            OPERATION_REQUIRED_DETAIL,
        ),
        (
            {"thread_id": thread_id, "approve": False},
            OPERATION_REQUIRED_DETAIL,
        ),
        (
            {
                "thread_id": thread_id,
                "approve": True,
                "operation_id": "op-0000000000000000",
            },
            OPERATION_MISMATCH_DETAIL,
        ),
    ):
        response = client.post("/approve", json=payload)
        assert response.status_code == 409
        assert response.json() == {"detail": expected_detail}
        snapshot = graph.get_state(config)
        assert snapshot.interrupts
        assert snapshot.values["pending_operation"]["operation_id"] == operation_id
        assert snapshot.values["approval_status"] == "pending"

    # A new /chat request cannot silently destroy the pending interrupt.
    blocked_chat = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Hello while approval is pending."},
    )
    assert blocked_chat.status_code == 409
    assert blocked_chat.json() == {"detail": PENDING_CHAT_DETAIL}
    snapshot = graph.get_state(config)
    assert snapshot.interrupts
    assert snapshot.values["pending_operation"]["operation_id"] == operation_id
    assert snapshot.values["user_request"] == (
        "Create a simulated payment for invoice INV-DAY13-001."
    )
    assert fake.invoke_calls == 1
    assert list_payments()["data"]["count"] == 0

    # Read-only state endpoint reports the pending operation without consuming it.
    state_response = client.get(f"/threads/{thread_id}/state")
    assert state_response.status_code == 200
    state_body = state_response.json()
    assert state_body["thread_id"] == thread_id
    assert state_body["pending_action"]["operation_id"] == operation_id
    assert state_body["approval_status"] == "pending"
    assert state_body["reply"].strip()
    assert graph.get_state(config).interrupts

    # The same pending operation still accepts a correctly bound decision. The
    # padded id is normalized and matched against the exact pending id.
    approved = client.post(
        "/approve",
        json={
            "thread_id": thread_id,
            "approve": True,
            "operation_id": f"  {operation_id}  ",
        },
    )
    assert approved.status_code == 200
    approved_body = approved.json()
    assert approved_body["pending_action"] is None
    assert "executed once" in approved_body["reply"]
    assert fake.invoke_calls == 1
    payments = list_payments()["data"]
    assert payments["count"] == 1
    assert payments["records"][0]["payment_reference"] == "INV-DAY13-001"

    final_state = client.get(f"/threads/{thread_id}/state").json()
    assert final_state["pending_action"] is None
    assert final_state["approval_status"] == "approved"
    assert final_state["execution_status"] == "completed"
    assert "executed once" in final_state["reply"]

    repeated = client.post(
        "/approve",
        json={
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
        },
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"reply": NO_PENDING_REPLY, "pending_action": None}
    assert fake.invoke_calls == 1
    assert list_payments()["data"]["count"] == 1


def test_smb19_approve_exception_handling_is_sanitized_and_preserves_interrupt(
    smb_env, monkeypatch
):
    graph, fake = _payment_graph(smb_env)
    thread_id = _thread("smb19-approve-error")
    monkeypatch.setattr(api_module, "graph", graph)
    client = TestClient(api_module.app, raise_server_exceptions=False)

    paused = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "Create a simulated payment for invoice INV-DAY13-001.",
        },
    )
    assert paused.status_code == 200
    operation_id = paused.json()["pending_action"]["operation_id"]
    assert fake.invoke_calls == 1

    failing = _FailingInvokeGraph(graph, "RuntimeError secret-token C:/secret")
    monkeypatch.setattr(api_module, "graph", failing)
    failed = client.post(
        "/approve",
        json={
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
        },
    )
    assert failed.status_code == 503
    assert failed.headers["content-type"].startswith("application/json")
    assert failed.json() == {"detail": REQUEST_FAILED_DETAIL}
    assert_no_internal_leak(failed.text, extra=("secret-token",))
    assert failing.invoke_calls == 1
    snapshot = graph.get_state(make_thread_config(thread_id))
    assert snapshot.interrupts
    assert snapshot.values["pending_operation"]["operation_id"] == operation_id
    assert list_payments()["data"]["count"] == 0


def test_chat_and_template_approve_exception_handling_is_sanitized(
    template_graph, monkeypatch
):
    failing = _FailingInvokeGraph(template_graph, "RuntimeError secret-token C:/secret")
    monkeypatch.setattr(api_module, "graph", failing)
    client = TestClient(api_module.app, raise_server_exceptions=False)

    failed_chat = client.post(
        "/chat",
        json={"thread_id": _thread("chat-error"), "message": "Hello"},
    )
    assert failed_chat.status_code == 503
    assert failed_chat.headers["content-type"].startswith("application/json")
    assert failed_chat.json() == {"detail": REQUEST_FAILED_DETAIL}
    assert_no_internal_leak(failed_chat.text, extra=("secret-token",))

    template_graph.invoke(
        {
            "messages": [
                HumanMessage(content="send Asha: meeting at 5"),
            ]
        },
        make_thread_config("template-approve-error"),
    )
    failed_approve = client.post(
        "/approve",
        json={"thread_id": "template-approve-error", "approve": True},
    )
    assert failed_approve.status_code == 503
    assert failed_approve.json() == {"detail": REQUEST_FAILED_DETAIL}
    assert_no_internal_leak(failed_approve.text, extra=("secret-token",))
    assert failing.invoke_calls == 2


def test_resume_approval_exception_returns_sanitized_safe_state():
    out = resume_approval(
        _ExplodingResumeGraph(),
        "resume-approval-error",
        {"decision": "approved"},
        approver_role="plant_manager",
    )
    assert out["execution_status"] == "error"
    assert out["error"]["code"] == "workflow_error"
    assert out["error"]["message"] == "The request could not be completed safely."
    assert out["final_response"]["status"] == "error"
    assert out["final_response"]["message"] == (
        "The request could not be completed safely."
    )
    assert out["pending_operation"] is None
    serialized = json.dumps(out, default=str)
    assert_no_internal_leak(serialized, extra=("secret-token",))


@pytest.mark.parametrize(
    "inspection_graph",
    [
        _InspectionGraph(graph_error=True),
        _InspectionGraph(nodes={"unexpected_node"}),
        _InspectionGraph(
            nodes={"agent", "approval", "tools"},
            state_error=True,
        ),
        _InspectionGraph(
            nodes={"agent", "approval", "tools"},
            values={"pending_action": {"name": "unexpected_action"}},
        ),
    ],
    ids=[
        "graph-inspection-error",
        "unrecognized-graph",
        "state-inspection-error",
        "malformed-template-pending-action",
    ],
)
def test_graph_detection_and_state_inspection_fail_closed(
    inspection_graph, monkeypatch
):
    monkeypatch.setattr(api_module, "graph", inspection_graph)
    client = TestClient(api_module.app, raise_server_exceptions=False)

    for response in (
        client.post(
            "/chat",
            json={"thread_id": _thread("inspection-chat"), "message": "Hello"},
        ),
        client.post(
            "/approve",
            json={"thread_id": _thread("inspection-approve"), "approve": True},
        ),
        client.get(f"/threads/{_thread('inspection-state')}/state"),
    ):
        assert response.status_code == 503
        assert response.json() == {"detail": INSPECTION_ERROR_DETAIL}
        assert_no_internal_leak(response.text, extra=("secret-token",))

    assert inspection_graph.invoke_calls == 0
    assert inspection_graph.update_calls == 0
