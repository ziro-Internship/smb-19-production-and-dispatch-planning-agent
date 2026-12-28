"""Day 12 offline tests: Web Chat page, API integration, threads and approvals.

The page is served by FastAPI and uses the existing POST /chat and POST /approve
routes. All tests are offline and use unique thread ids or temporary databases.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

import app.api as api_module
from app.database import DB_PATH_ENV_VAR
from app.graph import build_graph, make_thread_config
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.rag.retrieval import RAG_AUTO_INDEX_ENV_VAR, RAG_TOP_K_ENV_VAR
from app.rag.store import DOCUMENTS_DIR_ENV_VAR, RAG_DB_PATH_ENV_VAR
from app.tools.payment_tools import list_payments
from tests._day8_helpers import ScriptedChatModel, create_temp_smb19_db


def _thread(prefix: str) -> str:
    return f"day12-{prefix}-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def day11_env(tmp_path: Path, monkeypatch):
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


def test_web_chat_page_and_static_assets_are_accessible():
    client = TestClient(api_module.app)

    for path in ("/", "/chat"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html")
        html = response.text
        for marker in (
            'id="chat-form"',
            'id="message-input"',
            'id="send-button"',
            'id="messages"',
            'id="typing-indicator"',
            'id="error-banner"',
            'id="approval-panel"',
            'id="approve-button"',
            'id="reject-button"',
            'id="thread-id"',
            'id="new-conversation"',
            "/static/styles.css",
            "/static/app.js",
        ):
            assert marker in html, marker

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]
    assert len(css.text) > 100

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"].lower()
    assert len(js.text) > 100

    assets = client.get("/static/does-not-exist.js")
    assert assets.status_code == 404


def test_web_chat_frontend_uses_existing_api_and_sends_operation_id():
    client = TestClient(api_module.app)
    html = client.get("/").text
    js = client.get("/static/app.js").text

    assert "/chat" in js
    assert "/approve" in js
    assert "thread_id" in js
    assert "pending_action" in js
    assert "operation_id" in js
    assert "response.ok" in js
    assert "errorBanner" in js
    assert "http://" not in html
    assert "https://" not in html
    assert "http://" not in js
    assert "https://" not in js
    assert "api_key" not in js.lower()


def test_chat_api_integration_and_multiple_messages_same_thread():
    client = TestClient(api_module.app)
    thread_id = _thread("multi")

    first = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Hello from the Web Chat test."},
    )
    assert first.status_code == 200
    first_body = first.json()
    assert set(first_body) == {"reply", "pending_action"}
    assert isinstance(first_body["reply"], str) and first_body["reply"].strip()
    assert first_body["pending_action"] is None

    second = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Here is a second message."},
    )
    assert second.status_code == 200
    second_body = second.json()
    assert set(second_body) == {"reply", "pending_action"}
    assert isinstance(second_body["reply"], str) and second_body["reply"].strip()
    assert second_body["pending_action"] is None

    state = api_module.graph.get_state(make_thread_config(thread_id)).values
    human_messages = [
        message.content for message in state["messages"] if message.type == "human"
    ]
    assert human_messages == [
        "Hello from the Web Chat test.",
        "Here is a second message.",
    ]


def test_chat_threads_remain_isolated():
    client = TestClient(api_module.app)
    thread_a = _thread("isolated-a")
    thread_b = _thread("isolated-b")

    for thread_id, message in (
        (thread_a, "Message for thread A first."),
        (thread_b, "Message for thread B only."),
        (thread_a, "Message for thread A second."),
    ):
        response = client.post(
            "/chat", json={"thread_id": thread_id, "message": message}
        )
        assert response.status_code == 200
        assert response.json()["pending_action"] is None

    state_a = api_module.graph.get_state(make_thread_config(thread_a)).values
    state_b = api_module.graph.get_state(make_thread_config(thread_b)).values
    human_a = [m.content for m in state_a["messages"] if m.type == "human"]
    human_b = [m.content for m in state_b["messages"] if m.type == "human"]

    assert human_a == [
        "Message for thread A first.",
        "Message for thread A second.",
    ]
    assert human_b == ["Message for thread B only."]


def test_chat_api_error_handling():
    client = TestClient(api_module.app)

    invalid_bodies = [
        {"thread_id": "   ", "message": "Hello"},
        {"thread_id": "bad\x00thread", "message": "Hello"},
        {"thread_id": "t" * 101, "message": "Hello"},
        {"thread_id": "valid-thread", "message": ""},
        {"thread_id": "valid-thread", "message": "x" * 4001},
        {"thread_id": "valid-thread"},
        {"message": "Hello"},
    ]
    for body in invalid_bodies:
        response = client.post("/chat", json=body)
        assert response.status_code == 422, body
        assert "detail" in response.json()

    whitespace = client.post(
        "/chat",
        json={"thread_id": _thread("whitespace"), "message": "   "},
    )
    assert whitespace.status_code == 200
    assert whitespace.json()["pending_action"] is None
    assert whitespace.json()["reply"].strip()

    assert client.get("/does-not-exist").status_code == 404


def test_web_chat_template_approval_requires_explicit_approve_or_reject():
    client = TestClient(api_module.app)

    reject_thread = _thread("approval-reject")
    pending = client.post(
        "/chat",
        json={"thread_id": reject_thread, "message": "send Asha: meeting at 5"},
    )
    assert pending.status_code == 200
    pending_body = pending.json()
    assert pending_body["pending_action"]["name"] == "send_message"
    assert "(demo) message to Asha" not in pending_body["reply"]

    rejected = client.post(
        "/approve", json={"thread_id": reject_thread, "approve": False}
    )
    assert rejected.status_code == 200
    rejected_body = rejected.json()
    assert rejected_body == {
        "reply": "Okay, I won't do that.",
        "pending_action": None,
    }
    rejected_state = api_module.graph.get_state(
        make_thread_config(reject_thread)
    ).values
    assert not any(m.type == "tool" for m in rejected_state["messages"])

    approve_thread = _thread("approval-approve")
    pending = client.post(
        "/chat",
        json={"thread_id": approve_thread, "message": "send Asha: meeting at 5"},
    )
    assert pending.status_code == 200
    assert pending.json()["pending_action"]["name"] == "send_message"
    assert "(demo) message to Asha" not in pending.json()["reply"]

    approved = client.post(
        "/approve", json={"thread_id": approve_thread, "approve": True}
    )
    assert approved.status_code == 200
    approved_body = approved.json()
    assert approved_body["pending_action"] is None
    assert "(demo) message to Asha" in approved_body["reply"]


def test_day11_payment_approval_binds_operation_id_through_api(
    day11_env, monkeypatch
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
                            "reference": "INV-WEB-001",
                            "description": "CNC tooling",
                        },
                        "id": "call-web-payment",
                    }
                ],
            ),
        ]
    )
    graph = build_graph(
        llm=fake,
        checkpointer=MemorySaver(),
        rag_db_path=day11_env.rag_db,
        documents_dir=day11_env.docs,
    )
    monkeypatch.setattr(api_module, "graph", graph)
    client = TestClient(api_module.app)
    thread_id = _thread("payment")

    pending = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "Create a simulated payment for invoice INV-WEB-001.",
        },
    )
    assert pending.status_code == 200
    pending_body = pending.json()
    action = pending_body["pending_action"]
    assert action is not None
    operation_id = action["operation_id"]
    assert action["name"] == "plant_manager_approval"
    assert action["operation"]["executed"] is False
    assert action["operation"]["kind"] == "payment"
    assert fake.invoke_calls == 1
    assert list_payments()["data"]["count"] == 0

    approved = client.post(
        "/approve",
        json={
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
        },
    )
    assert approved.status_code == 200
    approved_body = approved.json()
    assert approved_body["pending_action"] is None
    assert "executed once" in approved_body["reply"]
    assert fake.invoke_calls == 1
    payments = list_payments()["data"]
    assert payments["count"] == 1
    assert payments["records"][0]["payment_reference"] == "INV-WEB-001"

    repeated = client.post(
        "/approve",
        json={
            "thread_id": thread_id,
            "approve": True,
            "operation_id": operation_id,
        },
    )
    assert repeated.status_code == 200
    assert repeated.json() == {
        "reply": "No pending approval exists for this thread. No operation was executed.",
        "pending_action": None,
    }
    assert fake.invoke_calls == 1
    assert list_payments()["data"]["count"] == 1


def test_existing_api_routes_and_schema_remain_registered():
    client = TestClient(api_module.app)
    assert client.get("/health").json() == {"ok": True}
    schema = client.get("/openapi.json").json()
    assert "post" in schema["paths"]["/chat"]
    assert "post" in schema["paths"]["/approve"]
    assert "get" in schema["paths"]["/health"]
