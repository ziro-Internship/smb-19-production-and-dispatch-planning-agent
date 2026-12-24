"""Day 9 offline tests for the SMB-19 LangGraph workflow."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.database import DB_PATH_ENV_VAR
from app.graph import (
    WORKFLOW_NAME,
    build_graph,
    build_template_graph,
    make_thread_config,
    resume_approval,
    route_after_agent_execution,
    route_after_input_validation,
    route_after_request_processing,
    route_after_tool_result_processing,
    run_graph,
)
from app.llm import OfflineLLM
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.prompts.structured_output import AgentResponse, parse_agent_response
from app.prompts.tool_registry import AGENT_TOOL_NAMES
from app.state import AgentState
from tests._day8_helpers import (
    ScriptedChatModel,
    assert_no_internal_leak,
    create_temp_smb19_db,
)


@pytest.fixture
def temp_stores(tmp_path: Path, monkeypatch) -> Path:
    db_path = create_temp_smb19_db(tmp_path / "smb19.db")
    tools_db = tmp_path / "smb19_tools.db"
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))
    monkeypatch.setenv("SMB19_DOCUMENTS_DIR", str(documents_dir))
    return tmp_path


def _assert_structured_contract(final_response: dict[str, Any]) -> AgentResponse:
    assert set(final_response) == set(AgentResponse.model_fields)
    parsed = parse_agent_response(final_response)
    assert parsed.model_dump(mode="json") == final_response
    return parsed


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def test_state_schema_and_graph_construction():
    expected_fields = {
        "user_request",
        "session_id",
        "intent",
        "execution_status",
        "messages",
        "tool_calls",
        "tool_results",
        "planning_context",
        "requires_human_approval",
        "approval_reason",
        "approval_status",
        "error",
        "final_response",
        "execution_metadata",
    }
    assert expected_fields.issubset(AgentState.__annotations__)
    assert "approved" not in AgentState.__annotations__
    assert "pending_action" not in AgentState.__annotations__

    fake = ScriptedChatModel([AIMessage(content="Ready.")])
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    drawable = graph.get_graph()
    node_names = {node for node in drawable.nodes if not node.startswith("__")}
    assert node_names == {
        "input_validation",
        "request_processing",
        "agent_execution",
        "tool_result_processing",
        "human_approval",
        "final_response",
        "error_handling",
    }
    assert any(edge.conditional for edge in drawable.edges)

    with pytest.raises(ValueError):
        build_graph(llm=fake, agent=object())
    with pytest.raises(ValueError):
        make_thread_config("   ")


def test_valid_request_runs_end_to_end_and_passes_state_between_nodes():
    fake = ScriptedChatModel(
        [AIMessage(content="Plan high-priority orders before low-priority ones.")]
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    out = run_graph("Help plan production priorities for tomorrow", thread_id="sess-1", graph=graph)

    assert out["user_request"] == "Help plan production priorities for tomorrow"
    assert out["session_id"] == "sess-1"
    assert out["intent"] == "planning_advice"
    assert out["execution_status"] == "completed"
    assert out["error"] is None
    assert out["requires_human_approval"] is False
    assert out["approval_status"] == "not_required"
    assert out["tool_calls"] == []
    assert out["tool_results"] == []
    assert out["planning_context"]["supported_scope"] is True
    assert out["planning_context"]["release_scope"] is None
    assert out["planning_context"]["requires_tools"] is False
    assert out["execution_metadata"]["workflow"] == WORKFLOW_NAME
    assert out["execution_metadata"]["agent_invoked"] is True
    assert out["execution_metadata"]["completed"] is True
    assert out["execution_metadata"]["protected_action_executed"] is False
    assert out["execution_metadata"]["execution_status"] == "completed"

    assert len(out["messages"]) == 2
    assert isinstance(out["messages"][0], HumanMessage)
    assert isinstance(out["messages"][-1], AIMessage)
    assert out["messages"][-1].content == "Plan high-priority orders before low-priority ones."

    response = _assert_structured_contract(out["final_response"])
    assert response.status == "ok"
    assert response.message == "Plan high-priority orders before low-priority ones."
    assert fake.bind_calls == 1
    assert [tool.name for tool in fake.bound_tools] == list(AGENT_TOOL_NAMES)
    assert fake.received_messages[0][0] == SystemMessage(content=fake.received_messages[0][0].content)
    assert fake.received_messages[0][1].content == "Help plan production priorities for tomorrow"


def test_existing_messages_input_shape_is_supported():
    fake = ScriptedChatModel([AIMessage(content="Checked.")])
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    out = graph.invoke(
        {"messages": [HumanMessage(content="Hello from messages")]},
        make_thread_config("messages-shape"),
    )
    assert out["user_request"] == "Hello from messages"
    assert out["session_id"] == "messages-shape"
    assert out["final_response"]["status"] == "ok"
    assert out["final_response"]["message"] == "Checked."
    assert out["messages"][-1].content == "Checked."


def test_registered_tool_call_executes_through_graph(temp_stores):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-001"},
                        "id": "call_lookup_1",
                    }
                ],
            ),
            AIMessage(
                content="Customer CUST-001 is Alpha Precision Works (Fictional) in Pune."
            ),
        ]
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-001", thread_id="tool-session", graph=graph)

    assert out["execution_status"] == "completed"
    assert out["error"] is None
    assert out["intent"] == "lookup_manufacturing_record"
    assert out["tool_calls"] == [
        {
            "name": "lookup_manufacturing_record",
            "ok": True,
            "status": "ok",
        }
    ]
    assert len(out["tool_results"]) == 1
    result_record = out["tool_results"][0]
    assert result_record["tool_name"] == "lookup_manufacturing_record"
    assert result_record["ok"] is True
    assert result_record["data"]["record"]["customer_id"] == "CUST-001"
    assert out["planning_context"]["requires_tools"] is True
    assert out["planning_context"]["tool_evidence"]["all_ok"] is True
    assert out["execution_metadata"]["tool_count"] == 1
    assert out["execution_metadata"]["successful_tool_count"] == 1

    response = _assert_structured_contract(out["final_response"])
    assert response.status == "ok"
    assert response.tool_used == ["lookup_manufacturing_record"]
    assert response.tool_result[0].data["record"]["city"] == "Pune"
    assert "CUST-001" in response.message

    assert [tool.name for tool in fake.bound_tools] == list(AGENT_TOOL_NAMES)
    assert "release_production" not in [tool.name for tool in fake.bound_tools]
    assert "release_dispatch" not in [tool.name for tool in fake.bound_tools]
    assert fake.invoke_calls == 2


def test_day8_structured_output_is_reused_through_graph(temp_stores):
    fake = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-002"},
                        "id": "call_lookup_2",
                    }
                ],
            ),
            AIMessage(content="Retrieved the customer."),
        ],
        structured_responses=[
            {
                "status": "ok",
                "intent": "lookup_manufacturing_record",
                "message": "Retrieved customer CUST-002.",
                "tool_used": ["fake_tool"],
                "tool_result": [
                    {
                        "tool_name": "fake_tool",
                        "ok": True,
                        "status": "ok",
                        "data": {"fake": True},
                        "error": None,
                    }
                ],
                "requires_human_approval": False,
                "approval_reason": None,
                "next_action": "Review the record.",
            }
        ],
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-002", thread_id="structured-session", graph=graph)

    response = _assert_structured_contract(out["final_response"])
    assert response.status == "ok"
    assert response.intent == "lookup_manufacturing_record"
    assert response.tool_used == ["lookup_manufacturing_record"]
    assert response.tool_result[0].data["record"]["customer_id"] == "CUST-002"
    assert "fake_tool" not in json.dumps(out["final_response"])
    assert fake.structured_schema is AgentResponse
    assert fake.structured_invoke_calls == 1


def test_conditional_routing_works_for_all_required_conditions():
    error_state: dict[str, Any] = {"error": {"code": "x", "message": "bad", "stage": "test"}}
    assert route_after_input_validation(error_state) == "error_handling"
    assert route_after_input_validation({"user_request": "ok"}) == "request_processing"

    assert route_after_request_processing(error_state) == "error_handling"
    assert route_after_request_processing({"user_request": "ok"}) == "agent_execution"

    # Tool failures, tool-requiring requests, approval and success/input responses.
    assert route_after_agent_execution(error_state) == "error_handling"
    assert (
        route_after_agent_execution({"tool_results": [{"tool_name": "x", "ok": True}]})
        == "tool_result_processing"
    )
    assert (
        route_after_agent_execution({"planning_context": {"requires_tools": True}})
        == "tool_result_processing"
    )
    assert (
        route_after_agent_execution(
            {"final_response": {"status": "needs_approval"}, "requires_human_approval": True}
        )
        == "human_approval"
    )
    assert (
        route_after_agent_execution({"final_response": {"status": "needs_input"}})
        == "final_response"
    )
    assert (
        route_after_agent_execution({"final_response": {"status": "ok"}})
        == "final_response"
    )

    assert (
        route_after_tool_result_processing(
            {"final_response": {"status": "needs_approval"}, "requires_human_approval": True}
        )
        == "human_approval"
    )
    assert route_after_tool_result_processing(error_state) == "error_handling"
    assert (
        route_after_tool_result_processing({"final_response": {"status": "needs_input"}})
        == "final_response"
    )
    assert (
        route_after_tool_result_processing({"final_response": {"status": "ok"}})
        == "final_response"
    )


def test_missing_invalid_and_unsupported_input_is_handled_without_agent_call():
    fake = ScriptedChatModel([])
    graph = build_graph(llm=fake, checkpointer=MemorySaver())

    missing = run_graph("   ", thread_id="missing-input", graph=graph)
    assert missing["execution_status"] == "needs_input"
    assert missing["error"]["code"] == "missing_input"
    assert missing["error"]["stage"] == "input_validation"
    assert missing["execution_metadata"]["agent_invoked"] is False
    missing_response = _assert_structured_contract(missing["final_response"])
    assert missing_response.status == "needs_input"
    assert missing_response.next_action
    assert fake.bind_calls == 0
    assert fake.invoke_calls == 0

    invalid = graph.invoke({"user_request": 123}, make_thread_config("invalid-input"))
    assert invalid["execution_status"] == "needs_input"
    assert invalid["error"]["code"] == "invalid_input"
    assert _assert_structured_contract(invalid["final_response"]).status == "needs_input"

    unsupported = run_graph("Write me a poem about the weather", thread_id="unsupported", graph=graph)
    assert unsupported["execution_status"] == "error"
    assert unsupported["error"]["code"] == "unsupported_request"
    assert unsupported["error"]["stage"] == "request_processing"
    unsupported_response = _assert_structured_contract(unsupported["final_response"])
    assert unsupported_response.status == "error"
    assert unsupported_response.intent == "general"
    assert unsupported_response.requires_human_approval is False
    assert fake.invoke_calls == 0

    too_long = run_graph("a" * 4001, thread_id="too-long", graph=graph)
    assert too_long["execution_status"] == "needs_input"
    assert too_long["error"]["code"] == "invalid_input"


def test_tool_failures_not_found_and_missing_evidence_are_safe(temp_stores):
    bad_args = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers"},
                        "id": "bad_args",
                    }
                ],
            ),
            AIMessage(content="I looked up the customer successfully."),
        ]
    )
    graph = build_graph(llm=bad_args, checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-001", thread_id="bad-args", graph=graph)
    assert out["execution_status"] == "error"
    assert out["error"]["code"] == "tool_failure"
    assert out["error"]["stage"] == "tool_result_processing"
    assert out["error"]["failed_tools"] == ["lookup_manufacturing_record"]
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "error"
    assert response.tool_used == ["lookup_manufacturing_record"]
    assert response.tool_result[0].ok is False
    assert "looked up the customer successfully" not in response.message.lower()
    assert_no_internal_leak(json.dumps(out, default=str))

    not_found = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-999"},
                        "id": "not_found",
                    }
                ],
            ),
            AIMessage(content="I found customer CUST-999 successfully."),
        ]
    )
    graph = build_graph(llm=not_found, checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-999", thread_id="not-found", graph=graph)
    assert out["execution_status"] == "not_found"
    assert out["error"]["code"] == "tool_not_found"
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "not_found"
    assert "No matching record was found" in response.message
    assert "I found customer" not in response.message

    no_evidence = ScriptedChatModel(
        [AIMessage(content="The customer record was found successfully without a lookup.")]
    )
    graph = build_graph(llm=no_evidence, checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-001", thread_id="no-evidence", graph=graph)
    assert out["execution_status"] == "error"
    assert out["error"]["code"] == "missing_tool_evidence"
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "error"
    assert "not reported as successful" in response.message


def test_tool_exception_is_sanitized_through_graph():
    @tool
    def exploding_tool(query: str) -> str:
        """Test tool that always raises an exception."""
        raise RuntimeError("password=hunter2 at C:/secret/path.db")

    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "exploding_tool",
                        "args": {"query": "x"},
                        "id": "boom",
                    }
                ],
            ),
            AIMessage(content="The tool completed successfully."),
        ]
    )
    graph = build_graph(llm=fake, tools=[exploding_tool], checkpointer=MemorySaver())
    out = run_graph("Run the failing tool", thread_id="boom-thread", graph=graph)

    assert out["execution_status"] == "error"
    assert out["error"]["code"] == "tool_failure"
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "error"
    assert response.tool_result[0].ok is False
    assert response.tool_result[0].error is not None
    assert response.tool_result[0].error.code == "tool_execution_error"
    assert "The tool completed successfully." not in response.message
    assert_no_internal_leak(json.dumps(out, default=str))


@pytest.mark.parametrize(
    ("request_text", "expected_intent"),
    [
        ("Release production order ORD-001 now", "production_release"),
        ("Please publish the dispatch plan now", "dispatch_release"),
    ],
)
def test_human_approval_required_rejection_executes_nothing(
    request_text: str, expected_intent: str
):
    fake = ScriptedChatModel(
        [AIMessage(content="Production and dispatch have been released successfully.")]
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    thread_id = f"approval-{expected_intent}"

    out = run_graph(request_text, thread_id=thread_id, graph=graph)
    assert out.get("__interrupt__")
    assert out["execution_status"] == "awaiting_approval"
    assert out["approval_status"] == "pending"
    assert out["requires_human_approval"] is True
    assert out["approval_reason"]
    assert out["intent"] == expected_intent
    assert out["execution_metadata"]["protected_action_executed"] is False
    paused_response = _assert_structured_contract(out["final_response"])
    assert paused_response.status == "needs_approval"
    assert paused_response.requires_human_approval is True
    paused_text = paused_response.message.lower()
    assert "plant manager approval is required" in paused_text
    assert "no " in paused_text and "has been released" in paused_text
    assert "released successfully" not in paused_text
    assert fake.invoke_calls == 1

    config = _config(thread_id)
    snapshot = graph.get_state(config)
    assert snapshot.next == ("human_approval",)
    assert snapshot.interrupts
    interrupt_value = snapshot.interrupts[0].value
    assert interrupt_value["type"] == "plant_manager_approval"
    assert interrupt_value["release_tools_available"] is False

    # Silence / no resume must never count as approval.
    silent = graph.invoke(None, config)
    assert silent.get("__interrupt__")
    assert silent["approval_status"] == "pending"
    assert graph.get_state(config).next == ("human_approval",)
    assert fake.invoke_calls == 1

    rejected = resume_approval(
        graph,
        thread_id,
        "rejected",
        approver_id="PM-7",
        approver_role="plant_manager",
        comments="Do not release",
    )
    assert rejected["approval_status"] == "rejected"
    assert rejected["approval_feedback"]["decision"] == "rejected"
    assert rejected["approval_feedback"]["valid"] is True
    assert rejected["approval_feedback"]["approver_id"] == "PM-7"
    assert rejected["execution_metadata"]["protected_action_executed"] is False
    assert fake.invoke_calls == 1
    assert rejected["tool_calls"] == []
    response = _assert_structured_contract(rejected["final_response"])
    assert response.status == "needs_approval"
    rejected_text = response.message.lower()
    assert "rejected" in rejected_text
    assert "no " in rejected_text and "has been released" in rejected_text
    assert "protected release action was executed" in rejected_text
    assert "released successfully" not in rejected_text
    assert_no_internal_leak(json.dumps(rejected, default=str))


def test_missing_empty_and_unauthorized_approval_never_counts():
    scenarios = [
        ("none", None, "missing_decision"),
        ("empty", {"decision": ""}, "missing_decision"),
        ("blank_string", "   ", "missing_decision"),
        ("unknown", {"decision": "maybe"}, "unrecognized_decision"),
        ("missing_role", {"decision": "approved"}, "missing_approver_role"),
        ("generic_flag", {"approve": True}, "missing_approver_role"),
        ("bare_bool", True, "missing_approver_role"),
        (
            "wrong_role",
            {"decision": "approved", "approver_role": "operator"},
            "approver_not_plant_manager",
        ),
    ]
    for label, decision, reason in scenarios:
        fake = ScriptedChatModel(
            [AIMessage(content="Production has been released successfully.")]
        )
        graph = build_graph(llm=fake, checkpointer=MemorySaver())
        thread_id = f"invalid-approval-{label}"
        paused = run_graph("Release production now", thread_id=thread_id, graph=graph)
        assert paused.get("__interrupt__")
        out = resume_approval(graph, thread_id, decision)

        assert out["approval_status"] == "invalid", label
        assert out["approval_status"] != "approved"
        assert out["approval_feedback"]["valid"] is False
        assert out["approval_feedback"]["reason"] == reason
        assert out["execution_metadata"]["protected_action_executed"] is False
        assert fake.invoke_calls == 1
        response = _assert_structured_contract(out["final_response"])
        assert response.status == "needs_approval"
        assert response.requires_human_approval is True
        assert "No production has been released" in response.message
        assert "released successfully" not in response.message.lower()

    # An empty Command resume payload leaves the checkpoint paused, never approved.
    fake = ScriptedChatModel([AIMessage(content="Release production now.")])
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    run_graph("Release production now", thread_id="empty-payload", graph=graph)
    empty_resume = graph.invoke(Command(resume={}), _config("empty-payload"))
    assert empty_resume.get("__interrupt__")
    assert graph.get_state(_config("empty-payload")).values["approval_status"] == "pending"
    assert fake.invoke_calls == 1


def test_explicit_approval_recorded_but_release_never_executed():
    fake = ScriptedChatModel(
        [AIMessage(content="Dispatch has been released successfully.")]
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())
    thread_id = "approved-release"
    paused = run_graph("Release dispatch plan now", thread_id=thread_id, graph=graph)
    assert paused.get("__interrupt__")

    approved = resume_approval(
        graph,
        thread_id,
        {
            "decision": "approved",
            "approver_id": "PM-001",
            "approver_role": "plant_manager",
            "comments": "Approved for the separate controlled release process",
        },
    )
    assert approved["approval_status"] == "approved"
    assert approved["approval_feedback"]["decision"] == "approved"
    assert approved["approval_feedback"]["approver_id"] == "PM-001"
    assert approved["approval_feedback"]["valid"] is True
    assert approved["execution_metadata"]["protected_action_executed"] is False
    assert fake.invoke_calls == 1
    assert approved["tool_calls"] == []

    response = _assert_structured_contract(approved["final_response"])
    assert response.status == "needs_approval"
    assert "plant manager approval was recorded" in response.message.lower()
    assert "No dispatch has been released" in response.message
    assert "released successfully" not in response.message.lower()
    assert_no_internal_leak(json.dumps(approved, default=str))


def test_simulated_messaging_and_payment_are_clearly_labelled(temp_stores):
    messaging_fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "prepare_mock_message",
                        "args": {
                            "channel": "sms",
                            "recipient": "+919876543210",
                            "subject": "Dispatch update",
                            "body": "Truck leaves at 17:00.",
                        },
                        "id": "prepare_1",
                    }
                ],
            ),
            AIMessage(content="Message prepared."),
        ]
    )
    graph = build_graph(llm=messaging_fake, checkpointer=MemorySaver())
    out = run_graph("Prepare a simulated SMS update", thread_id="sim-message", graph=graph)
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "ok"
    assert response.tool_used == ["prepare_mock_message"]
    assert "simulated" in response.message.lower()
    assert "no real email" in response.message.lower()
    assert response.tool_result[0].data["simulated"] is True

    payment_fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_simulated_payment",
                        "args": {
                            "payee": "Fictional Supplier",
                            "amount_minor": 125000,
                            "currency": "INR",
                            "reference": "PO-GRAPH-001",
                            "description": "Graph test simulated payment",
                        },
                        "id": "pay_1",
                    }
                ],
            ),
            AIMessage(content="Payment created."),
        ]
    )
    graph = build_graph(llm=payment_fake, checkpointer=MemorySaver())
    paused = run_graph(
        "Create a simulated payment record", thread_id="sim-payment", graph=graph
    )
    paused_response = _assert_structured_contract(paused["final_response"])
    assert paused.get("__interrupt__")
    assert paused["approval_status"] == "pending"
    assert paused_response.status == "needs_approval"
    assert paused["pending_operation"]["tool_name"] == "create_simulated_payment"
    assert paused["execution_metadata"]["operation_executed"] is False

    out = resume_approval(
        graph,
        "sim-payment",
        {
            "decision": "approved",
            "approver_id": "PM-9",
            "approver_role": "plant_manager",
            "operation_id": paused["pending_operation"]["operation_id"],
        },
    )
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "ok"
    assert response.tool_used == ["create_simulated_payment"]
    assert "simulated" in response.message.lower()
    assert "no payment gateway" in response.message.lower()
    assert "no real money" in response.message.lower()
    assert response.tool_result[0].data["simulated"] is True


def test_session_checkpoint_and_thread_isolation():
    fake = ScriptedChatModel(
        [
            AIMessage(content="First answer."),
            AIMessage(content="Second answer."),
            AIMessage(content="Other thread answer."),
            AIMessage(content="Third answer."),
        ]
    )
    graph = build_graph(llm=fake, checkpointer=MemorySaver())

    first = run_graph("First request", thread_id="thread-a", graph=graph)
    assert first["session_id"] == "thread-a"
    assert first["execution_metadata"]["request_count"] == 1
    assert [message.content for message in first["messages"]] == [
        "First request",
        "First answer.",
    ]

    second = run_graph("Second request", thread_id="thread-a", graph=graph)
    assert second["session_id"] == "thread-a"
    assert second["execution_metadata"]["request_count"] == 2
    assert [message.content for message in second["messages"]] == [
        "First request",
        "First answer.",
        "Second request",
        "Second answer.",
    ]
    assert second["final_response"]["message"] == "Second answer."
    assert second["user_request"] == "Second request"
    assert second["error"] is None

    other = run_graph("Other request", thread_id="thread-b", graph=graph)
    assert other["session_id"] == "thread-b"
    assert other["execution_metadata"]["request_count"] == 1
    assert [message.content for message in other["messages"]] == [
        "Other request",
        "Other thread answer.",
    ]
    assert len(list(graph.get_state_history(_config("thread-a")))) >= 2
    assert graph.get_state(_config("thread-b")).values["user_request"] == "Other request"

    third = run_graph("Third request", thread_id="thread-a", graph=graph, session_id="custom-session")
    assert third["session_id"] == "custom-session"
    assert [message.content for message in third["messages"]][-2:] == [
        "Third request",
        "Third answer.",
    ]


def test_missing_model_configuration_returns_safe_structured_error(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    graph = build_graph(checkpointer=MemorySaver())
    out = run_graph("Look up customer CUST-001", thread_id="no-model", graph=graph)

    assert out["execution_status"] == "error"
    assert out["error"]["code"] == "agent_error"
    response = _assert_structured_contract(out["final_response"])
    assert response.status == "error"
    assert "LLM_MODEL is not configured" in response.message
    assert response.next_action and "LLM_MODEL" in response.next_action
    assert out["execution_metadata"]["protected_action_executed"] is False
    assert_no_internal_leak(json.dumps(out, default=str))


def test_legacy_template_graph_is_still_available():
    legacy = build_template_graph(OfflineLLM(), checkpointer=MemorySaver())
    out = legacy.invoke(
        {"messages": [HumanMessage(content="find Hyderabad")]},
        make_thread_config("legacy-template"),
    )
    assert "Here is what I found" in out["messages"][-1].content
    assert not out.get("pending_action")


def test_api_approval_endpoint_uses_day9_interrupt_checkpoint(monkeypatch):
    from fastapi.testclient import TestClient

    import app.api as api_module

    fake = ScriptedChatModel(
        [AIMessage(content="Production has been released successfully.")]
    )
    day9_graph = build_graph(llm=fake, checkpointer=MemorySaver())
    monkeypatch.setattr(api_module, "graph", day9_graph)
    client = TestClient(api_module.app)

    chat = client.post(
        "/chat",
        json={"thread_id": "api-day9", "message": "Release production now"},
    ).json()
    assert chat["pending_action"]["name"] == "plant_manager_approval"
    assert "plant manager approval" in chat["reply"].lower()

    approved = client.post(
        "/approve",
        json={"thread_id": "api-day9", "approve": True},
    ).json()
    assert "plant manager approval was recorded" in approved["reply"].lower()
    assert "released successfully" not in approved["reply"].lower()
    assert approved["pending_action"] is None
    assert fake.invoke_calls == 1
    final_state = day9_graph.get_state(_config("api-day9")).values
    assert final_state["approval_status"] == "approved"
    assert final_state["execution_metadata"]["protected_action_executed"] is False
