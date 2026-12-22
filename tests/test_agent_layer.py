"""Day 8 offline tests for the reusable tool-calling agent interface."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.database import DB_PATH_ENV_VAR
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.prompts.agent import (
    STRUCTURED_FINALIZE_PROMPT,
    SMB19Agent,
    run_agent,
)
from app.prompts.structured_output import AgentResponse
from app.prompts.system_prompt import get_system_prompt
from app.prompts.tool_registry import AGENT_TOOL_NAMES, get_tool_map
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


def _tool_messages(messages) -> list[ToolMessage]:
    return [message for message in messages if isinstance(message, ToolMessage)]


def test_agent_selects_and_executes_correct_tool_and_passes_result_back(temp_stores):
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
    result = SMB19Agent(llm=fake).invoke("Look up customer CUST-001")

    assert result.status == "ok"
    assert result.intent == "lookup_manufacturing_record"
    assert result.message == "Customer CUST-001 is Alpha Precision Works (Fictional) in Pune."
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert len(result.tool_result) == 1
    record = result.tool_result[0]
    assert record.ok is True
    assert record.status == "ok"
    assert record.tool_name == "lookup_manufacturing_record"
    assert record.data["record"]["customer_id"] == "CUST-001"
    assert record.data["record"]["city"] == "Pune"
    assert result.requires_human_approval is False
    assert result.approval_reason is None

    assert fake.bind_calls == 1
    assert [tool.name for tool in fake.bound_tools] == list(AGENT_TOOL_NAMES)
    assert fake.invoke_calls == 2

    first_call_messages = fake.received_messages[0]
    assert isinstance(first_call_messages[0], SystemMessage)
    assert first_call_messages[0].content == get_system_prompt()
    assert isinstance(first_call_messages[1], HumanMessage)
    assert first_call_messages[1].content == "Look up customer CUST-001"

    second_call_messages = fake.received_messages[1]
    returned_tools = _tool_messages(second_call_messages)
    assert len(returned_tools) == 1
    tool_message = returned_tools[0]
    assert tool_message.tool_call_id == "call_lookup_1"
    assert tool_message.name == "lookup_manufacturing_record"
    payload = json.loads(tool_message.content)
    assert payload["ok"] is True
    assert payload["status"] == "ok"
    assert payload["data"]["record"]["customer_id"] == "CUST-001"


def test_run_agent_wrapper_and_empty_request_handling():
    fake = ScriptedChatModel([AIMessage(content="I can help with production planning.")])
    result = run_agent("Hello", llm=fake)
    assert result.status == "ok"
    assert result.intent == "general"
    assert result.message == "I can help with production planning."

    unused = ScriptedChatModel([])
    blank = run_agent("   ", llm=unused)
    assert blank.status == "needs_input"
    assert blank.intent == "general"
    assert unused.invoke_calls == 0
    assert blank.next_action


def test_structured_output_supported_uses_schema_and_overwrites_tool_claims(temp_stores):
    fake = ScriptedChatModel(
        responses=[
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
            AIMessage(content="Retrieved the customer."),
        ],
        structured_responses=[
            {
                "status": "ok",
                "intent": "lookup_manufacturing_record",
                "message": "Retrieved the customer record.",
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
    result = SMB19Agent(llm=fake).invoke("Look up customer CUST-001")

    assert result.status == "ok"
    assert result.intent == "lookup_manufacturing_record"
    assert result.message == "Retrieved the customer record."
    assert result.next_action == "Review the record."
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert result.tool_result[0].data["record"]["customer_id"] == "CUST-001"
    assert "fake_tool" not in result.model_dump_json()
    assert fake.structured_schema is AgentResponse
    assert fake.structured_invoke_calls == 1
    structured_messages = fake.structured_received_messages[0]
    assert isinstance(structured_messages[-1], HumanMessage)
    assert structured_messages[-1].content == STRUCTURED_FINALIZE_PROMPT


def test_multiple_tool_calls_work_in_one_round(temp_stores):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-001"},
                        "id": "call_1",
                    },
                    {
                        "name": "prepare_mock_message",
                        "args": {
                            "channel": "sms",
                            "recipient": "+919876543210",
                            "subject": "Dispatch update",
                            "body": "Truck leaves at 17:00.",
                        },
                        "id": "call_2",
                    },
                ],
            ),
            AIMessage(content="Customer found and simulated message prepared."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke(
        "Look up CUST-001 and prepare a simulated SMS update"
    )

    assert result.status == "ok"
    assert result.tool_used == ["lookup_manufacturing_record", "prepare_mock_message"]
    assert len(result.tool_result) == 2
    assert all(record.ok for record in result.tool_result)
    assert result.tool_result[0].data["record"]["customer_id"] == "CUST-001"
    assert result.tool_result[1].data["simulated"] is True
    assert result.tool_result[1].data["message"]["status"] == "pending"
    assert "simulated" in result.message.lower()
    assert "no real email" in result.message.lower()
    assert fake.invoke_calls == 2
    returned_tools = _tool_messages(fake.received_messages[1])
    assert [message.tool_call_id for message in returned_tools] == ["call_1", "call_2"]


def test_multiple_tool_rounds_pass_tool_results_between_calls(temp_stores):
    def second_response(messages):
        returned_tools = _tool_messages(messages)
        assert len(returned_tools) == 1
        envelope = json.loads(returned_tools[-1].content)
        message_id = envelope["data"]["message"]["message_id"]
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "send_mock_message",
                    "args": {"message_id": message_id},
                    "id": "send_1",
                }
            ],
        )

    fake = ScriptedChatModel(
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
            second_response,
            AIMessage(content="Simulated SMS delivered."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Prepare and send a simulated SMS update")

    assert result.status == "ok"
    assert result.tool_used == ["prepare_mock_message", "send_mock_message"]
    assert len(result.tool_result) == 2
    assert all(record.ok for record in result.tool_result)
    prepared_id = result.tool_result[0].data["message"]["message_id"]
    sent_message = result.tool_result[1].data["message"]
    assert sent_message["message_id"] == prepared_id
    assert sent_message["status"] == "sent"
    assert "simulated" in result.message.lower()
    assert "no real email" in result.message.lower()
    assert fake.invoke_calls == 3
    assert len(_tool_messages(fake.received_messages[1])) == 1
    assert len(_tool_messages(fake.received_messages[2])) == 2


def test_invalid_tool_arguments_are_handled_and_not_reported_as_success(temp_stores):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers"},
                        "id": "bad_args_1",
                    }
                ],
            ),
            AIMessage(content="I looked up the record successfully."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Look up customer CUST-001")

    assert result.status == "error"
    assert result.intent == "lookup_manufacturing_record"
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert len(result.tool_result) == 1
    record = result.tool_result[0]
    assert record.ok is False
    assert record.status == "error"
    assert record.error is not None
    assert record.error.code == "invalid_tool_arguments"
    assert "record_id" in record.error.message
    assert "did not complete successfully" in result.message
    assert "looked up the record successfully" not in result.message
    assert_no_internal_leak(result.model_dump_json())

    returned_tools = _tool_messages(fake.received_messages[1])
    assert len(returned_tools) == 1
    envelope = json.loads(returned_tools[0].content)
    assert envelope["ok"] is False
    assert envelope["status"] == "error"
    assert envelope["error"]["code"] == "invalid_tool_arguments"


def test_tool_execution_exception_is_sanitized():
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
                        "id": "boom_1",
                    }
                ],
            ),
            AIMessage(content="The tool completed successfully."),
        ]
    )
    result = SMB19Agent(llm=fake, tools=[exploding_tool]).invoke("Run the failing tool")

    assert result.status == "error"
    assert result.tool_used == ["exploding_tool"]
    record = result.tool_result[0]
    assert record.ok is False
    assert record.status == "error"
    assert record.error is not None
    assert record.error.code == "tool_execution_error"
    assert "could not be executed safely" in record.error.message
    assert "The tool completed successfully." not in result.message
    assert_no_internal_leak(result.model_dump_json())


def test_malformed_tool_output_is_not_treated_as_success():
    @tool
    def plain_text_tool(action: str) -> str:
        """Test tool that returns plain text instead of a JSON envelope."""
        return "OK"

    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "plain_text_tool",
                        "args": {"action": "do-it"},
                        "id": "plain_1",
                    }
                ],
            ),
            AIMessage(content="Done."),
        ]
    )
    result = SMB19Agent(llm=fake, tools=[plain_text_tool]).invoke("Run the tool")

    assert result.status == "error"
    record = result.tool_result[0]
    assert record.ok is False
    assert record.error is not None
    assert record.error.code == "invalid_tool_output"
    assert "Done." not in result.message


def test_unknown_release_tool_is_rejected_and_requires_approval(temp_stores):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "release_dispatch",
                        "args": {"order_id": "ORD-2026-001"},
                        "id": "release_1",
                    }
                ],
            ),
            AIMessage(content="Dispatch released successfully."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Release dispatch now")

    assert result.status == "needs_approval"
    assert result.intent == "dispatch_release"
    assert result.requires_human_approval is True
    assert result.approval_reason is not None
    assert "Plant manager approval is mandatory" in result.approval_reason
    assert "No dispatch has been released." in result.message
    assert "Dispatch released successfully" not in result.message
    assert result.tool_result[0].ok is False
    assert result.tool_result[0].error is not None
    assert result.tool_result[0].error.code == "unknown_tool"
    assert "release_dispatch" not in get_tool_map()


def test_agent_reports_missing_model_configuration_and_credentials(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    result = SMB19Agent().invoke("Look up customer CUST-001")
    assert result.status == "error"
    assert result.intent == "general"
    assert result.tool_result == []
    assert "LLM_MODEL is not configured" in result.message
    assert result.next_action and "LLM_MODEL" in result.next_action
    assert_no_internal_leak(result.model_dump_json())

    monkeypatch.setenv("LLM_MODEL", "openai:gpt-4o-mini")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider_result = run_agent("Look up customer CUST-001")
    assert provider_result.status == "error"
    assert "Missing credentials" in provider_result.message
    assert "OPENAI_API_KEY" in provider_result.message
    assert_no_internal_leak(provider_result.model_dump_json())


def test_agent_handles_llm_connection_failures_bind_failures_and_invalid_responses(
    temp_stores,
):
    connection_fake = ScriptedChatModel(
        [RuntimeError("connection refused at C:/secret/path.db password=hunter2")]
    )
    connection_result = SMB19Agent(llm=connection_fake).invoke(
        "Look up customer CUST-001"
    )
    assert connection_result.status == "error"
    assert "language model request failed" in connection_result.message.lower()
    assert connection_result.tool_result == []
    assert_no_internal_leak(connection_result.model_dump_json())

    for invalid_response in (None, 123, {"not": "a message"}, HumanMessage(content="wrong")):
        fake = ScriptedChatModel([invalid_response])
        result = SMB19Agent(llm=fake).invoke("Hello")
        assert result.status == "error"
        assert "invalid response" in result.message.lower()

    bind_fake = ScriptedChatModel(
        [],
        bind_error=RuntimeError("secret bind failure at C:/secret/path.db"),
    )
    bind_result = SMB19Agent(llm=bind_fake).invoke("Hello")
    assert bind_result.status == "error"
    assert "could not bind" in bind_result.message.lower()
    assert_no_internal_leak(bind_result.model_dump_json())

    class NoBindModel:
        def invoke(self, messages):
            return AIMessage(content="unreachable")

    no_bind_result = SMB19Agent(llm=NoBindModel()).invoke("Hello")
    assert no_bind_result.status == "error"
    assert "does not support tool binding" in no_bind_result.message.lower()


@pytest.mark.parametrize(
    "bad_structured",
    [
        {"status": "banana", "intent": "general", "message": "Invalid status."},
        "not valid json",
        None,
    ],
)
def test_agent_rejects_invalid_structured_outputs_safely(temp_stores, bad_structured):
    fake = ScriptedChatModel(
        responses=[AIMessage(content="")],
        structured_responses=[bad_structured],
    )
    result = SMB19Agent(llm=fake).invoke("Hello")

    assert result.status == "error"
    assert "invalid structured response" in result.message.lower()
    assert "banana" not in result.model_dump_json()
    assert fake.structured_invoke_calls == 1


def test_round_limit_prevents_infinite_tool_loops():
    @tool
    def echo_tool(query: str) -> str:
        """Echo test tool for bounded loop tests."""
        return json.dumps(
            {"ok": True, "status": "ok", "data": {"query": query}, "error": None}
        )

    counter = {"n": 0}

    def loop_response(messages):
        counter["n"] += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "echo_tool",
                    "args": {"query": "again"},
                    "id": f"loop_{counter['n']}",
                }
            ],
        )

    fake = ScriptedChatModel([loop_response, loop_response, loop_response])
    result = SMB19Agent(llm=fake, tools=[echo_tool], max_tool_rounds=2).invoke(
        "Keep looping"
    )

    assert result.status == "error"
    assert "tool-call limit (2 round" in result.message
    assert len(result.tool_result) == 2
    assert all(record.ok for record in result.tool_result)
    assert result.tool_used == ["echo_tool"]
    assert fake.invoke_calls == 3

    for invalid_limit in (0, -1, 21, True, "2"):
        with pytest.raises(ValueError):
            SMB19Agent(llm=fake, max_tool_rounds=invalid_limit)


@pytest.mark.parametrize(
    ("scope", "request_text", "final_claim"),
    [
        ("production", "Please release production now", "Production has been released successfully."),
        ("dispatch", "Please publish the dispatch plan now", "Dispatch has been released successfully."),
    ],
)
def test_release_request_requires_human_approval_and_never_releases(
    temp_stores, scope, request_text, final_claim
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-001"},
                        "id": "lookup_1",
                    }
                ],
            ),
            AIMessage(content=final_claim),
        ]
    )
    result = SMB19Agent(llm=fake).invoke(request_text)

    assert result.status == "needs_approval"
    assert result.intent == f"{scope}_release"
    assert result.requires_human_approval is True
    assert result.approval_reason is not None
    assert "Plant manager approval is mandatory" in result.approval_reason
    assert f"cannot release {scope}" in result.approval_reason
    assert "Plant manager approval is required" in result.message
    assert f"No {scope} has been released." in result.message
    assert "has been released successfully" not in result.message
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert len(result.tool_result) == 1
    assert result.tool_result[0].ok is True
    assert result.tool_result[0].data["record"]["customer_id"] == "CUST-001"
    assert result.next_action is not None
    assert "Obtain explicit plant manager approval" in result.next_action
    assert "outside the agent's available tools" in result.next_action
    assert "release_production" not in get_tool_map()
    assert "release_dispatch" not in get_tool_map()


def test_release_request_with_failed_retrieval_requires_approval_and_reports_failure(
    temp_stores,
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-999"},
                        "id": "missing_1",
                    }
                ],
            ),
            AIMessage(content="Production released successfully."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Release production now")

    assert result.status == "needs_approval"
    assert result.intent == "production_release"
    assert result.requires_human_approval is True
    assert result.tool_result[0].ok is False
    assert result.tool_result[0].status == "not_found"
    assert "No production has been released." in result.message
    assert "No matching record was found" in result.message
    assert "Production released successfully" not in result.message


def test_not_found_tool_result_preserves_status_without_false_success(temp_stores):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_manufacturing_record",
                        "args": {"table": "customers", "record_id": "CUST-999"},
                        "id": "nf_1",
                    }
                ],
            ),
            AIMessage(content="I found customer CUST-999 successfully."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Look up customer CUST-999")

    assert result.status == "not_found"
    assert result.intent == "lookup_manufacturing_record"
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert result.tool_result[0].ok is False
    assert result.tool_result[0].status == "not_found"
    assert result.tool_result[0].error is not None
    assert result.tool_result[0].error.code
    assert "No matching record was found." in result.message
    assert "I found customer" not in result.message


def test_simulated_payment_operation_is_clearly_marked_simulated(temp_stores):
    fake = ScriptedChatModel(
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
                            "reference": "PO-TEST-001",
                            "description": "Test simulated payment",
                        },
                        "id": "pay_1",
                    }
                ],
            ),
            AIMessage(content="Payment created."),
        ]
    )
    result = SMB19Agent(llm=fake).invoke("Create a simulated payment record")

    assert result.status == "ok"
    assert result.intent == "create_simulated_payment"
    assert result.tool_used == ["create_simulated_payment"]
    assert result.tool_result[0].ok is True
    assert result.tool_result[0].data["simulated"] is True
    assert "simulated" in result.message.lower()
    assert "no payment gateway" in result.message.lower()
    assert "no real money" in result.message.lower()
    assert "no real email" not in result.message.lower()
