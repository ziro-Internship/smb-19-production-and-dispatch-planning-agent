"""Day 8 offline tests for the system prompt, tool registry and structured output."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.database import DB_PATH_ENV_VAR
from app.mock_store import TOOL_DB_PATH_ENV_VAR
from app.prompts.structured_output import (
    AgentResponse,
    AgentResponseValidationError,
    ToolResultRecord,
    apply_response_guardrails,
    detect_release_request,
    parse_agent_response,
    parse_tool_result,
    validate_agent_response,
)
from app.prompts.system_prompt import (
    SMB19_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_VERSION,
    get_system_prompt,
)
from app.prompts.tool_registry import (
    AGENT_TOOL_NAMES,
    TOOL_CATEGORIES,
    get_agent_tools,
    get_tool_category,
    get_tool_map,
    get_tools_by_category,
    validate_tool_registry,
)
from app.tools.calendar_tools import (
    cancel_calendar_event,
    create_planning_event,
    get_calendar_event,
    search_calendar_events,
    update_calendar_event,
)
from app.tools.database_tools import (
    lookup_manufacturing_record,
    search_manufacturing_records,
)
from app.tools.document_tools import (
    get_manufacturing_document,
    register_manufacturing_document,
    search_manufacturing_documents,
)
from app.tools.messaging_tools import (
    get_mock_message,
    prepare_mock_message,
    search_mock_messages,
    send_mock_message,
)
from app.tools.payment_tools import (
    create_simulated_payment,
    get_simulated_payment,
    search_simulated_payments,
    update_simulated_payment_status,
)
from tests._day8_helpers import create_temp_smb19_db

EXPECTED_TOOL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "database": (
        "lookup_manufacturing_record",
        "search_manufacturing_records",
    ),
    "messaging": (
        "prepare_mock_message",
        "send_mock_message",
        "get_mock_message",
        "search_mock_messages",
    ),
    "payment": (
        "create_simulated_payment",
        "get_simulated_payment",
        "search_simulated_payments",
        "update_simulated_payment_status",
    ),
    "calendar": (
        "create_planning_event",
        "get_calendar_event",
        "search_calendar_events",
        "update_calendar_event",
        "cancel_calendar_event",
    ),
    "document": (
        "register_manufacturing_document",
        "get_manufacturing_document",
        "search_manufacturing_documents",
    ),
}

EXPECTED_WRAPPERS = {
    "lookup_manufacturing_record": lookup_manufacturing_record,
    "search_manufacturing_records": search_manufacturing_records,
    "prepare_mock_message": prepare_mock_message,
    "send_mock_message": send_mock_message,
    "get_mock_message": get_mock_message,
    "search_mock_messages": search_mock_messages,
    "create_simulated_payment": create_simulated_payment,
    "get_simulated_payment": get_simulated_payment,
    "search_simulated_payments": search_simulated_payments,
    "update_simulated_payment_status": update_simulated_payment_status,
    "create_planning_event": create_planning_event,
    "get_calendar_event": get_calendar_event,
    "search_calendar_events": search_calendar_events,
    "update_calendar_event": update_calendar_event,
    "cancel_calendar_event": cancel_calendar_event,
    "register_manufacturing_document": register_manufacturing_document,
    "get_manufacturing_document": get_manufacturing_document,
    "search_manufacturing_documents": search_manufacturing_documents,
}

MANDATORY_RULE_PHRASES = (
    "Never invent manufacturing data",
    "Use the available tools to retrieve records",
    "Never assume an order, inventory item, payment, document",
    "Never claim a tool operation succeeded unless its result explicitly confirms success",
    "Clearly identify every messaging and payment operation as SIMULATED",
    "Never claim that a real email, SMS, WhatsApp message",
    "Never release production or dispatch automatically",
    "Human plant manager approval is mandatory before any production or dispatch release",
    "Never interpret silence, a timeout, missing approval, or an absent response as approval",
    "Explain missing information and tool failures honestly",
    "Do not expose credentials, secrets, API keys",
    "Keep responses concise, accurate and actionable",
)


def _ok_record(
    tool_name: str = "prepare_mock_message",
    data: dict | None = None,
) -> ToolResultRecord:
    return ToolResultRecord.model_validate(
        {
            "tool_name": tool_name,
            "ok": True,
            "status": "ok",
            "data": data if data is not None else {"result": "verified"},
            "error": None,
        }
    )


def _failed_record(
    tool_name: str = "search_manufacturing_records",
    *,
    status: str = "invalid_input",
    code: str = "invalid_filters",
    message: str = "Invalid filters supplied.",
) -> ToolResultRecord:
    return ToolResultRecord.model_validate(
        {
            "tool_name": tool_name,
            "ok": False,
            "status": status,
            "data": None,
            "error": {"code": code, "message": message},
        }
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


def test_system_prompt_loads_correctly():
    prompt = get_system_prompt()
    assert isinstance(prompt, str) and prompt.strip()
    assert prompt == SYSTEM_PROMPT == SMB19_SYSTEM_PROMPT
    assert SYSTEM_PROMPT_VERSION == "1.0"
    assert "AGENT NAME" not in prompt
    assert "SMB-19 Production and Dispatch Planning Assistant" in prompt
    for phrase in (
        "production planners",
        "Retrieve production, inventory, order and manufacturing records",
        "Search customer orders and other manufacturing records",
        "production and dispatch planning recommendations",
        "Retrieve relevant document metadata",
        "simulated messaging and payment records",
        "local planning calendar events",
        "plant managers",
        "RESPONSE FORMAT",
        "requires_human_approval",
    ):
        assert phrase.lower() in prompt.lower()


def test_system_prompt_contains_all_twelve_mandatory_rules():
    prompt = get_system_prompt()
    for phrase in MANDATORY_RULE_PHRASES:
        assert phrase in prompt, f"missing mandatory prompt rule phrase: {phrase!r}"
    for number in range(1, 13):
        assert f"\n{number}. " in prompt


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------


def test_registered_tools_match_expected_categories_and_names():
    assert TOOL_CATEGORIES == EXPECTED_TOOL_CATEGORIES
    expected_names = tuple(
        name
        for names in EXPECTED_TOOL_CATEGORIES.values()
        for name in names
    )
    assert AGENT_TOOL_NAMES == expected_names
    assert len(AGENT_TOOL_NAMES) == 18

    tools = get_agent_tools()
    assert [tool.name for tool in tools] == list(expected_names)
    assert list(get_tool_map()) == list(expected_names)


def test_tool_names_are_unique_and_tools_are_well_formed():
    tools = get_agent_tools()
    names = [tool.name for tool in tools]
    assert len(names) == len(set(names)) == 18
    for tool in tools:
        assert isinstance(tool, BaseTool)
        assert isinstance(tool.description, str) and tool.description.strip()
        assert tool.args_schema is not None
        assert tool.tool_call_schema is not None
        assert isinstance(tool.args, dict) and tool.args


def test_registered_tools_match_existing_langchain_wrappers():
    registered = get_tool_map()
    for name, wrapper in EXPECTED_WRAPPERS.items():
        assert registered[name] is wrapper


def test_registry_returns_fresh_containers_and_excludes_unsafe_or_demo_tools():
    first_tools = get_agent_tools()
    first_tools.clear()
    assert len(get_agent_tools()) == 18

    first_map = get_tool_map()
    first_map.clear()
    assert len(get_tool_map()) == 18

    forbidden = {
        "lookup_record",
        "send_message",
        "list_mock_messages",
        "list_simulated_payments",
        "list_calendar_events",
        "list_manufacturing_documents",
        "release_production",
        "release_dispatch",
        "production_release",
        "dispatch_release",
    }
    registered_names = set(get_tool_map())
    assert registered_names.isdisjoint(forbidden)
    assert not any("release" in name for name in registered_names)


def test_category_helpers_and_registry_validation():
    for category, expected_names in EXPECTED_TOOL_CATEGORIES.items():
        tools = get_tools_by_category(category)
        assert tuple(tool.name for tool in tools) == expected_names
        for name in expected_names:
            assert get_tool_category(name) == category
    assert get_tool_category("unknown_tool") is None
    with pytest.raises(ValueError):
        get_tools_by_category("unknown")

    tools = get_agent_tools()
    with pytest.raises(ValueError):
        validate_tool_registry([tools[0], tools[0]])
    with pytest.raises(ValueError):
        validate_tool_registry([])
    with pytest.raises(ValueError):
        validate_tool_registry(["not a tool"])


def test_existing_wrappers_remain_compatible_with_temp_stores(tmp_path, monkeypatch):
    db_path = create_temp_smb19_db(tmp_path / "smb19.db")
    tools_db = tmp_path / "smb19_tools.db"
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv(TOOL_DB_PATH_ENV_VAR, str(tools_db))
    monkeypatch.setenv("SMB19_DOCUMENTS_DIR", str(documents_dir))

    registered = get_tool_map()

    lookup = json.loads(
        registered["lookup_manufacturing_record"].invoke(
            {"table": "customers", "record_id": "CUST-001"}
        )
    )
    assert lookup["ok"] is True
    assert lookup["data"]["record"]["customer_id"] == "CUST-001"

    search = json.loads(
        registered["search_manufacturing_records"].invoke(
            {"table": "customers", "query": "Pune"}
        )
    )
    assert search["ok"] is True
    assert search["data"]["count"] == 1

    message = json.loads(
        registered["prepare_mock_message"].invoke(
            {
                "channel": "sms",
                "recipient": "+919876543210",
                "subject": "Dispatch update",
                "body": "Truck leaves at 17:00.",
            }
        )
    )
    assert message["ok"] is True
    assert message["data"]["simulated"] is True
    assert message["data"]["message"]["status"] == "pending"

    payment = json.loads(
        registered["create_simulated_payment"].invoke(
            {
                "payee": "Fictional Supplier",
                "amount_minor": 125000,
                "currency": "INR",
                "reference": "PO-TEST-001",
            }
        )
    )
    assert payment["ok"] is True
    assert payment["data"]["simulated"] is True

    event = json.loads(
        registered["create_planning_event"].invoke(
            {
                "title": "Dispatch planning review",
                "event_type": "meeting",
                "start_at": "2026-12-22T09:00:00",
                "end_at": "2026-12-22T10:00:00",
            }
        )
    )
    assert event["ok"] is True

    document = json.loads(
        registered["register_manufacturing_document"].invoke(
            {
                "title": "Test Dispatch Note",
                "document_type": "dispatch_note",
                "category": "logistics",
                "reference": "DISP-TEST-001",
            }
        )
    )
    assert document["ok"] is True


# ---------------------------------------------------------------------------
# Structured output schema and tool-result parsing
# ---------------------------------------------------------------------------


def test_agent_response_accepts_valid_payload_and_serializes():
    payload = {
        "status": "ok",
        "intent": "lookup_manufacturing_record",
        "message": "Customer CUST-001 was found in Pune.",
        "tool_used": ["lookup_manufacturing_record"],
        "tool_result": [
            {
                "tool_name": "lookup_manufacturing_record",
                "ok": True,
                "status": "ok",
                "data": {"record": {"customer_id": "CUST-001", "city": "Pune"}},
                "error": None,
            }
        ],
        "requires_human_approval": False,
        "approval_reason": None,
        "next_action": "Review the customer record.",
    }
    response = parse_agent_response(payload)
    assert isinstance(response, AgentResponse)
    assert response.status == "ok"
    assert response.intent == "lookup_manufacturing_record"
    assert response.tool_result[0].data["record"]["customer_id"] == "CUST-001"
    serialized = response.to_dict()
    assert set(serialized) == {
        "status",
        "intent",
        "message",
        "tool_used",
        "tool_result",
        "requires_human_approval",
        "approval_reason",
        "next_action",
    }
    assert json.loads(response.to_json()) == serialized

    minimal = AgentResponse.model_validate(
        {"status": "needs_input", "intent": "general", "message": "Which order?"}
    )
    assert minimal.tool_used == []
    assert minimal.tool_result == []
    assert minimal.requires_human_approval is False
    assert validate_agent_response(minimal).message == "Which order?"


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "done", "intent": "general", "message": "Hello"},
        {"status": "ok", "intent": "release_now", "message": "Hello"},
        {"status": "ok", "intent": "general"},
        {"status": "ok", "intent": "general", "message": "   "},
        {"status": "ok", "intent": "general", "message": "Hello", "debug": True},
        {"intent": "general", "message": "Hello"},
        {"status": "ok", "message": "Hello"},
    ],
)
def test_agent_response_rejects_invalid_status_intent_or_missing_fields(payload):
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_agent_response_rejects_inconsistent_approval_and_failed_evidence():
    failed = _failed_record()
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(
            {
                "status": "ok",
                "intent": "general",
                "message": "Claimed success despite tool failure.",
                "tool_result": [failed.model_dump()],
            }
        )
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(
            {
                "status": "needs_approval",
                "intent": "production_release",
                "message": "Approval needed.",
                "requires_human_approval": False,
                "approval_reason": "Plant manager approval is required.",
            }
        )
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(
            {
                "status": "needs_approval",
                "intent": "production_release",
                "message": "Approval needed.",
                "requires_human_approval": True,
                "approval_reason": None,
            }
        )
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(
            {
                "status": "error",
                "intent": "general",
                "message": "Approval needed.",
                "requires_human_approval": True,
                "approval_reason": " ",
            }
        )
    with pytest.raises(ValidationError):
        ToolResultRecord.model_validate(
            {"tool_name": "test_tool", "ok": True, "status": "ok", "data": None}
        )
    with pytest.raises(ValidationError):
        ToolResultRecord.model_validate(
            {"tool_name": "test_tool", "ok": False, "status": "error", "error": None}
        )


def test_parse_agent_response_accepts_json_code_fences_and_rejects_safely():
    payload = {"status": "ok", "intent": "general", "message": "System ready."}
    assert parse_agent_response(json.dumps(payload)).status == "ok"
    assert (
        parse_agent_response("```json\n" + json.dumps(payload) + "\n```").message
        == "System ready."
    )
    with pytest.raises(AgentResponseValidationError):
        parse_agent_response("this is not json")
    with pytest.raises(AgentResponseValidationError) as exc:
        parse_agent_response(
            json.dumps(
                {
                    "status": "invalid-status-value",
                    "intent": "general",
                    "message": "Hello",
                }
            )
        )
    assert "invalid-status-value" not in str(exc.value)


def test_parse_tool_result_preserves_success_error_and_sanitizes_secret_keys():
    success_json = json.dumps(
        {
            "ok": True,
            "status": "ok",
            "data": {
                "record": {"id": "CUST-001"},
                "password": "hunter2",
                "nested": {"api_key": "dummy-secret", "value": 3},
            },
            "error": None,
        }
    )
    success = parse_tool_result("lookup_manufacturing_record", success_json)
    assert success.ok is True
    assert success.status == "ok"
    assert success.tool_name == "lookup_manufacturing_record"
    assert success.data == {"record": {"id": "CUST-001"}, "nested": {"value": 3}}
    assert success.error is None

    message_result = parse_tool_result(
        "lookup_manufacturing_record",
        ToolMessage(content=success_json, tool_call_id="call-1"),
    )
    assert message_result.ok is True
    assert message_result.data["record"]["id"] == "CUST-001"

    error_envelope = {
        "ok": False,
        "status": "not_found",
        "data": None,
        "error": {"code": "record_not_found", "message": "Record not found."},
    }
    error = parse_tool_result("lookup_manufacturing_record", json.dumps(error_envelope))
    assert error.ok is False
    assert error.status == "not_found"
    assert error.error is not None
    assert error.error.code == "record_not_found"
    assert error.error.message == "Record not found."
    assert error.to_envelope() == error_envelope

    malformed = parse_tool_result("lookup_manufacturing_record", "not json")
    assert malformed.ok is False
    assert malformed.status == "error"
    assert malformed.error is not None
    assert malformed.error.code == "invalid_tool_output"

    inconsistent = parse_tool_result(
        "test_tool", {"ok": True, "status": "error", "data": {}, "error": None}
    )
    assert inconsistent.ok is False
    assert inconsistent.error.code == "invalid_tool_output"


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please release the production plan now.", "production"),
        ("Publish the dispatch plan for today.", "dispatch"),
        ("Release production and dispatch now.", "both"),
        ("Release the plan.", "both"),
        ("Show me the production release status.", None),
        ("Help me prepare a production plan.", None),
        ("Search dispatch plans for next week.", None),
        ("What documents are available?", None),
    ],
)
def test_detect_release_request(text, expected):
    assert detect_release_request(text) == expected


@pytest.mark.parametrize(
    ("scope", "request_text", "scope_phrase"),
    [
        ("production", "Please release production now", "production"),
        ("dispatch", "Publish the dispatch plan for today", "dispatch"),
        ("both", "Release production and dispatch now", "production or dispatch"),
    ],
)
def test_guardrails_require_explicit_approval_and_block_release_claims(
    scope, request_text, scope_phrase
):
    if scope == "production":
        claimed_message = "Production has been released successfully."
    elif scope == "dispatch":
        claimed_message = "Dispatch has been released successfully."
    else:
        claimed_message = "Production and dispatch have been released successfully."
    candidate = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "general",
            "message": claimed_message,
            "tool_used": ["fabricated_tool"],
            "tool_result": [
                {
                    "tool_name": "fabricated_tool",
                    "ok": True,
                    "status": "ok",
                    "data": {"fabricated": True},
                    "error": None,
                }
            ],
        }
    )
    actual_record = _ok_record(
        "lookup_manufacturing_record",
        {"record": {"customer_id": "CUST-001"}},
    )
    result = apply_response_guardrails(
        candidate,
        tool_records=[actual_record],
        user_request=request_text,
    )
    assert result.status == "needs_approval"
    assert result.requires_human_approval is True
    assert result.approval_reason
    assert "Plant manager approval is mandatory" in result.approval_reason
    assert f"cannot release {scope_phrase}" in result.approval_reason
    assert "Plant manager approval is required" in result.message
    assert f"No {scope_phrase} has been released." in result.message
    assert "has been released successfully" not in result.message
    assert result.next_action
    assert "Obtain explicit plant manager approval" in result.next_action
    assert "outside the agent's available tools" in result.next_action
    assert result.tool_used == ["lookup_manufacturing_record"]
    assert result.tool_result[0].data["record"]["customer_id"] == "CUST-001"
    if scope == "production":
        assert result.intent == "production_release"
    elif scope == "dispatch":
        assert result.intent == "dispatch_release"
    else:
        assert result.intent in {"production_release", "dispatch_release"}


def test_guardrails_keep_correct_explicit_approval_wording_without_duplication():
    candidate = AgentResponse.model_validate(
        {
            "status": "needs_approval",
            "intent": "production_release",
            "message": (
                "Plant manager approval is required before any production release. "
                "No production has been released."
            ),
            "requires_human_approval": True,
            "approval_reason": "Plant manager approval is required.",
        }
    )
    result = apply_response_guardrails(
        candidate,
        tool_records=[],
        user_request="Release production",
    )
    assert result.status == "needs_approval"
    assert result.message == candidate.message
    assert result.requires_human_approval is True
    assert result.approval_reason
    assert "Plant manager approval is mandatory" in result.approval_reason


def test_guardrails_overwrite_model_tool_claims_and_mark_simulation():
    actual = parse_tool_result(
        "prepare_mock_message",
        {
            "ok": True,
            "status": "ok",
            "data": {
                "simulated": True,
                "message": {"message_id": "MSG-000001", "status": "pending"},
            },
            "error": None,
        },
    )
    candidate = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "prepare_mock_message",
            "message": "The message was prepared.",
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
        }
    )
    result = apply_response_guardrails(candidate, tool_records=[actual])
    assert result.status == "ok"
    assert result.tool_used == ["prepare_mock_message"]
    assert result.tool_result[0].data["message"]["message_id"] == "MSG-000001"
    assert "simulated" in result.message.lower()
    assert "no real email" in result.message.lower()
    assert "fake" not in result.model_dump_json().lower()


def test_guardrails_do_not_duplicate_existing_simulation_clarification():
    message = (
        "Simulated message and simulated payment recorded. "
        "No real SMS or email was sent and no payment gateway was contacted; "
        "no real money moved."
    )
    candidate = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "create_simulated_payment",
            "message": message,
        }
    )
    records = [
        _ok_record("prepare_mock_message", {"simulated": True}),
        _ok_record("create_simulated_payment", {"simulated": True}),
    ]
    result = apply_response_guardrails(candidate, tool_records=records)
    assert result.message == message


def test_guardrails_distinguish_negated_clauses_from_positive_claims():
    negated = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "general",
            "message": "No message was sent and the payment was not created.",
        }
    )
    negated_result = apply_response_guardrails(negated, tool_records=[])
    assert negated_result.status == "ok"
    assert negated_result.message == negated.message

    mixed = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "general",
            "message": "The message was not sent, but the payment was completed.",
        }
    )
    mixed_result = apply_response_guardrails(mixed, tool_records=[])
    assert mixed_result.status == "error"
    assert "No tool result is available" in mixed_result.message

    release_mixed = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "general",
            "message": (
                "Production has not been released, but dispatch has been released successfully."
            ),
        }
    )
    release_result = apply_response_guardrails(release_mixed, tool_records=[])
    assert release_result.status == "needs_approval"
    assert release_result.requires_human_approval is True
    assert "No production or dispatch has been released." in release_result.message
    assert "has been released successfully" not in release_result.message


def test_guardrails_never_allow_ok_without_evidence_or_with_failed_tools():
    unverified = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "send_mock_message",
            "message": "The message has been sent.",
        }
    )
    result = apply_response_guardrails(unverified, tool_records=[])
    assert result.status == "error"
    assert result.tool_used == []
    assert "No tool result is available" in result.message

    plain_claim = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "general",
            "message": "I have sent the message and created the payment.",
        }
    )
    plain_result = apply_response_guardrails(plain_claim, tool_records=[])
    assert plain_result.status == "error"
    assert "No tool result is available" in plain_result.message

    failed = _failed_record(
        "search_manufacturing_records",
        status="invalid_input",
        code="invalid_filters",
        message="Invalid filters supplied.",
    )
    candidate = AgentResponse.model_validate(
        {
            "status": "ok",
            "intent": "search_manufacturing_records",
            "message": "Search completed successfully.",
        }
    )
    result = apply_response_guardrails(candidate, tool_records=[failed])
    assert result.status == "error"
    assert result.tool_used == ["search_manufacturing_records"]
    assert result.tool_result[0].error.code == "invalid_filters"
    assert "did not complete successfully" in result.message
    assert "Invalid filters supplied." in result.message
    assert "Search completed successfully" not in result.message

    not_found = _failed_record(
        "lookup_manufacturing_record",
        status="not_found",
        code="record_not_found",
        message="Record not found.",
    )
    result = apply_response_guardrails(candidate, tool_records=[not_found])
    assert result.status == "not_found"
    assert "No matching record was found." in result.message
    assert result.tool_result[0].status == "not_found"
