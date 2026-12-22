"""Reusable LangChain tool registry for the Day 8 SMB-19 prompt layer.

Only the existing, reviewed Day 6 and Day 7 ``@tool`` wrappers are registered.
The template demo tools (``lookup_record``, ``send_message``) and tools that
perform a real-world action are intentionally excluded. There are no production
release, dispatch release, real messaging, real payment or external calendar
tools.

``get_agent_tools()`` returns a fresh list on each call so callers cannot
mutate the shared registry. Tool names are validated for uniqueness and the
expected names are checked at import time.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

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

# Category -> ordered tool names exposed to the Day 8 agent.
TOOL_CATEGORIES: dict[str, tuple[str, ...]] = {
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

_RAW_TOOLS: tuple[BaseTool, ...] = (
    lookup_manufacturing_record,
    search_manufacturing_records,
    prepare_mock_message,
    send_mock_message,
    get_mock_message,
    search_mock_messages,
    create_simulated_payment,
    get_simulated_payment,
    search_simulated_payments,
    update_simulated_payment_status,
    create_planning_event,
    get_calendar_event,
    search_calendar_events,
    update_calendar_event,
    cancel_calendar_event,
    register_manufacturing_document,
    get_manufacturing_document,
    search_manufacturing_documents,
)

# Flat, ordered tuple of every approved tool name.
AGENT_TOOL_NAMES: tuple[str, ...] = tuple(
    name for names in TOOL_CATEGORIES.values() for name in names
)


def _validate_registry(tools: tuple[BaseTool, ...]) -> None:
    names = [getattr(tool, "name", None) for tool in tools]
    if len(tools) != len(AGENT_TOOL_NAMES):
        raise RuntimeError("SMB-19 agent tool registry is incomplete.")
    if any(not isinstance(tool, BaseTool) for tool in tools):
        raise RuntimeError("SMB-19 agent tools must be LangChain BaseTool instances.")
    if any(not isinstance(name, str) or not name for name in names):
        raise RuntimeError("Every SMB-19 agent tool must have a non-empty name.")
    if len(set(names)) != len(names):
        raise RuntimeError("Duplicate tool names in the SMB-19 agent tool registry.")
    if set(names) != set(AGENT_TOOL_NAMES):
        raise RuntimeError("SMB-19 agent tool registry does not match TOOL_CATEGORIES.")
    for tool in tools:
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise RuntimeError(f"Tool '{tool.name}' must have a non-empty description.")
        if getattr(tool, "args_schema", None) is None:
            raise RuntimeError(f"Tool '{tool.name}' must define an argument schema.")


_validate_registry(_RAW_TOOLS)


def get_agent_tools() -> list[BaseTool]:
    """Return a fresh ordered list of the approved SMB-19 LangChain tools."""
    return list(_RAW_TOOLS)


def get_tool_map() -> dict[str, BaseTool]:
    """Return a name -> tool mapping for the approved SMB-19 tools."""
    return {tool.name: tool for tool in _RAW_TOOLS}


def get_tools_by_category(category: str) -> list[BaseTool]:
    """Return approved tools for one category.

    Raises:
        ValueError: if ``category`` is not one of ``TOOL_CATEGORIES``.
    """
    if not isinstance(category, str) or category not in TOOL_CATEGORIES:
        raise ValueError(f"Unknown SMB-19 tool category: {category!r}")
    tool_map = get_tool_map()
    return [tool_map[name] for name in TOOL_CATEGORIES[category]]


def get_tool_category(tool_name: str) -> str | None:
    """Return the category for an approved tool name, or ``None`` if unknown."""
    for category, names in TOOL_CATEGORIES.items():
        if tool_name in names:
            return category
    return None


def validate_tool_registry(tools: list[BaseTool] | tuple[BaseTool, ...]) -> None:
    """Re-validate an arbitrary tool list for uniqueness and basic safety."""
    if not isinstance(tools, (list, tuple)) or not tools:
        raise ValueError("At least one LangChain tool is required.")
    names: list[str] = []
    for tool in tools:
        if not isinstance(tool, BaseTool):
            raise ValueError("All agent tools must be LangChain BaseTool instances.")
        name = getattr(tool, "name", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every agent tool must have a non-empty name.")
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise ValueError(f"Tool '{name}' must have a non-empty description.")
        if getattr(tool, "args_schema", None) is None:
            raise ValueError(f"Tool '{name}' must define an argument schema.")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("Agent tool names must be unique.")


__all__ = [
    "TOOL_CATEGORIES",
    "AGENT_TOOL_NAMES",
    "get_agent_tools",
    "get_tool_map",
    "get_tools_by_category",
    "get_tool_category",
    "validate_tool_registry",
]
