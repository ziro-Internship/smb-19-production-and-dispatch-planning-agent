"""Shared offline helpers for Day 8 prompt/LLM layer tests (not a test module)."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

from app.database import create_schema, quote_identifier


def create_temp_smb19_db(db_path: Path) -> Path:
    """Create a minimal temporary SMB-19 database with two fictional customers."""
    connection = sqlite3.connect(db_path)
    try:
        create_schema(connection)
        customers = [
            {
                "customer_id": "CUST-001",
                "customer_name": "Alpha Precision Works (Fictional)",
                "city": "Pune",
                "state": "Maharashtra",
                "contact_name": "Asha Rao (Fictional)",
                "contact_email": "alpha@customer-001-fictional.example",
                "contact_phone": "+91-00000-10001",
                "status": "active",
                "created_at": "2026-11-18T09:00:00",
                "notes": "Fictional test customer record.",
            },
            {
                "customer_id": "CUST-002",
                "customer_name": "Beta Components (Fictional)",
                "city": "Chennai",
                "state": "Tamil Nadu",
                "contact_name": "Bala Iyer (Fictional)",
                "contact_email": "beta@customer-002-fictional.example",
                "contact_phone": "+91-00000-10002",
                "status": "active",
                "created_at": "2026-11-18T09:01:00",
                "notes": "Fictional test customer record.",
            },
        ]
        columns = list(customers[0])
        sql = (
            f"INSERT INTO {quote_identifier('customers')} "
            f"({', '.join(quote_identifier(column) for column in columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})"
        )
        connection.executemany(
            sql, [tuple(row[column] for column in columns) for row in customers]
        )
        connection.commit()
    finally:
        connection.close()
    return db_path


class ScriptedChatModel:
    """Offline fake chat model with scripted responses and structured output.

    ``responses`` and ``structured_responses`` items may be:
    - a response value (e.g. ``AIMessage``, dict, string, or structured model);
    - an exception instance (raised to simulate failures);
    - a callable receiving the current message list and returning a response.

    If ``structured_responses`` is ``None``, ``with_structured_output`` raises
    ``NotImplementedError`` so the agent exercises its validated fallback.
    """

    def __init__(
        self,
        responses: Sequence[Any] | None = None,
        structured_responses: Sequence[Any] | None = None,
        *,
        bind_error: Exception | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._structured_responses = (
            None if structured_responses is None else list(structured_responses)
        )
        self.bind_error = bind_error
        self.bound_tools: list[Any] = []
        self.received_messages: list[list[BaseMessage]] = []
        self.structured_received_messages: list[list[BaseMessage]] = []
        self.structured_schema: Any = None
        self.bind_calls = 0
        self.invoke_calls = 0
        self.structured_invoke_calls = 0

    def bind_tools(self, tools: Sequence[Any]) -> "ScriptedChatModel":
        self.bind_calls += 1
        if self.bind_error is not None:
            raise self.bind_error
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> Any:
        self.invoke_calls += 1
        self.received_messages.append(list(messages))
        if not self._responses:
            raise AssertionError("No scripted chat response left.")
        item = self._responses.pop(0)
        return self._resolve(item, messages)

    def with_structured_output(self, schema: Any) -> Any:
        if self._structured_responses is None:
            raise NotImplementedError(
                "Structured output is not supported by this fake model."
            )
        self.structured_schema = schema
        outer = self

        class _StructuredRunner:
            def invoke(self, messages: list[BaseMessage]) -> Any:
                outer.structured_invoke_calls += 1
                outer.structured_received_messages.append(list(messages))
                if not outer._structured_responses:
                    raise AssertionError("No scripted structured response left.")
                item = outer._structured_responses.pop(0)
                return outer._resolve(item, messages)

        return _StructuredRunner()

    @staticmethod
    def _resolve(item: Any, messages: list[BaseMessage]) -> Any:
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, Callable):
            return item(messages)
        return item


def assert_no_internal_leak(text: str, *, extra: Sequence[str] = ()) -> None:
    lowered = text.lower()
    for fragment in (
        "traceback",
        "hunter2",
        "password=",
        "runtimeerror",
        "c:/secret",
        "select ",
        "sqlite_master",
        *extra,
    ):
        assert fragment.lower() not in lowered, f"leaked internal fragment: {fragment!r}"
