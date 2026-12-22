"""Shared assertions for Day 7 tool tests (not a test module)."""
from __future__ import annotations

import json
from typing import Any

INTERNAL_ERROR_FRAGMENTS = (
    "traceback",
    "operationalerror",
    "integrityerror",
    "databaseerror",
    "select ",
    "insert ",
    "update ",
    "delete ",
    "drop ",
    "file:",
    "password",
    "sqlite",
)


def assert_envelope_shape(result: dict[str, Any]) -> None:
    assert set(result) == {"ok", "status", "data", "error"}
    assert isinstance(result["ok"], bool)
    assert result["status"] in {"ok", "not_found", "invalid_input", "database_error"}
    if result["ok"]:
        assert result["status"] == "ok"
        assert isinstance(result["data"], dict)
        assert result["error"] is None
    else:
        assert result["status"] != "ok"
        assert result["data"] is None
        assert set(result["error"]) == {"code", "message"}
        assert isinstance(result["error"]["code"], str) and result["error"]["code"]
        assert isinstance(result["error"]["message"], str) and result["error"]["message"]


def assert_success(result: dict[str, Any]) -> dict[str, Any]:
    assert_envelope_shape(result)
    assert result["ok"] is True
    return result["data"]


def assert_error(
    result: dict[str, Any], *, status: str, code: str
) -> dict[str, str]:
    assert_envelope_shape(result)
    assert result["ok"] is False
    assert result["status"] == status
    assert result["error"]["code"] == code
    lowered = json.dumps(result).lower()
    for fragment in INTERNAL_ERROR_FRAGMENTS:
        assert fragment not in lowered, f"leaked internal fragment {fragment!r}"
    return result["error"]


def assert_invalid(result: dict[str, Any], code: str) -> dict[str, str]:
    return assert_error(result, status="invalid_input", code=code)


def assert_not_found(result: dict[str, Any], code: str) -> dict[str, str]:
    return assert_error(result, status="not_found", code=code)


def assert_database_error(result: dict[str, Any], code: str) -> dict[str, str]:
    return assert_error(result, status="database_error", code=code)
