"""Day 8 offline tests for LLM configuration and credential handling."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.llm import (
    LLM_TEMPERATURE_ENV_VAR,
    OfflineLLM,
    PROVIDER_CREDENTIAL_ENV_VARS,
    LLMConfigurationError,
    get_llm,
)

ROOT = Path(__file__).resolve().parents[1]
CHAT_MODELS = importlib.import_module("langchain.chat_models")


def test_get_llm_default_offline_mode_remains_compatible(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    result = get_llm()
    assert isinstance(result, OfflineLLM)
    assert isinstance(get_llm(require_model=False), OfflineLLM)


def test_get_llm_strict_mode_requires_model_configuration(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(LLMConfigurationError) as exc:
        get_llm(require_model=True)
    message = str(exc.value)
    assert "LLM_MODEL is not configured" in message
    assert "dummy" not in message.lower()


@pytest.mark.parametrize(
    ("provider", "credential_var"),
    [
        ("google_genai", "GOOGLE_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("groq", "GROQ_API_KEY"),
    ],
)
def test_get_llm_missing_provider_credentials_has_clear_error(
    monkeypatch, provider, credential_var
):
    assert PROVIDER_CREDENTIAL_ENV_VARS[provider] == credential_var

    def fail_init(*args, **kwargs):
        raise AssertionError("provider initialization must not run without credentials")

    monkeypatch.setattr(CHAT_MODELS, "init_chat_model", fail_init)
    monkeypatch.setenv("LLM_MODEL", f"{provider}:test-model")
    monkeypatch.delenv(credential_var, raising=False)
    with pytest.raises(LLMConfigurationError) as exc:
        get_llm(require_model=True)
    message = str(exc.value)
    assert "Missing credentials" in message
    assert credential_var in message
    assert "test-model" not in message


def test_get_llm_validates_temperature_and_passes_it_to_init(monkeypatch):
    sentinel = object()
    init_calls: list[tuple[str, dict]] = []

    def fake_init(model, **kwargs):
        init_calls.append((model, kwargs))
        return sentinel

    monkeypatch.setattr(CHAT_MODELS, "init_chat_model", fake_init)
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-not-a-secret")
    monkeypatch.delenv(LLM_TEMPERATURE_ENV_VAR, raising=False)

    assert get_llm(require_model=True) is sentinel
    assert init_calls[-1] == ("openai:gpt-4o-mini", {"temperature": 0.0})

    assert get_llm(temperature=0.3) is sentinel
    assert init_calls[-1][1] == {"temperature": 0.3}

    monkeypatch.setenv(LLM_TEMPERATURE_ENV_VAR, "0.65")
    assert get_llm() is sentinel
    assert init_calls[-1][1] == {"temperature": 0.65}


@pytest.mark.parametrize("value", ["abc", "-0.1", "2.1", "nan", "inf"])
def test_get_llm_rejects_invalid_temperature_env(monkeypatch, value):
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-not-a-secret")
    monkeypatch.setenv(LLM_TEMPERATURE_ENV_VAR, value)
    with pytest.raises(LLMConfigurationError) as exc:
        get_llm()
    assert "temperature" in str(exc.value).lower()


@pytest.mark.parametrize("temperature", [True, "0.2", -0.1, 2.5, float("nan")])
def test_get_llm_rejects_invalid_explicit_temperature(monkeypatch, temperature):
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-not-a-secret")
    with pytest.raises(LLMConfigurationError) as exc:
        get_llm(temperature=temperature)
    assert "temperature" in str(exc.value).lower()


def test_get_llm_wraps_provider_initialization_errors_safely(monkeypatch):
    def failing_init(*args, **kwargs):
        raise RuntimeError("secret-token=abc at C:/private/key.json")

    monkeypatch.setattr(CHAT_MODELS, "init_chat_model", failing_init)
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-not-a-secret")

    with pytest.raises(LLMConfigurationError) as exc:
        get_llm(require_model=True)
    message = str(exc.value)
    assert "Unable to initialize the openai language model" in message
    assert "secret-token" not in message
    assert "C:/private" not in message
    assert exc.value.__cause__ is None


def test_importing_llm_module_does_not_require_credentials_or_call_provider():
    env = os.environ.copy()
    env["LLM_MODEL"] = "openai:gpt-4o-mini"
    for variable in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        env.pop(variable, None)
    env.pop(LLM_TEMPERATURE_ENV_VAR, None)
    completed = subprocess.run(
        [sys.executable, "-c", "import app.llm; print('import-ok')"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "import-ok" in completed.stdout
