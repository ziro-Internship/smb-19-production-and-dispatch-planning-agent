"""LLM configuration and offline fallback for the SMB-19 agent (Days 1, 8).

The project uses one optional model provider, selected by ``LLM_MODEL`` (see
``.env.example``). When ``LLM_MODEL`` is empty, :func:`get_llm` keeps returning
the template :class:`OfflineLLM` so the scaffold graph, evals and tests work
without credentials. The Day 8 agent layer calls
``get_llm(require_model=True)`` so a missing model or missing provider
credentials produce a clear configuration error instead of silently falling
back to the rule-based stand-in.

No credentials are hardcoded and no provider call is made while importing this
module or constructing a chat model object.
"""
from __future__ import annotations

import math
import os
import re
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

LLM_MODEL_ENV_VAR = "LLM_MODEL"
LLM_TEMPERATURE_ENV_VAR = "LLM_TEMPERATURE"
DEFAULT_TEMPERATURE = 0.0
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0

# Environment variables expected by the provider integrations documented in
# .env.example (plus Anthropic for completeness if installed later).
PROVIDER_CREDENTIAL_ENV_VARS: dict[str, str] = {
    "google_genai": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

LLM_NOT_CONFIGURED_MESSAGE = (
    "LLM_MODEL is not configured. Set LLM_MODEL (for example "
    "google_genai:gemini-2.5-flash) and the matching provider API key in .env, "
    "or pass an LLM instance explicitly."
)


class LLMConfigurationError(RuntimeError):
    """Safe, user-facing error for missing model configuration or credentials."""


class OfflineLLM:
    """Rule-based stand-in for an LLM. Good enough to test the wiring, not to ship."""

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"Here is what I found: {last.content}")
        text = last.content if isinstance(last, HumanMessage) else ""
        text = text if isinstance(text, str) else str(text)
        found = re.search(r"(?:find|look ?up|search)\s+(.+)", text, re.I)
        if found:
            return _call("lookup_record", {"query": found.group(1).strip(" .?!")})
        sent = re.search(r"(?:send|message)\s+(\w+)\s*[:,-]\s*(.+)", text, re.I)
        if sent:
            return _call("send_message", {"to": sent.group(1), "text": sent.group(2).strip()})
        return AIMessage(content="I can look up records ('find <name or city>') or send a message ('send <name>: <text>').")


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])


def _resolve_temperature(temperature: float | int | None) -> float:
    """Resolve and validate the sampling temperature from an argument or env."""
    if temperature is None:
        raw = os.getenv(LLM_TEMPERATURE_ENV_VAR, "").strip()
        if not raw:
            return DEFAULT_TEMPERATURE
        try:
            value = float(raw)
        except ValueError:
            raise LLMConfigurationError(
                f"{LLM_TEMPERATURE_ENV_VAR} must be a number between "
                f"{MIN_TEMPERATURE:g} and {MAX_TEMPERATURE:g}."
            ) from None
    else:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise LLMConfigurationError(
                f"LLM temperature must be a number between "
                f"{MIN_TEMPERATURE:g} and {MAX_TEMPERATURE:g}."
            )
        value = float(temperature)

    if not math.isfinite(value) or not (MIN_TEMPERATURE <= value <= MAX_TEMPERATURE):
        raise LLMConfigurationError(
            f"LLM temperature must be a number between "
            f"{MIN_TEMPERATURE:g} and {MAX_TEMPERATURE:g}."
        )
    return value


def _check_provider_credentials(model: str) -> None:
    """Check known provider credentials before importing/calling a provider."""
    provider, separator, _model_name = model.partition(":")
    if not separator:
        return
    credential_var = PROVIDER_CREDENTIAL_ENV_VARS.get(provider.strip().lower())
    if credential_var and not os.getenv(credential_var, "").strip():
        raise LLMConfigurationError(
            f"Missing credentials for provider '{provider.strip()}'. "
            f"Set {credential_var} in .env or the process environment."
        )


def get_llm(
    *,
    require_model: bool = False,
    temperature: float | int | None = None,
):
    """Return the configured chat model or the offline fallback.

    Precedence and behaviour:
    - ``LLM_MODEL`` empty and ``require_model=False`` (the default, used by the
      original template graph/evals): return :class:`OfflineLLM`.
    - ``LLM_MODEL`` empty and ``require_model=True`` (Day 8 agent layer): raise
      :class:`LLMConfigurationError` with a clear setup message.
    - ``LLM_MODEL`` set: validate known provider credentials, then initialize
      the provider through ``langchain.chat_models.init_chat_model`` using the
      optional ``LLM_TEMPERATURE`` setting (default 0). No API request is made
      during initialization.

    Errors are wrapped in :class:`LLMConfigurationError` with safe messages;
    raw provider exceptions and environment values are never returned.
    """
    model = os.getenv(LLM_MODEL_ENV_VAR, "").strip()
    if not model:
        if require_model:
            raise LLMConfigurationError(LLM_NOT_CONFIGURED_MESSAGE)
        return OfflineLLM()

    resolved_temperature = _resolve_temperature(temperature)
    _check_provider_credentials(model)

    try:
        from langchain.chat_models import init_chat_model

        return init_chat_model(model, temperature=resolved_temperature)
    except LLMConfigurationError:
        raise
    except Exception:
        provider, separator, _model_name = model.partition(":")
        provider_name = provider.strip().lower() if separator else "configured"
        raise LLMConfigurationError(
            f"Unable to initialize the {provider_name} language model. "
            "Check LLM_MODEL, install the matching LangChain provider package "
            "(for example langchain-openai or langchain-google-genai), and "
            "verify the provider credentials."
        ) from None
