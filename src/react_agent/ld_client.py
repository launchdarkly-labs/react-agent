"""LaunchDarkly AI SDK 1.x wiring for the ReAct agent.

Uses ``launchdarkly-ai-server`` 1.x (``init_client``, ``inspect_config``,
``parse_template``, ``create_handler``, and ``execute_and_track``) so model
selection, system prompts, and tool schemas come from LaunchDarkly AI configs
with automatic per-turn telemetry and graceful offline fallback.

By default, ``launchdarkly-ai-server`` 1.x captures prompt and response content
on OpenTelemetry spans emitted by SDK provider handlers and offline evaluation
runs (custom ``create_handler`` functions do not emit OpenTelemetry spans on
their own). To suppress span content capture, call::

    from launchdarkly_ai_server import SDKOptions, configure
    configure(options=SDKOptions(capture_content=False))
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from launchdarkly_ai_server import (
    init_client,
    inspect_config,
    parse_template,
)

from react_agent import prompts

load_dotenv()

AI_CONFIG_KEY = "react-agent"

# Cooldown before retrying init_client after a failed connection (avoids a 10s
# wait on every request when LaunchDarkly is unreachable).
CLIENT_RETRY_SECONDS = 60.0

DEFAULT_LD_CONTEXT: dict[str, Any] = {
    "kind": "user",
    "key": "anonymous-react-agent",
    "anonymous": True,
}

# Fallback config in AiConfigRep dict shape, used when LD_SDK_KEY is unset or
# LaunchDarkly is unreachable. No hardcoded temperature (Claude 5.5 and GPT-6
# reject it).
FALLBACK_CONFIG: dict[str, Any] = {
    "model": {
        "name": "claude-sonnet-5-5",
        "parameters": {},
        "custom": {"max_search_results": 10},
    },
    "provider": {"name": "anthropic"},
    "instructions": prompts.SYSTEM_PROMPT,
    "tools": {
        "search": {
            "name": "search",
            "description": "Search for general web results using the Tavily search engine.",
            "type": "function",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    },
}

# Explicit per-provider allowlist of model parameters forwarded to LangChain
# chat model constructors (never spread raw config parameters, which may contain
# app-level keys such as tools or max_search_results, or provider-incompatible
# keys such as reasoning_effort on Anthropic or top_k on OpenAI).
# Anthropic and OpenAI omit `temperature` (Claude 5.5 and GPT-6 reject it), and
# OpenAI omits `stop` because the Responses API payload builder drops it.
_DEFAULT_MODEL_PARAM_ALLOWLIST = frozenset(
    {
        "max_tokens",
        "stop",
        "temperature",
        "top_p",
    }
)

_MODEL_PARAM_ALLOWLIST: dict[str, frozenset[str]] = {
    "anthropic": frozenset(
        {
            "max_tokens",
            "stop_sequences",
            "top_k",
            "top_p",
        }
    ),
    "openai": frozenset(
        {
            "frequency_penalty",
            "max_completion_tokens",
            "max_tokens",
            "presence_penalty",
            "reasoning_effort",
            "seed",
            "top_p",
        }
    ),
    "google_genai": frozenset(
        {
            "max_tokens",
            "stop",
            "temperature",
            "top_k",
            "top_p",
        }
    ),
    "bedrock": frozenset(
        {
            "max_tokens",
            "stop_sequences",
            "temperature",
            "top_p",
        }
    ),
    "mistralai": frozenset(
        {
            "max_tokens",
            "temperature",
            "top_p",
        }
    ),
    "fireworks": frozenset(
        {
            "max_tokens",
            "stop",
            "temperature",
            "top_p",
        }
    ),
}

_PROVIDER_MAP = {
    "gemini": "google_genai",
    "mistral": "mistralai",
}

_client_retry_at: float = 0.0


def render_prompt_template(
    template: str, variables: dict[str, Any] | None = None
) -> str:
    """Render ``{{variable}}`` placeholders via ``parse_template``.

    Normalizes optional whitespace inside braces (such as ``{{ system_time }}``)
    so variations authored for Mustache continue to interpolate cleanly under
    ``launchdarkly-ai-server`` 1.x.
    """
    normalized = re.sub(r"\{\{\s*([\w.]+)\s*\}\}", r"{{\1}}", template)
    return parse_template(normalized, variables or {})


@dataclass
class ServedConfig:
    """Resolved AI config from LaunchDarkly or the local fallback."""

    key: str
    enabled: bool
    config: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)
    from_fallback: bool = False

    @property
    def model_name(self) -> str:
        """Return the resolved model name."""
        return (self.config.get("model") or {}).get("name") or "claude-sonnet-5-5"

    @property
    def provider_name(self) -> str:
        """Return the resolved provider name as served by LaunchDarkly."""
        return (self.config.get("provider") or {}).get("name") or "anthropic"

    def render_instructions(self, variables: dict[str, Any] | None = None) -> str:
        """Render template placeholders in the system instructions."""
        return render_prompt_template(self.config.get("instructions") or "", variables)


def reset_client_retry_state() -> None:
    """Reset the cached client retry window (used by tests)."""
    global _client_retry_at
    _client_retry_at = 0.0


async def ensure_client() -> bool:
    """Initialize the LaunchDarkly AI SDK client once if an SDK key is set.

    Returns False if no SDK key is configured or initialization fails, caching
    the failure briefly so fallback requests do not block for 10 seconds each.
    """
    global _client_retry_at

    sdk_key = os.environ.get("LD_SDK_KEY") or os.environ.get("LAUNCHDARKLY_SDK_KEY")
    if not sdk_key:
        return False
    if time.monotonic() < _client_retry_at:
        return False

    try:
        await init_client({"sdkKey": sdk_key})
        return True
    except RuntimeError:
        _client_retry_at = time.monotonic() + CLIENT_RETRY_SECONDS
        return False


async def resolve_agent_config(
    context: dict[str, Any] | None = None,
) -> ServedConfig:
    """Resolve the ReAct agent's AI config from LaunchDarkly or fallback.

    Preserves an explicit disabled variation rather than falling back to
    defaults, raises ``ValueError`` if LaunchDarkly serves an enabled variation
    whose config fails validation, and falls back to ``FALLBACK_CONFIG`` only
    when no SDK key is configured or LaunchDarkly is unreachable (``meta`` is
    ``None``).
    """
    ld_context = context or DEFAULT_LD_CONTEXT
    if not await ensure_client():
        return ServedConfig(
            key=AI_CONFIG_KEY,
            enabled=True,
            config=FALLBACK_CONFIG,
            meta={},
            from_fallback=True,
        )

    inspected = await inspect_config(AI_CONFIG_KEY, ld_context)
    if inspected.get("enabled"):
        if inspected.get("config"):
            return ServedConfig(
                key=AI_CONFIG_KEY,
                enabled=True,
                config=inspected["config"],
                meta=inspected.get("meta") or {},
                from_fallback=False,
            )
        meta = inspected.get("meta") or {}
        variation_key = meta.get("variationKey")
        raise ValueError(
            f"LaunchDarkly AI config '{AI_CONFIG_KEY}' is enabled "
            f"(variation={variation_key!r}) but failed validation; "
            "refusing to fall back silently."
        )

    if inspected.get("meta") is not None:
        return ServedConfig(
            key=AI_CONFIG_KEY,
            enabled=False,
            config={},
            meta=inspected.get("meta") or {},
            from_fallback=False,
        )

    return ServedConfig(
        key=AI_CONFIG_KEY,
        enabled=True,
        config=FALLBACK_CONFIG,
        meta={},
        from_fallback=True,
    )


def map_provider_to_langchain(provider_name: str) -> str:
    """Map a LaunchDarkly provider name to LangChain's model_provider string."""
    lowered = provider_name.lower()
    if lowered.startswith("bedrock:"):
        return "bedrock"
    return _PROVIDER_MAP.get(lowered, lowered)


def pick_model_parameters(config: dict[str, Any]) -> dict[str, Any]:
    """Filter config model.parameters through a per-provider allowlist."""
    provider_name = (config.get("provider") or {}).get("name") or "anthropic"
    provider = map_provider_to_langchain(provider_name)
    allowlist = _MODEL_PARAM_ALLOWLIST.get(provider, _DEFAULT_MODEL_PARAM_ALLOWLIST)
    raw = (config.get("model") or {}).get("parameters") or {}
    return {
        key: value
        for key, value in raw.items()
        if key in allowlist and value is not None
    }


def create_chat_model(config: dict[str, Any]) -> BaseChatModel:
    """Build a LangChain chat model from a resolved AI config dict."""
    model_name = (config.get("model") or {}).get("name") or "claude-sonnet-5-5"
    provider_name = (config.get("provider") or {}).get("name") or "anthropic"
    provider = map_provider_to_langchain(provider_name)
    params = pick_model_parameters(config)
    extra: dict[str, Any] = {"use_responses_api": True} if provider == "openai" else {}
    model: BaseChatModel = init_chat_model(
        model=model_name,
        model_provider=provider,
        **extra,
        **params,
    )
    return model
