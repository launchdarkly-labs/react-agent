"""Offline unit tests for the LaunchDarkly AI SDK 1.x migration."""

from __future__ import annotations

import importlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import ldclient
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from launchdarkly_ai_server import (
    create_handler,
    execute_and_track,
    init_client,
    parse_ai_config,
    shutdown,
)
from ldclient.integrations.test_data import TestData

from react_agent import ld_client
from react_agent.tools import (
    TOOL_FACTORIES,
    build_structured_tools,
    make_search,
)
from react_agent.utils import get_message_text

graph_module = importlib.import_module("react_agent.graph")

pytestmark = pytest.mark.anyio


def test_fallback_config_validates_with_parse_ai_config() -> None:
    result = parse_ai_config(ld_client.FALLBACK_CONFIG)
    assert result.success is True


def test_pick_model_parameters_enforces_per_provider_allowlist() -> None:
    anthropic_cfg = {
        "provider": {"name": "anthropic"},
        "model": {
            "name": "claude-sonnet-5-5",
            "parameters": {
                "max_tokens": 512,
                "top_k": 40,
                "stop_sequences": ["DONE"],
                "temperature": 0.7,
                "reasoning_effort": "high",
                "frequency_penalty": 0.5,
                "max_search_results": 5,
                "tools": [{"name": "search"}],
                "unknown_key": "ignored",
            },
        },
    }
    assert ld_client.pick_model_parameters(anthropic_cfg) == {
        "max_tokens": 512,
        "top_k": 40,
        "stop_sequences": ["DONE"],
    }

    openai_cfg = {
        "provider": {"name": "openai"},
        "model": {
            "name": "gpt-5-mini",
            "parameters": {
                "max_tokens": 512,
                "reasoning_effort": "medium",
                "frequency_penalty": 0.2,
                "temperature": 0.7,
                "stop": ["DONE"],
                "top_k": 40,
                "stop_sequences": ["DONE"],
                "max_search_results": 5,
            },
        },
    }
    assert ld_client.pick_model_parameters(openai_cfg) == {
        "max_tokens": 512,
        "reasoning_effort": "medium",
        "frequency_penalty": 0.2,
    }


async def test_make_search_preserves_explicit_zero_max_search_results() -> None:
    mock_instance = MagicMock()
    mock_instance.ainvoke = AsyncMock(return_value={"results": []})

    with patch(
        "react_agent.tools.TavilySearch", return_value=mock_instance
    ) as mock_tavily:
        zero_cfg = {"model": {"custom": {"max_search_results": 0}}}
        search_zero = make_search(zero_cfg)
        await search_zero(query="zero test")
        mock_tavily.assert_called_once_with(max_results=0)

        mock_tavily.reset_mock()
        default_cfg = {"model": {"custom": {}}}
        search_default = make_search(default_cfg)
        await search_default(query="default test")
        mock_tavily.assert_called_once_with(max_results=10)


def test_build_structured_tools_scopes_to_variation_tools() -> None:
    handlers = {
        name: factory(ld_client.FALLBACK_CONFIG)
        for name, factory in TOOL_FACTORIES.items()
    }
    attached = build_structured_tools(ld_client.FALLBACK_CONFIG, handlers)
    assert [tool.name for tool in attached] == ["search"]
    assert attached[0].args_schema is not None

    no_tools_cfg = {**ld_client.FALLBACK_CONFIG, "tools": {}}
    assert build_structured_tools(no_tools_cfg, handlers) == []


def test_get_message_text_handles_list_and_string_content() -> None:
    plain = AIMessage(content="Hello world")
    assert get_message_text(plain) == "Hello world"

    blocks = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "Visible answer"},
        ]
    )
    assert get_message_text(blocks) == "Visible answer"


async def test_resolve_agent_config_falls_back_when_sdk_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LD_SDK_KEY", raising=False)
    monkeypatch.delenv("LAUNCHDARKLY_SDK_KEY", raising=False)
    ld_client.reset_client_retry_state()

    served = await ld_client.resolve_agent_config()
    assert served.from_fallback is True
    assert served.enabled is True
    assert served.model_name == "claude-sonnet-5-5"
    rendered = served.render_instructions({"system_time": "2026-12-07T00:00:00Z"})
    assert "2026-12-07T00:00:00Z" in rendered


async def test_resolve_agent_config_preserves_disabled_variation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-test-key")
    ld_client.reset_client_retry_state()

    with (
        patch.object(ld_client, "init_client", new=AsyncMock(return_value=None)),
        patch.object(
            ld_client,
            "inspect_config",
            new=AsyncMock(
                return_value={
                    "enabled": False,
                    "config": None,
                    "meta": {"enabled": False, "variationKey": "disabled"},
                }
            ),
        ),
    ):
        served = await ld_client.resolve_agent_config()
        assert served.enabled is False
        assert served.config == {}
        assert served.from_fallback is False


async def test_resolve_agent_config_raises_on_enabled_invalid_variation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-test-key")
    ld_client.reset_client_retry_state()

    with (
        patch.object(ld_client, "init_client", new=AsyncMock(return_value=None)),
        patch.object(
            ld_client,
            "inspect_config",
            new=AsyncMock(
                return_value={
                    "enabled": True,
                    "config": None,
                    "meta": {"enabled": True, "variationKey": "broken"},
                }
            ),
        ),
    ):
        with pytest.raises(ValueError, match="failed validation"):
            await ld_client.resolve_agent_config()


async def test_resolve_agent_config_falls_back_when_meta_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-test-key")
    ld_client.reset_client_retry_state()

    with (
        patch.object(ld_client, "init_client", new=AsyncMock(return_value=None)),
        patch.object(
            ld_client,
            "inspect_config",
            new=AsyncMock(
                return_value={
                    "enabled": False,
                    "config": None,
                    "meta": None,
                }
            ),
        ),
    ):
        served = await ld_client.resolve_agent_config()
        assert served.from_fallback is True
        assert served.enabled is True
        assert served.config == ld_client.FALLBACK_CONFIG


async def test_execute_and_track_with_real_testdata_invokes_wrapped_search_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-test-key")
    ld_client.reset_client_retry_state()

    enabled_variation = {
        **ld_client.FALLBACK_CONFIG,
        "_ldMeta": {"enabled": True, "variationKey": "default", "version": 1},
    }
    td = TestData.data_source()
    td.update(
        td.flag(ld_client.AI_CONFIG_KEY)
        .variations(enabled_variation)
        .fallthrough_variation(0)
    )
    real_ld = ldclient.LDClient(
        config=ldclient.Config(
            "sdk-test-key", update_processor_class=td, send_events=False
        )
    )

    await shutdown()
    try:
        await init_client(client=real_ld)
        served = await ld_client.resolve_agent_config()
        assert served.enabled is True
        assert served.from_fallback is False

        mock_tavily_instance = MagicMock()
        mock_tavily_instance.ainvoke = AsyncMock(
            return_value={"results": [{"title": "SF Weather", "content": "Sunny"}]}
        )
        raw_tool_handlers = {
            name: factory(served.config) for name, factory in TOOL_FACTORIES.items()
        }

        tool_output: dict[str, Any] = {}

        async def _invoke_wrapped_tool(
            cfg: dict[str, Any],
            _user_input: str | None,
            tracked_tools: dict[str, Any],
            _variables: dict[str, Any],
            _history: list[dict[str, Any]] | None,
        ) -> dict[str, Any]:
            structured = build_structured_tools(cfg, tracked_tools)
            assert [t.name for t in structured] == ["search"]
            # Invoke the execute_and_track-wrapped StructuredTool directly;
            # without an explicit args_schema this raises TypeError.
            result = await structured[0].ainvoke({"query": "test"})
            tool_output["result"] = result
            return {"output": "done", "usage": {"input_tokens": 1, "output_tokens": 1}}

        handler = create_handler((served.provider_name, "agent"), _invoke_wrapped_tool)
        with patch("react_agent.tools.TavilySearch", return_value=mock_tavily_instance):
            await execute_and_track(
                config_key=ld_client.AI_CONFIG_KEY,
                config=served.config,
                meta=served.meta,
                user_context=ld_client.DEFAULT_LD_CONTEXT,
                handler=handler,
                user_input="Check SF weather",
                tool_handlers=raw_tool_handlers,
            )

        assert tool_output["result"] == {
            "results": [{"title": "SF Weather", "content": "Sunny"}]
        }
        mock_tavily_instance.ainvoke.assert_awaited_once_with({"query": "test"})
    finally:
        await shutdown()


async def test_graph_with_real_testdata_disabled_variation_never_calls_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-test-key")
    ld_client.reset_client_retry_state()

    disabled_variation = {
        "_ldMeta": {"enabled": False, "variationKey": "disabled", "version": 1}
    }
    td = TestData.data_source()
    td.update(
        td.flag(ld_client.AI_CONFIG_KEY)
        .variations(disabled_variation)
        .fallthrough_variation(0)
    )
    real_ld = ldclient.LDClient(
        config=ldclient.Config(
            "sdk-test-key", update_processor_class=td, send_events=False
        )
    )

    await shutdown()
    try:
        await init_client(client=real_ld)
        with patch.object(
            graph_module,
            "create_chat_model",
            side_effect=AssertionError("Model must not be called when disabled"),
        ):
            res: dict[str, Any] = await graph_module.graph.ainvoke(
                {"messages": [HumanMessage(content="Hi")]}
            )
        assert "currently disabled" in get_message_text(res["messages"][-1]).lower()
    finally:
        await shutdown()


async def test_graph_runtime_error_recheck_disabled_never_calls_model() -> None:
    served = ld_client.ServedConfig(
        key=ld_client.AI_CONFIG_KEY,
        enabled=True,
        config=ld_client.FALLBACK_CONFIG,
        meta={"enabled": True, "variationKey": "default"},
        from_fallback=False,
    )
    with (
        patch.object(
            graph_module, "resolve_agent_config", new=AsyncMock(return_value=served)
        ),
        patch.object(
            graph_module,
            "execute_and_track",
            new=AsyncMock(side_effect=RuntimeError("transient error")),
        ),
        patch.object(
            graph_module,
            "inspect_config",
            new=AsyncMock(
                return_value={
                    "enabled": False,
                    "config": None,
                    "meta": {"enabled": False, "variationKey": "disabled"},
                }
            ),
        ),
        patch.object(
            graph_module,
            "create_chat_model",
            side_effect=AssertionError("Model must not be called when disabled"),
        ),
    ):
        res: dict[str, Any] = await graph_module.graph.ainvoke(
            {"messages": [HumanMessage(content="Hi")]}
        )
    assert "currently disabled" in get_message_text(res["messages"][-1]).lower()
