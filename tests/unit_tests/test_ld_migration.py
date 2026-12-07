"""Offline unit tests for the LaunchDarkly AI SDK 1.x migration."""

from __future__ import annotations

import importlib
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from react_agent import ld_client
from react_agent.tools import TOOL_FACTORIES, build_structured_tools
from react_agent.utils import get_message_text

graph_module = importlib.import_module("react_agent.graph")

pytestmark = pytest.mark.anyio


def test_pick_model_parameters_enforces_allowlist() -> None:
    cfg = {
        "model": {
            "name": "claude-sonnet-5-5",
            "parameters": {
                "max_tokens": 512,
                "max_search_results": 5,
                "tools": [{"name": "search"}],
                "unknown_key": "ignored",
            },
        }
    }
    assert ld_client.pick_model_parameters(cfg) == {"max_tokens": 512}


def test_build_structured_tools_scopes_to_variation_tools() -> None:
    handlers = {
        name: factory(ld_client.FALLBACK_CONFIG)
        for name, factory in TOOL_FACTORIES.items()
    }
    attached = build_structured_tools(ld_client.FALLBACK_CONFIG, handlers)
    assert [tool.name for tool in attached] == ["search"]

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
                    "config": {"model": {"name": "claude-sonnet-5-5"}},
                    "meta": {"variationKey": "disabled"},
                }
            ),
        ),
    ):
        served = await ld_client.resolve_agent_config()
        assert served.enabled is False
        assert served.from_fallback is False


async def test_graph_handles_disabled_variation_without_calling_model() -> None:
    disabled = ld_client.ServedConfig(
        key=ld_client.AI_CONFIG_KEY,
        enabled=False,
        config={"model": {"name": "claude-sonnet-5-5"}},
        meta={"variationKey": "disabled"},
        from_fallback=False,
    )
    with patch.object(
        graph_module, "resolve_agent_config", new=AsyncMock(return_value=disabled)
    ):
        res: dict[str, Any] = await graph_module.graph.ainvoke(
            {"messages": [HumanMessage(content="Hi")]}
        )
    assert "currently disabled" in get_message_text(res["messages"][-1]).lower()
