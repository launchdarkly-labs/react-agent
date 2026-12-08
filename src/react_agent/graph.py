"""Define a custom Reasoning and Action agent backed by LaunchDarkly AI SDK 1.x.

Model choice, system prompt, and attached tools are resolved from a LaunchDarkly
AI config once per turn via ``inspect_config``. Live runs execute inside
``execute_and_track`` with ``create_handler``, so duration, token usage, tool
calls, and generation success or error are emitted automatically under one
``runId`` per user turn.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from launchdarkly_ai_server import (
    NativeTool,
    create_handler,
    execute_and_track,
    inspect_config,
)

from react_agent.context import Context
from react_agent.ld_client import (
    AI_CONFIG_KEY,
    DEFAULT_LD_CONTEXT,
    create_chat_model,
    render_prompt_template,
    resolve_agent_config,
)
from react_agent.state import InputState, State
from react_agent.tools import TOOL_FACTORIES, build_structured_tools
from react_agent.utils import get_message_text


def _aggregate_usage(messages: list[AnyMessage]) -> dict[str, int]:
    """Sum input and output token counts across all AIMessages in a turn."""
    input_tokens = 0
    output_tokens = 0
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        meta = getattr(msg, "usage_metadata", None) or {}
        if isinstance(meta, Mapping):
            input_tokens += int(meta.get("input_tokens") or 0)
            output_tokens += int(meta.get("output_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _latest_user_text(messages: list[AnyMessage]) -> str:
    """Return the most recent message text for LaunchDarkly input tracking."""
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "human":
            return get_message_text(msg)
    return get_message_text(messages[-1]) if messages else ""


def _build_react_subgraph(
    ai_config: dict[str, Any],
    system_prompt: str,
    tool_handlers: Mapping[str, Callable[..., Any]],
) -> Any:
    """Build the per-turn ReAct StateGraph using resolved config and tools."""
    structured_tools = build_structured_tools(ai_config, tool_handlers)
    base_model = create_chat_model(ai_config)
    model = base_model.bind_tools(structured_tools) if structured_tools else base_model

    async def call_model(state: State) -> dict[str, Any]:
        response = await model.ainvoke(
            [{"role": "system", "content": system_prompt}, *state.messages]
        )
        if state.is_last_step and response.tool_calls:
            return {
                "messages": [
                    AIMessage(
                        id=response.id,
                        content=(
                            "Sorry, I could not find an answer to your question "
                            "in the specified number of steps."
                        ),
                    )
                ]
            }
        return {"messages": [response]}

    def route_model_output(state: State) -> Literal["__end__", "tools"]:
        last_message = state.messages[-1]
        if not isinstance(last_message, AIMessage):
            raise ValueError(
                f"Expected AIMessage in output edges, but got {type(last_message).__name__}"
            )
        if not last_message.tool_calls or not structured_tools:
            return "__end__"
        return "tools"

    sub = StateGraph(State, input_schema=InputState)
    sub.add_node("call_model", call_model)
    if structured_tools:
        sub.add_node("tools", ToolNode(structured_tools))
        sub.add_conditional_edges("call_model", route_model_output)
        sub.add_edge("tools", "call_model")
    else:
        sub.add_edge("call_model", "__end__")
    sub.add_edge("__start__", "call_model")
    return sub.compile(name="ReAct Turn")


async def run_agent(
    state: State, runtime: Runtime[Context]
) -> dict[str, Any]:
    """Resolve the LaunchDarkly AI config and execute one tracked ReAct turn."""
    del runtime
    system_time = datetime.now(tz=UTC).isoformat()
    served = await resolve_agent_config(DEFAULT_LD_CONTEXT)

    if not served.enabled:
        return {
            "messages": [
                AIMessage(
                    content="This assistant is currently disabled. Please try again later."
                )
            ]
        }

    # Materialize tool factories once per turn so every tool closes over this
    # turn's custom parameters (e.g. max_search_results).
    raw_tool_handlers = {
        name: factory(served.config) for name, factory in TOOL_FACTORIES.items()
    }
    prior_messages = list(state.messages)
    prior_count = len(prior_messages)

    if served.from_fallback:
        system_prompt = served.render_instructions({"system_time": system_time})
        turn_graph = _build_react_subgraph(
            served.config, system_prompt, raw_tool_handlers
        )
        result = await turn_graph.ainvoke({"messages": prior_messages})
        new_messages = list(result["messages"])[prior_count:]
        return {"messages": new_messages}

    captured_new_messages: list[AnyMessage] = []

    async def _tracked_turn(
        cfg: dict[str, Any],
        _user_input: str | None,
        tracked_tools: Mapping[str, Callable[..., Any] | NativeTool] | None,
        variables: dict[str, Any] | None,
        _history: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        system_prompt = render_prompt_template(
            cfg.get("instructions") or "", variables or {}
        )
        callable_tools: dict[str, Callable[..., Any]] = {
            name: handler
            for name, handler in (tracked_tools or {}).items()
            if callable(handler)
        }
        turn_graph = _build_react_subgraph(cfg, system_prompt, callable_tools)
        result = await turn_graph.ainvoke({"messages": prior_messages})
        turn_messages = list(result["messages"])[prior_count:]
        captured_new_messages.extend(turn_messages)

        final_text = ""
        for msg in reversed(turn_messages):
            if isinstance(msg, AIMessage):
                final_text = get_message_text(msg)
                break

        return {
            "output": final_text,
            "usage": _aggregate_usage(turn_messages),
        }

    handler = create_handler((served.provider_name, "agent"), _tracked_turn)
    try:
        await execute_and_track(
            config_key=AI_CONFIG_KEY,
            config=served.config,
            meta=served.meta,
            user_context=DEFAULT_LD_CONTEXT,
            handler=handler,
            user_input=_latest_user_text(prior_messages),
            tool_handlers=raw_tool_handlers,
            variables={"system_time": system_time},
        )
    except RuntimeError:
        # Guard against silently falling back when LaunchDarkly is healthy and
        # serving either an enabled or an explicitly disabled variation.
        recheck = await inspect_config(AI_CONFIG_KEY, DEFAULT_LD_CONTEXT)
        if recheck.get("enabled"):
            raise
        if recheck.get("meta") is not None and not recheck.get("enabled"):
            return {
                "messages": [
                    AIMessage(
                        content="This assistant is currently disabled. Please try again later."
                    )
                ]
            }
        system_prompt = served.render_instructions({"system_time": system_time})
        turn_graph = _build_react_subgraph(
            served.config, system_prompt, raw_tool_handlers
        )
        result = await turn_graph.ainvoke({"messages": prior_messages})
        return {"messages": list(result["messages"])[prior_count:]}

    return {"messages": captured_new_messages}


builder = StateGraph(State, input_schema=InputState, context_schema=Context)
builder.add_node("agent", run_agent)
builder.add_edge("__start__", "agent")
builder.add_edge("agent", "__end__")

# Compile the builder into an executable graph
graph = builder.compile(name="ReAct Agent")
