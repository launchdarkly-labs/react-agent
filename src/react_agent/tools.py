"""Tool factories and config-scoped StructuredTool builders for the ReAct agent.

Each tool factory accepts the resolved AI config dictionary for a single turn
and returns a closure capturing per-turn custom parameters (such as
``max_search_results``), keeping config evaluation at once per turn.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.tools import StructuredTool
from langchain_tavily import TavilySearch


def make_search(ai_config: dict[str, Any]) -> Callable[..., Any]:
    """Build a search tool that closes over this turn's max_search_results."""
    custom = (ai_config.get("model") or {}).get("custom") or {}
    max_results = int(custom.get("max_search_results") or 10)

    async def search(query: str) -> dict[str, Any]:
        """Search for general web results using the Tavily search engine."""
        return await TavilySearch(max_results=max_results).ainvoke({"query": query})

    return search


# Registry of tool factories keyed by the LaunchDarkly AI Tool name.
TOOL_FACTORIES: dict[str, Callable[[dict[str, Any]], Callable[..., Any]]] = {
    "search": make_search,
}


def configured_tool_specs(ai_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return tool definitions attached to the active AI config variation."""
    specs: dict[str, dict[str, Any]] = {}

    raw_tools = ai_config.get("tools")
    if isinstance(raw_tools, Mapping):
        for name, spec in raw_tools.items():
            specs[str(name)] = dict(spec) if isinstance(spec, Mapping) else {"name": str(name)}
    elif isinstance(raw_tools, list):
        for item in raw_tools:
            if isinstance(item, Mapping) and item.get("name"):
                specs[str(item["name"])] = dict(item)

    param_tools = ((ai_config.get("model") or {}).get("parameters") or {}).get("tools")
    if isinstance(param_tools, list):
        for item in param_tools:
            if isinstance(item, Mapping) and item.get("name"):
                specs.setdefault(str(item["name"]), dict(item))

    return specs


def build_structured_tools(
    ai_config: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any]],
) -> list[StructuredTool]:
    """Wrap only the handlers attached to the active variation as StructuredTools."""
    specs = configured_tool_specs(ai_config)
    structured: list[StructuredTool] = []
    for name, fn in tool_handlers.items():
        if name not in specs:
            continue
        spec = specs[name]
        description = str(
            spec.get("description") or (fn.__doc__ or "").strip() or f"Run {name}"
        )
        structured.append(
            StructuredTool.from_function(
                coroutine=fn,
                name=name,
                description=description,
            )
        )
    return structured
