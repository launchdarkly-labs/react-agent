# AGENTS.md

LangGraph ReAct agent migrated from hardcoded prompts, models, and tools to LaunchDarkly AI configs (`launchdarkly-ai-server` 1.x).

## Names are contracts

- LaunchDarkly AI config key: `react-agent` (`AI_CONFIG_KEY` in `src/react_agent/ld_client.py`).
- Tool registry key: `search` (`TOOL_FACTORIES` and `TOOL_ARGS_SCHEMAS` in `src/react_agent/tools.py`). Only tools attached to the active LaunchDarkly variation are exposed to the model.
- Custom model parameter: `max_search_results` under `model.custom` (default `10`). Never spread raw `model.parameters` into provider constructors; `pick_model_parameters()` enforces a per-provider allowlist.
- Prompt template variable: `{{system_time}}` rendered through `launchdarkly_ai_server.parse_template` (`render_prompt_template()` normalizes optional whitespace inside braces).
- LangGraph Studio export: `./src/react_agent/graph.py:graph` (`langgraph.json`, assistant id `agent`).

## Branch map

- `main`: upstream hardcoded LangGraph ReAct template (starting point).
- `aiconfig-migrate`: finished LaunchDarkly AI SDK 1.x migration reference branch for the docs tutorial.

## Setup and verification

- Python `>=3.12` with `uv`:
  - `uv sync`
  - `cp .env.example .env` and set `LD_SDK_KEY`, `ANTHROPIC_API_KEY`, and `TAVILY_API_KEY`.
- Offline unit tests (no API keys required):
  - `uv run pytest tests/unit_tests`
- Live dev server verification:
  - `uv run langgraph dev --no-browser`
  - `./chat.sh "What is the weather in San Francisco?"`
- Fallback verification:
  - Unset `LD_SDK_KEY`, restart `langgraph dev`, and re-run `./chat.sh` to confirm the local fallback in `src/react_agent/ld_client.py` serves without hanging.

## SDK 1.x guardrails

- Uses `launchdarkly-ai-server>=1.1.0,<2` (`init_client`, `inspect_config`, `parse_template`, `create_handler`, `execute_and_track`).
- Do not hardcode `temperature` in fallback configs or model calls (Claude 5.5 and GPT-6 reject it); `pick_model_parameters()` also filters `temperature` out for Anthropic and OpenAI and omits `stop` for the OpenAI Responses API.
- Extract message text through `AIMessage.text` (`utils.get_message_text`) so thinking blocks and Responses API list payloads stay clean.
- OpenTelemetry span content capture defaults to `True` for SDK provider handlers and offline evaluation runs (custom `create_handler` functions do not emit OpenTelemetry spans on their own); call `configure(options=SDKOptions(capture_content=False))` if you need to suppress prompt and response text on spans.
