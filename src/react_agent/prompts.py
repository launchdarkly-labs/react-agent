"""Default prompts used by the agent.

The ``{{system_time}}`` placeholder matches ``launchdarkly_ai_server.parse_template``
(no inner spaces inside the braces). Leaving Python's ``{system_time}`` would
send literal braces to the model when LaunchDarkly is unreachable.
"""

SYSTEM_PROMPT = """You are a helpful AI assistant.

System time: {{system_time}}"""
