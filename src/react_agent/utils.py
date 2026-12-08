"""Utility and helper functions."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage


def get_message_text(msg: BaseMessage) -> str:
    """Return plain text from a LangChain message across string and block payloads."""
    if isinstance(msg, AIMessage):
        text = msg.text
        if isinstance(text, str):
            return text.strip()

    content = msg.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        return str(content.get("text") or "").strip()
    parts = [
        block if isinstance(block, str) else str(block.get("text") or "")
        for block in content
        if isinstance(block, str | dict)
    ]
    return "".join(parts).strip()
