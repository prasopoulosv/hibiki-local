"""Shared OpenAI request handling for generation and evaluation."""

from __future__ import annotations

from typing import Any


def create_chat_completion(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
    reasoning_model: bool = False,
) -> Any:
    """Create a completion using an explicit model capability declaration."""
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if reasoning_model:
        request["max_completion_tokens"] = max_tokens
    else:
        request["temperature"] = temperature
        request["max_tokens"] = max_tokens

    if response_format is not None:
        request["response_format"] = response_format

    return client.chat.completions.create(**request)
