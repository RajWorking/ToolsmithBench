"""OpenRouter provider adapter.

OpenRouter exposes an OpenAI-compatible REST API at https://openrouter.ai/api/v1,
so we drive it via the official `openai` Python SDK. The model id is
fully-qualified, e.g. `anthropic/claude-opus-4-6` or `openai/gpt-5.4` or
`google/gemini-3.1-pro`. This means a single adapter handles every frontier
provider with no per-vendor branching.

Tool-call wire format on OpenRouter follows the OpenAI shape:
  - tools sent as `[{"type": "function", "function": {...}}]`
  - tool calls returned as `message.tool_calls = [{"id": ..., "function": {...}}]`
  - tool results returned as `{"role": "tool", "tool_call_id": ..., "content": ...}`

We translate ToolCall.arguments (a dict in our normalized form) to/from the
JSON-string form OpenRouter expects.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from harness.provider.base import (
    Message,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    ToolCall,
    ToolSchema,
    Usage,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterAdapter(ProviderAdapter):
    """ProviderAdapter backed by the openai SDK pointed at OpenRouter."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = OPENROUTER_BASE_URL,
        http_referer: str | None = None,
        app_title: str | None = "ToolsmithBench",
        timeout: float = 120.0,
    ):
        # Lazy import so importing this module doesn't require the openai SDK
        # if a caller only wants types or another adapter.
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ProviderError(
                "openai package is required for OpenRouterAdapter. "
                "Install it with `pip install openai`."
            ) from e

        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ProviderError(
                "OPENROUTER_API_KEY is not set. Export it or pass api_key=."
            )

        # OpenRouter recommends including HTTP-Referer + X-Title for analytics.
        default_headers: dict[str, str] = {}
        if http_referer:
            default_headers["HTTP-Referer"] = http_referer
        if app_title:
            default_headers["X-Title"] = app_title

        self._client = OpenAI(
            api_key=key,
            base_url=base_url,
            timeout=timeout,
            default_headers=default_headers or None,
        )

    # ----- main entry point --------------------------------------------------

    def chat(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[ToolSchema],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        seed: int | None = None,
        tool_choice: str = "auto",
    ) -> ProviderResponse:
        wire_messages = [_to_wire_message(m) for m in messages]
        wire_tools = [_to_wire_tool(t) for t in tools] if tools else None

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if wire_tools:
            kwargs["tools"] = wire_tools
            kwargs["tool_choice"] = tool_choice

        start = time.monotonic()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            raise ProviderError(f"OpenRouter chat failed: {e}") from e
        latency_ms = int((time.monotonic() - start) * 1000)

        return _from_wire_response(resp, model=model, latency_ms=latency_ms)


# ---------------------------------------------------------------------------
# Wire <-> normalized translation
# ---------------------------------------------------------------------------


def _to_wire_tool(tool: ToolSchema) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _to_wire_message(m: Message) -> dict[str, Any]:
    if m.role == "tool":
        # Tool result message back to the model.
        return {
            "role": "tool",
            "tool_call_id": m.tool_call_id or "",
            "name": m.name or "",
            "content": m.content or "",
        }

    if m.role == "assistant" and m.tool_calls:
        return {
            "role": "assistant",
            "content": m.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in m.tool_calls
            ],
        }

    return {"role": m.role, "content": m.content or ""}


def _from_wire_response(resp: Any, *, model: str, latency_ms: int) -> ProviderResponse:
    if not resp.choices:
        raise ProviderError("Provider returned no choices.")
    choice = resp.choices[0]
    msg = choice.message

    tool_calls: list[ToolCall] = []
    raw_tool_calls = getattr(msg, "tool_calls", None) or []
    for tc in raw_tool_calls:
        # tc.function.arguments is a JSON-encoded string. The model occasionally
        # emits malformed JSON; we surface that as an empty-args call so the
        # dispatcher can return a structured "bad arguments" error rather than
        # the runner crashing.
        raw_args = tc.function.arguments if tc.function and tc.function.arguments else "{}"
        try:
            parsed_args = json.loads(raw_args) if raw_args else {}
            if not isinstance(parsed_args, dict):
                parsed_args = {"_raw": parsed_args}
        except json.JSONDecodeError:
            parsed_args = {"_invalid_json": raw_args}
        tool_calls.append(
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=parsed_args,
            )
        )

    usage = Usage()
    if getattr(resp, "usage", None):
        usage.prompt_tokens = getattr(resp.usage, "prompt_tokens", 0) or 0
        usage.completion_tokens = getattr(resp.usage, "completion_tokens", 0) or 0
        usage.total_tokens = getattr(resp.usage, "total_tokens", 0) or 0
        # OpenRouter sometimes returns a `cost` field on usage.
        cost = getattr(resp.usage, "cost", None)
        if cost is not None:
            usage.cost_usd = float(cost)

    assistant_msg = Message(
        role="assistant",
        content=msg.content if msg.content else None,
        tool_calls=tool_calls,
    )

    # Cheap raw dump for the trace; only top-level identifiers, not the full
    # SDK object (which is not JSON-serializable as-is).
    raw = {
        "id": getattr(resp, "id", None),
        "model": getattr(resp, "model", model),
        "finish_reason": getattr(choice, "finish_reason", None),
    }

    return ProviderResponse(
        message=assistant_msg,
        finish_reason=getattr(choice, "finish_reason", "stop") or "stop",
        usage=usage,
        model=getattr(resp, "model", model),
        latency_ms=latency_ms,
        raw=raw,
    )
