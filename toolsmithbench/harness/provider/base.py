"""Provider-neutral types and the ProviderAdapter ABC.

The harness deals only in these types. Concrete adapters translate them to
and from a specific provider's wire format. We deliberately keep things
small: messages, tool schemas, tool calls, tool results, and usage stats.

OpenRouter is the v1 substrate, but the abstraction also fits OpenAI,
Anthropic, and Gemini directly so we are not locked in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Tool schemas (what the provider sees as the model's available tools)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSchema:
    """A single tool exposed to the LLM as a callable function.

    `parameters` is a JSON Schema object describing the tool's input.
    """

    name: str
    description: str
    parameters: dict[str, Any]


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]  # already JSON-parsed


@dataclass
class Message:
    """A single message in a conversation.

    `role` is one of: "system" | "user" | "assistant" | "tool".

    For role="tool", `tool_call_id` and `name` identify which prior call
    this message is a result for, and `content` carries the (string)
    serialized result.
    """

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


# ---------------------------------------------------------------------------
# Usage / response
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None  # OpenRouter can report this directly


@dataclass
class ProviderResponse:
    """One assistant turn from the provider."""

    message: Message  # assistant message: text + zero-or-more tool_calls
    finish_reason: str  # "stop" | "tool_calls" | "length" | other
    usage: Usage
    model: str
    latency_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised when the provider call fails irrecoverably."""


# ---------------------------------------------------------------------------
# Adapter ABC
# ---------------------------------------------------------------------------


class ProviderAdapter(ABC):
    """Abstract LLM provider with a normalized chat interface."""

    @abstractmethod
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
        """Send one chat completion request and return the assistant turn."""
