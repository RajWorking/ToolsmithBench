"""Scriptable fake provider for runner/dispatch tests.

You hand it a list of (assistant_text, tool_calls) pairs and each call to
chat() pops the next one. This lets us drive the runner deterministically
without touching the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from harness.provider import (
    Message,
    ProviderAdapter,
    ProviderResponse,
    ToolCall,
    ToolSchema,
    Usage,
)


@dataclass
class ScriptedTurn:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=lambda: Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))


class FakeProvider(ProviderAdapter):
    def __init__(self, script: list[ScriptedTurn]):
        self._script = list(script)
        self.calls: list[dict] = []  # records every chat() invocation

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
        self.calls.append(
            {
                "model": model,
                "n_messages": len(messages),
                "tool_names": [t.name for t in tools],
                "seed": seed,
            }
        )
        if not self._script:
            # Fallback: a polite "I'm done" so runaway loops self-terminate.
            turn = ScriptedTurn(text="<no more scripted turns>", finish_reason="stop")
        else:
            turn = self._script.pop(0)

        return ProviderResponse(
            message=Message(
                role="assistant",
                content=turn.text,
                tool_calls=list(turn.tool_calls),
            ),
            finish_reason=turn.finish_reason,
            usage=turn.usage,
            model=model,
            latency_ms=1,
            raw={},
        )
