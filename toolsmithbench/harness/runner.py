"""Episode runner.

Drives the agent loop:

    system + user prompt
       -> provider.chat()
       -> dispatch tool_calls (via injected dispatcher)
       -> append tool results
       -> repeat until: assistant returns no tool_calls, max_steps hit,
          or token/cost budget exhausted.

The runner is intentionally agnostic about *what* the tools do. The dispatcher
is a callable supplied by the caller — for production runs the
`MetaToolDispatcher` (built in task 3) plugs in here, but tests can pass a
trivial dict-backed dispatcher to exercise the loop without the sandbox.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from harness.provider import (
    Message,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    ToolCall,
    ToolSchema,
    Usage,
)
from harness.trace import EventType, TraceLogger


# A dispatcher takes one ToolCall and returns the (string) result that will
# be sent back to the model in the `tool` role message.
ToolDispatcher = Callable[[ToolCall], str]


@dataclass
class StopReason:
    name: str  # "natural" | "max_steps" | "token_budget" | "cost_budget" | "error"
    detail: str = ""


@dataclass
class RunResult:
    """Outcome of a single episode loop run."""

    final_message: Message | None
    messages: list[Message]
    steps: int
    n_tool_calls: int
    total_usage: Usage
    stop_reason: StopReason
    error: str | None = None


@dataclass
class RunnerConfig:
    max_steps: int = 40
    max_tokens_per_call: int = 4096
    temperature: float = 0.0
    # Hard caps applied across the whole episode (None = no cap).
    total_token_budget: int | None = None
    total_cost_budget_usd: float | None = None


@dataclass
class Runner:
    provider: ProviderAdapter
    dispatcher: ToolDispatcher
    trace: TraceLogger
    tools: list[ToolSchema]
    config: RunnerConfig = field(default_factory=RunnerConfig)

    # ----- public entrypoint -------------------------------------------------

    def run(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        seed: int | None = None,
    ) -> RunResult:
        messages: list[Message] = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt),
        ]

        self.trace.episode_start(
            model=model,
            tools=[t.name for t in self.tools],
            max_steps=self.config.max_steps,
        )

        total = Usage()
        steps = 0
        n_tool_calls = 0
        stop_reason: StopReason | None = None
        error: str | None = None
        final_message: Message | None = None

        try:
            while steps < self.config.max_steps:
                steps += 1
                self.trace.log(
                    EventType.PROVIDER_REQUEST,
                    {
                        "model": model,
                        "step": steps,
                        "n_messages": len(messages),
                    },
                )
                try:
                    resp: ProviderResponse = self.provider.chat(
                        model=model,
                        messages=messages,
                        tools=self.tools,
                        max_tokens=self.config.max_tokens_per_call,
                        temperature=self.config.temperature,
                        seed=seed,
                    )
                except ProviderError as e:
                    error = f"provider_error: {e}"
                    stop_reason = StopReason("error", str(e))
                    self.trace.error(error)
                    break

                _accumulate_usage(total, resp.usage)
                self.trace.log(
                    EventType.PROVIDER_RESPONSE,
                    {
                        "step": steps,
                        "finish_reason": resp.finish_reason,
                        "seed": seed,
                        "latency_ms": resp.latency_ms,
                        "usage": {
                            "prompt_tokens": resp.usage.prompt_tokens,
                            "completion_tokens": resp.usage.completion_tokens,
                            "total_tokens": resp.usage.total_tokens,
                            "cost_usd": resp.usage.cost_usd,
                        },
                        "n_tool_calls": len(resp.message.tool_calls),
                        "has_text": bool(resp.message.content),
                    },
                )

                # Append the assistant turn to the conversation.
                messages.append(resp.message)
                final_message = resp.message

                # Natural stop: assistant returned no tool calls.
                if not resp.message.tool_calls:
                    stop_reason = StopReason("natural", resp.finish_reason)
                    break

                # Dispatch every tool call requested in this turn.
                for call in resp.message.tool_calls:
                    n_tool_calls += 1
                    self.trace.log(
                        EventType.META_TOOL_CALL,
                        {
                            "step": steps,
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    )
                    try:
                        result_str = self.dispatcher(call)
                    except Exception as e:
                        # The dispatcher should normally catch its own errors
                        # and return them as structured strings; this is a
                        # last-resort safety net.
                        result_str = json.dumps({"error": f"dispatcher_crash: {e}"})
                        self.trace.error(
                            "dispatcher_crash",
                            call_id=call.id,
                            name=call.name,
                            detail=str(e),
                        )

                    self.trace.log(
                        EventType.META_TOOL_RESULT,
                        {
                            "step": steps,
                            "call_id": call.id,
                            "name": call.name,
                            # Cap stored result size in the trace; the verifier
                            # has access to the actual workdir/tools state if
                            # it needs more.
                            "result_preview": result_str[:2000],
                            "result_len": len(result_str),
                        },
                    )

                    messages.append(
                        Message(
                            role="tool",
                            content=result_str,
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )

                # Check budgets after the turn so we never start a new
                # provider call we can't afford.
                if self._budget_exhausted(total):
                    stop_reason = StopReason("token_budget", "")
                    break

            if stop_reason is None:
                stop_reason = StopReason("max_steps", f"hit {self.config.max_steps}")

        finally:
            self.trace.episode_end(
                steps=steps,
                n_tool_calls=n_tool_calls,
                stop_reason=stop_reason.name if stop_reason else "unknown",
                stop_detail=stop_reason.detail if stop_reason else "",
                total_prompt_tokens=total.prompt_tokens,
                total_completion_tokens=total.completion_tokens,
                total_tokens=total.total_tokens,
                total_cost_usd=total.cost_usd,
                error=error,
            )

        return RunResult(
            final_message=final_message,
            messages=messages,
            steps=steps,
            n_tool_calls=n_tool_calls,
            total_usage=total,
            stop_reason=stop_reason or StopReason("max_steps"),
            error=error,
        )

    # ----- helpers -----------------------------------------------------------

    def _budget_exhausted(self, total: Usage) -> bool:
        if (
            self.config.total_token_budget is not None
            and total.total_tokens >= self.config.total_token_budget
        ):
            return True
        if (
            self.config.total_cost_budget_usd is not None
            and total.cost_usd is not None
            and total.cost_usd >= self.config.total_cost_budget_usd
        ):
            return True
        return False


def _accumulate_usage(total: Usage, delta: Usage) -> None:
    total.prompt_tokens += delta.prompt_tokens
    total.completion_tokens += delta.completion_tokens
    total.total_tokens += delta.total_tokens
    if delta.cost_usd is not None:
        total.cost_usd = (total.cost_usd or 0.0) + delta.cost_usd
