"""Runner-loop tests with a scripted fake provider."""

from __future__ import annotations

import json

from harness.provider import ToolCall, ToolSchema
from harness.runner import Runner, RunnerConfig
from harness.trace import EventType, TraceLogger, load_trace

from tests.fake_provider import FakeProvider, ScriptedTurn


ECHO_TOOL = ToolSchema(
    name="echo",
    description="Return the input string unchanged.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)


def _make_dispatcher():
    """Trivial dispatcher: 'echo' returns its `text` arg, everything else errors."""
    def dispatch(call: ToolCall) -> str:
        if call.name == "echo":
            return json.dumps({"ok": True, "text": call.arguments.get("text", "")})
        return json.dumps({"ok": False, "error": f"unknown tool {call.name!r}"})
    return dispatch


def test_runner_natural_stop_with_no_tool_calls(tmp_path):
    """Assistant returns text and no tool_calls -> loop exits immediately."""
    provider = FakeProvider([ScriptedTurn(text="Hello, world.")])
    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(provider=provider, dispatcher=_make_dispatcher(),
                        trace=trace, tools=[ECHO_TOOL])
        result = runner.run(model="fake/m", system_prompt="sys", user_prompt="hi")

    assert result.steps == 1
    assert result.n_tool_calls == 0
    assert result.stop_reason.name == "natural"
    assert result.final_message is not None
    assert result.final_message.content == "Hello, world."


def test_runner_executes_tool_call_and_feeds_result_back(tmp_path):
    """One tool call -> dispatcher result -> follow-up turn closes the loop."""
    provider = FakeProvider([
        ScriptedTurn(
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "ping"})],
            finish_reason="tool_calls",
        ),
        ScriptedTurn(text="done"),
    ])
    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(provider=provider, dispatcher=_make_dispatcher(),
                        trace=trace, tools=[ECHO_TOOL])
        result = runner.run(model="fake/m", system_prompt="sys", user_prompt="hi")

    assert result.steps == 2
    assert result.n_tool_calls == 1
    assert result.stop_reason.name == "natural"

    # The second provider call must have seen 4 messages: system, user,
    # assistant(tool_calls), tool(result).
    assert provider.calls[1]["n_messages"] == 4

    # Trace should record one META_TOOL_CALL + one META_TOOL_RESULT.
    events = list(load_trace(tmp_path / "trace.jsonl"))
    types = [e.type for e in events]
    assert EventType.META_TOOL_CALL in types
    assert EventType.META_TOOL_RESULT in types

    call_ev = next(e for e in events if e.type == EventType.META_TOOL_CALL)
    assert call_ev.payload["name"] == "echo"
    assert call_ev.payload["arguments"] == {"text": "ping"}

    result_ev = next(e for e in events if e.type == EventType.META_TOOL_RESULT)
    payload = json.loads(result_ev.payload["result_preview"])
    assert payload == {"ok": True, "text": "ping"}


def test_runner_max_steps_caps_runaway_loops(tmp_path):
    """A model that always asks for more tools should be cut off."""
    forever = ScriptedTurn(
        tool_calls=[ToolCall(id="cX", name="echo", arguments={"text": "again"})],
        finish_reason="tool_calls",
    )
    provider = FakeProvider([forever] * 100)
    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(
            provider=provider,
            dispatcher=_make_dispatcher(),
            trace=trace,
            tools=[ECHO_TOOL],
            config=RunnerConfig(max_steps=3),
        )
        result = runner.run(model="fake/m", system_prompt="sys", user_prompt="hi")

    assert result.steps == 3
    assert result.stop_reason.name == "max_steps"


def test_runner_dispatcher_exception_is_caught_and_surfaced(tmp_path):
    """A crashing dispatcher must not blow up the runner."""
    provider = FakeProvider([
        ScriptedTurn(
            tool_calls=[ToolCall(id="c1", name="boom", arguments={})],
            finish_reason="tool_calls",
        ),
        ScriptedTurn(text="ok"),
    ])

    def crashing_dispatch(call):
        raise RuntimeError("kapow")

    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(provider=provider, dispatcher=crashing_dispatch,
                        trace=trace, tools=[ECHO_TOOL])
        result = runner.run(model="fake/m", system_prompt="sys", user_prompt="hi")

    # Loop should have continued after the crash and ended naturally.
    assert result.stop_reason.name == "natural"
    # The tool message that went back to the model should carry the error.
    tool_msg = result.messages[-2]
    assert tool_msg.role == "tool"
    assert "dispatcher_crash" in (tool_msg.content or "")


def test_runner_token_budget_stops_loop(tmp_path):
    """When total_tokens exceeds the budget, the loop must stop."""
    big_usage = ScriptedTurn(
        tool_calls=[ToolCall(id="c", name="echo", arguments={"text": "x"})],
        finish_reason="tool_calls",
        usage=__import__("harness.provider", fromlist=["Usage"]).Usage(
            prompt_tokens=100, completion_tokens=100, total_tokens=200
        ),
    )
    provider = FakeProvider([big_usage] * 10)
    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(
            provider=provider,
            dispatcher=_make_dispatcher(),
            trace=trace,
            tools=[ECHO_TOOL],
            config=RunnerConfig(max_steps=10, total_token_budget=300),
        )
        result = runner.run(model="fake/m", system_prompt="sys", user_prompt="hi")

    assert result.stop_reason.name == "token_budget"
    # 200 tokens after step 1 < 300; 400 after step 2 >= 300, so we stop after step 2.
    assert result.steps == 2


def test_runner_forwards_seed_into_provider_request(tmp_path):
    provider = FakeProvider([
        ScriptedTurn(text="done"),
    ])
    with TraceLogger(tmp_path / "trace.jsonl") as trace:
        runner = Runner(provider=provider, dispatcher=_make_dispatcher(),
                        trace=trace, tools=[ECHO_TOOL])
        result = runner.run(
            model="fake/m",
            system_prompt="sys",
            user_prompt="hi",
            seed=42,
        )

    assert result.stop_reason.name == "natural"
    assert provider.calls[0]["seed"] == 42

    events = list(load_trace(tmp_path / "trace.jsonl"))
    response_ev = next(e for e in events if e.type == EventType.PROVIDER_RESPONSE)
    assert response_ev.payload["seed"] == 42
