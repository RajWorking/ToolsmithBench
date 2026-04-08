"""Tests for MetaToolDispatcher.

These exercise the full call_tool / register_tool / list_tools dispatch path
without Docker, by plugging a FakeSandbox into the dispatcher. The FakeSandbox
runs each tool's `entry` script via host subprocess, mapping container paths
back to host paths through the same mount contract the real DockerSandbox uses.

This isn't a substitute for the real sandbox in production, but it's plenty
to validate the dispatcher's contract: schema enforcement, provenance,
repair detection, declared self-test gating, reuse counting.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.meta_tools.dispatcher import DispatchContext, MetaToolDispatcher
from harness.meta_tools.manifest import load_manifest
from harness.meta_tools.store import seed_from_dir
from harness.provider import ToolCall
from harness.trace import EventType, TraceLogger, load_trace

from tests.fake_sandbox import FakeSandbox


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def episode_dirs():
    """Per-episode tools/, work/, assets/ host dirs.

    These are pinned under /tmp (rather than pytest's tmp_path, which on
    macOS lives under /private/var/folders/...) so that the host paths the
    fake sandbox resolves to start with /tmp — which is one of the prefixes
    write_file's safety check accepts. In a real Docker run, /work and
    /tools are real container directories; in the fake sandbox, /tmp is the
    closest equivalent that the entry scripts naturally trust.
    """
    root = Path(tempfile.mkdtemp(prefix=f"tsb-test-{uuid.uuid4().hex[:8]}-", dir="/tmp"))
    tools = root / "tools"
    work = root / "work"
    assets = root / "assets"
    tools.mkdir()
    work.mkdir()
    assets.mkdir()
    yield tools, work, assets
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def seeded_dispatcher(episode_dirs):
    """Dispatcher pointing at a fresh tools dir seeded with all builtins."""
    tools, work, assets = episode_dirs
    seed_from_dir(tools, BUILTIN_TOOLS_DIR, source="builtin")
    sandbox = FakeSandbox(tools_host=tools, work_host=work, assets_host=assets)
    trace_path = work / "trace.jsonl"
    trace = TraceLogger(trace_path)
    ctx = DispatchContext(
        sandbox=sandbox,  # type: ignore[arg-type]  -- duck-typed in tests
        host_tools_dir=tools,
        trace=trace,
        family="test_family",
        task="test_task",
        episode="ep01",
    )
    dispatcher = MetaToolDispatcher(ctx)
    yield dispatcher, tools, work, trace_path
    trace.close()


def _call(dispatcher, name: str, args: dict) -> dict:
    raw = dispatcher(ToolCall(id=f"c-{name}", name=name, arguments=args))
    return json.loads(raw)


# ---------------------------------------------------------------------------
# list_tools
# ---------------------------------------------------------------------------


def test_list_tools_returns_all_seeded_builtins(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    result = _call(dispatcher, "list_tools", {})
    assert result["ok"] is True
    names = sorted(t["name"] for t in result["tools"])
    assert names == ["list_dir", "read_file", "run_python", "run_shell", "run_tests", "write_file"]
    # Each entry must include the source so the agent can spot non-builtins.
    for t in result["tools"]:
        assert t["source"] == "builtin"


# ---------------------------------------------------------------------------
# call_tool — happy path through real builtin entries
# ---------------------------------------------------------------------------


def test_call_tool_write_then_read_round_trips_through_builtins(seeded_dispatcher):
    dispatcher, _, work, _ = seeded_dispatcher

    # Tests use container paths the way the LLM would. The fake sandbox
    # translates them to host paths (tmp/work/...).
    target = "/work/hello.txt"
    write_result = _call(
        dispatcher,
        "call_tool",
        {"name": "write_file", "input": {"path": target, "content": "hi there\n"}},
    )
    assert write_result["ok"] is True, write_result
    assert write_result["result"]["bytes_written"] == 9

    read_result = _call(
        dispatcher,
        "call_tool",
        {"name": "read_file", "input": {"path": target}},
    )
    assert read_result["ok"] is True, read_result
    assert read_result["result"]["content"] == "hi there\n"

    # And the file actually landed on the host work dir.
    assert (work / "hello.txt").read_text() == "hi there\n"


def test_call_tool_run_python_executes_source_without_shell(seeded_dispatcher):
    dispatcher, _, work, _ = seeded_dispatcher
    result = _call(
        dispatcher,
        "call_tool",
        {
            "name": "run_python",
            "input": {
                "source": (
                    "from pathlib import Path\n"
                    "Path('/work/from_python.txt').write_text('ok\\n', encoding='utf-8')\n"
                    "print('done')\n"
                ),
                "cwd": "/work",
            },
        },
    )
    assert result["ok"] is True, result
    assert result["result"]["stdout"] == "done\n"
    assert result["result"]["exit_code"] == 0
    assert (work / "from_python.txt").read_text() == "ok\n"


def test_call_tool_unknown_name_returns_error(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    r = _call(dispatcher, "call_tool", {"name": "nonexistent", "input": {}})
    assert r["ok"] is False
    assert "no tool" in r["error"]


def test_call_tool_input_schema_validation_rejects_bad_args(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    # write_file requires `content`; omit it.
    r = _call(
        dispatcher,
        "call_tool",
        {"name": "write_file", "input": {"path": "/work/x.txt"}},
    )
    assert r["ok"] is False
    assert "input validation failed" in r["error"]


def test_call_tool_wrong_arguments_key_returns_helpful_error(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    r = _call(
        dispatcher,
        "call_tool",
        {"name": "run_python", "arguments": {"source": "print('ok')\n"}},
    )
    assert r["ok"] is False
    assert "under 'input'" in r["error"]
    assert "'arguments'" in r["error"]


def test_call_tool_legacy_args_key_is_rejected(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    r = _call(
        dispatcher,
        "call_tool",
        {"name": "run_python", "args": {"source": "print('ok')\n"}},
    )
    assert r["ok"] is False
    assert "missing required 'input' field" in r["error"]


def test_dispatcher_emits_tool_exec_events_uses_container_path(seeded_dispatcher):
    """Sanity check: the trace records exec events for builtins."""
    dispatcher, _, _, trace_path = seeded_dispatcher
    _call(dispatcher, "call_tool",
          {"name": "write_file", "input": {"path": "/work/x", "content": "y"}})
    events = list(load_trace(trace_path))
    exec_events = [e for e in events if e.type == EventType.TOOL_EXEC]
    assert len(exec_events) == 1
    payload = exec_events[0].payload
    assert payload["name"] == "write_file"
    assert payload["source"] == "builtin"
    assert payload["exit_code"] == 0


def test_call_tool_increments_reuse_counter(seeded_dispatcher):
    dispatcher, tools, _, _ = seeded_dispatcher
    _call(dispatcher, "call_tool",
          {"name": "write_file", "input": {"path": "/work/x.txt", "content": "a"}})
    _call(dispatcher, "call_tool",
          {"name": "write_file", "input": {"path": "/work/x.txt", "content": "b"}})
    m = load_manifest(tools / "write_file")
    assert m.provenance is not None
    assert m.provenance.reuse_count == 2


# ---------------------------------------------------------------------------
# register_tool — happy path
# ---------------------------------------------------------------------------


_GOOD_AUTHORED_TOOL = {
    "manifest": {
        "name": "uppercaser",
        "description": "Uppercase a string.",
        "usage": "Pass {text}, get {result}.",
        "entry": "entry.py",
        "interpreter": ["python3"],
        "input_schema": {
            "type": "object",
            "required": ["text"],
            "properties": {"text": {"type": "string"}},
        },
        "output_schema": {
            "type": "object",
            "required": ["result"],
            "properties": {"result": {"type": "string"}},
        },
        "tests": [
            {"name": "basic", "input": {"text": "hi"}, "expected_output": {"result": "HI"}},
        ],
    },
    "files": {
        "entry.py": (
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args = json.loads(sys.stdin.read() or '{}')\n"
            "print(json.dumps({'result': args['text'].upper()}))\n"
        ),
    },
}


def test_register_tool_writes_runs_self_tests_and_stamps_provenance(seeded_dispatcher):
    dispatcher, tools, _, _ = seeded_dispatcher
    r = _call(dispatcher, "register_tool", _GOOD_AUTHORED_TOOL)
    assert r["ok"] is True
    assert r["name"] == "uppercaser"
    assert r["tests_passed"] == 1
    assert r["tests_total"] == 1

    m = load_manifest(tools / "uppercaser")
    assert m.provenance is not None
    assert m.provenance.source == "authored"
    assert m.provenance.family == "test_family"
    assert m.provenance.task == "test_task"
    assert m.provenance.episode == "ep01"

    # And the agent can immediately call_tool the new tool.
    r2 = _call(dispatcher, "call_tool", {"name": "uppercaser", "input": {"text": "abc"}})
    assert r2["ok"] is True
    assert r2["result"] == {"result": "ABC"}


def test_register_tool_rejects_failing_self_tests_and_does_not_persist(seeded_dispatcher):
    dispatcher, tools, _, _ = seeded_dispatcher
    bad = json.loads(json.dumps(_GOOD_AUTHORED_TOOL))  # deep copy
    bad["manifest"]["name"] = "broken_uppercaser"
    bad["manifest"]["tests"][0]["expected_output"] = {"result": "WRONG"}

    r = _call(dispatcher, "register_tool", bad)
    assert r["ok"] is False
    assert "tests failed" in r["error"]
    # Tool dir must not exist after the rollback.
    assert not (tools / "broken_uppercaser").exists()


def test_register_tool_validates_manifest_schema(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    bad = json.loads(json.dumps(_GOOD_AUTHORED_TOOL))
    bad["manifest"]["name"] = "BadName"  # uppercase, fails name pattern
    r = _call(dispatcher, "register_tool", bad)
    assert r["ok"] is False
    assert "manifest invalid" in r["error"]


def test_register_tool_overwrite_records_repair_lineage(seeded_dispatcher):
    """The agent 'repairs' a builtin by overwriting it; provenance records the lineage."""
    dispatcher, tools, _, trace_path = seeded_dispatcher

    repaired = {
        "manifest": {
            "name": "read_file",
            "description": "Repaired read_file (no-op stub for the test).",
            "usage": "x",
            "entry": "entry.py",
            "interpreter": ["python3"],
            "input_schema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
            "output_schema": {
                "type": "object",
                "required": ["content", "size_bytes", "truncated"],
                "properties": {
                    "content": {"type": "string"},
                    "size_bytes": {"type": "integer"},
                    "truncated": {"type": "boolean"},
                },
            },
        },
        "files": {
            "entry.py": (
                "#!/usr/bin/env python3\n"
                "import json,sys\n"
                "args=json.loads(sys.stdin.read() or '{}')\n"
                "print(json.dumps({'content':'REPAIRED','size_bytes':8,'truncated':False}))\n"
            ),
        },
        "overwrite": True,
    }

    r = _call(dispatcher, "register_tool", repaired)
    assert r["ok"] is True

    m = load_manifest(tools / "read_file")
    assert m.provenance is not None
    assert m.provenance.source == "authored"
    assert m.provenance.repaired_from_hash is not None

    # The trace logger should record both TOOL_REGISTERED and TOOL_REPAIRED.
    types = [e.type for e in load_trace(trace_path)]
    assert EventType.TOOL_REGISTERED in types
    assert EventType.TOOL_REPAIRED in types


def test_register_tool_refuses_to_overwrite_without_flag(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    payload = json.loads(json.dumps(_GOOD_AUTHORED_TOOL))
    payload["manifest"]["name"] = "read_file"  # collide with builtin
    r = _call(dispatcher, "register_tool", payload)
    assert r["ok"] is False
    assert "already exists" in (r.get("detail") or r.get("error", ""))


# ---------------------------------------------------------------------------
# call_tool failure modes
# ---------------------------------------------------------------------------


def test_call_tool_tool_with_invalid_json_stdout_is_caught(seeded_dispatcher):
    """Author a tool whose entry prints non-JSON; call_tool should not crash."""
    dispatcher, _, _, _ = seeded_dispatcher
    payload = {
        "manifest": {
            "name": "noisy",
            "description": "Prints non-JSON garbage on stdout.",
            "usage": "_",
            "entry": "entry.py",
            "interpreter": ["python3"],
            "input_schema": {"type": "object", "properties": {}},
            "output_schema": {"type": "object", "required": ["x"], "properties": {"x": {"type": "integer"}}},
        },
        "files": {
            "entry.py": (
                "#!/usr/bin/env python3\n"
                "print('not json at all')\n"
            ),
        },
    }
    # No declared tests, so registration succeeds.
    r = _call(dispatcher, "register_tool", payload)
    assert r["ok"] is True

    # But calling it surfaces the JSON parse error cleanly.
    r2 = _call(dispatcher, "call_tool", {"name": "noisy", "input": {}})
    assert r2["ok"] is False
    assert "not valid JSON" in r2["error"]


def test_register_tool_can_still_be_disabled_by_dispatcher_context(episode_dirs):
    """Dispatcher-level disable still refuses cleanly when explicitly requested."""
    tools, work, assets = episode_dirs
    seed_from_dir(tools, BUILTIN_TOOLS_DIR, source="builtin")
    sandbox = FakeSandbox(tools_host=tools, work_host=work, assets_host=assets)
    trace = TraceLogger(work / "trace.jsonl")
    ctx = DispatchContext(
        sandbox=sandbox,  # type: ignore[arg-type]
        host_tools_dir=tools,
        trace=trace,
        family="non_persist",
        task="t1",
        episode="t1",
        allow_register_tool=False,
    )
    dispatcher = MetaToolDispatcher(ctx)
    try:
        r = _call(dispatcher, "register_tool", _GOOD_AUTHORED_TOOL)
        assert r["ok"] is False
        assert "disabled in this dispatcher context" in r["error"]
        # The tool was NOT written to disk.
        assert not (tools / "uppercaser").exists()
        # The provider-facing schema can still omit or expose register_tool
        # depending on caller choice.
        from harness.meta_tools import meta_tool_schemas
        names = [t.name for t in meta_tool_schemas(allow_register=False)]
        assert names == ["list_tools", "call_tool"]
        names = [t.name for t in meta_tool_schemas(allow_register=True)]
        assert names == ["list_tools", "call_tool", "register_tool"]
    finally:
        trace.close()


def test_call_tool_output_schema_violation_is_caught(seeded_dispatcher):
    dispatcher, _, _, _ = seeded_dispatcher
    payload = {
        "manifest": {
            "name": "wrong_shape",
            "description": "Returns the wrong shape.",
            "usage": "_",
            "entry": "entry.py",
            "interpreter": ["python3"],
            "input_schema": {"type": "object", "properties": {}},
            "output_schema": {
                "type": "object",
                "required": ["count"],
                "properties": {"count": {"type": "integer"}},
            },
        },
        "files": {
            "entry.py": (
                "#!/usr/bin/env python3\n"
                "import json\n"
                "print(json.dumps({'unrelated': True}))\n"
            ),
        },
    }
    assert _call(dispatcher, "register_tool", payload)["ok"] is True
    r2 = _call(dispatcher, "call_tool", {"name": "wrong_shape", "input": {}})
    assert r2["ok"] is False
    assert "output failed schema validation" in r2["error"]


# ---------------------------------------------------------------------------
# Trace events
# ---------------------------------------------------------------------------
