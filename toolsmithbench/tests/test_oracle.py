"""Unit tests for harness.oracle.

Three layers of coverage:

1. `load_oracle` — JSON parsing + structural validation. Catches bad
   files cleanly, exposes the typed Oracle dataclass.

2. `replay_oracle` — drive the replay loop with a synthetic stub
   dispatcher. No sandbox involved; just verifies the loop short-circuits
   on first failure, accumulates results, and surfaces the right errors.

3. `check_task_oracle` end-to-end with a FakeSandbox + tiny in-test
   oracles. Validates that oracle replay actually flows through the
   real MetaToolDispatcher, persists state in /tools, and gets graded
   correctly by the family verifier. Real Docker is NOT required —
   FakeSandbox runs entries via host subprocess.

The big integration tests against the shipped families live under
`task_families/*/tests/` and run as part of the repo-root `pytest -q`
suite. They depend on the real generated oracles + assets.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.family.types import FamilyMetadata, Task, TaskFamily
from harness.meta_tools.dispatcher import DispatchContext, MetaToolDispatcher
from harness.meta_tools.store import seed_from_dir
from harness.oracle import (
    Oracle,
    OracleParseError,
    OracleStep,
    StepResult,
    _seed_tools,
    check_task_oracle,
    load_oracle,
    replay_oracle,
)
from harness.provider import ToolCall
from harness.trace import TraceLogger
from harness.verification import (
    BaseSequenceVerifier,
    ObjectiveResult,
    ScoreReport,
    Verifier,
    VerificationContext,
    checks,
)

from tests.fake_sandbox import FakeSandbox
from tests.stub_family import make_stub_family


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_oracle(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# load_oracle
# ---------------------------------------------------------------------------


def test_load_oracle_parses_minimal_valid_payload(tmp_path):
    p = _write_oracle(
        tmp_path / "oracle" / "oracle.json",
        {
            "task": "stub",
            "summary": "stub summary",
            "expected_authored_tools": ["a", "b"],
            "steps": [
                {"n": 1, "tool": "list_tools", "args": {}, "purpose": "look", "save_as": "tools"},
                {"n": 2, "tool": "call_tool", "args": {"name": "x", "input": {}}},
            ],
        },
    )
    oracle = load_oracle(p)
    assert isinstance(oracle, Oracle)
    assert oracle.task == "stub"
    assert oracle.summary == "stub summary"
    assert oracle.expected_authored_tools == ("a", "b")
    assert len(oracle.steps) == 2
    assert oracle.steps[0].tool == "list_tools"
    assert oracle.steps[0].save_as == "tools"
    assert oracle.steps[1].args == {"name": "x", "input": {}}


def test_load_oracle_missing_file_raises(tmp_path):
    with pytest.raises(OracleParseError):
        load_oracle(tmp_path / "nope.json")


def test_load_oracle_invalid_json_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not json")
    with pytest.raises(OracleParseError):
        load_oracle(p)


def test_load_oracle_missing_steps_raises(tmp_path):
    p = _write_oracle(tmp_path / "no_steps.json", {"task": "x"})
    with pytest.raises(OracleParseError):
        load_oracle(p)


def test_load_oracle_unknown_tool_raises(tmp_path):
    p = _write_oracle(
        tmp_path / "bad_tool.json",
        {"task": "x", "steps": [{"n": 1, "tool": "evil_tool", "args": {}}]},
    )
    with pytest.raises(OracleParseError):
        load_oracle(p)


# ---------------------------------------------------------------------------
# replay_oracle (with a stub dispatcher)
# ---------------------------------------------------------------------------


class _StubDispatcher:
    """A stand-in for MetaToolDispatcher that returns a scripted result."""

    def __init__(self, results: list[dict]):
        self._results = list(results)
        self.calls: list[ToolCall] = []

    def __call__(self, call: ToolCall) -> str:
        self.calls.append(call)
        if not self._results:
            return json.dumps({"ok": False, "error": "out of scripted results"})
        return json.dumps(self._results.pop(0))


def _oracle(steps: list[dict]) -> Oracle:
    return Oracle(
        task="t",
        summary="",
        steps=tuple(OracleStep.from_dict(s) for s in steps),
    )


def test_replay_oracle_all_steps_succeed():
    oracle = _oracle([
        {"n": 1, "tool": "list_tools", "args": {}},
        {"n": 2, "tool": "call_tool", "args": {"name": "x", "input": {}}},
    ])
    dispatcher = _StubDispatcher([{"ok": True}, {"ok": True}])
    result = replay_oracle(oracle, dispatcher)  # type: ignore[arg-type]
    assert result.success is True
    assert result.n_failed == 0
    assert result.first_failure is None
    assert len(result.steps) == 2
    assert all(s.ok for s in result.steps)
    assert len(dispatcher.calls) == 2


def test_replay_oracle_can_reuse_saved_state_in_later_args():
    oracle = _oracle([
        {"n": 1, "tool": "list_tools", "args": {}, "save_as": "tools_view"},
        {
            "n": 2,
            "tool": "call_tool",
            "args": {
                "name": "echo",
                "input": {
                    "payload": "$json:$state",
                    "count": "$state:tools_view.n",
                },
            },
        },
    ])
    dispatcher = _StubDispatcher([
        {"ok": True, "n": 3, "tools": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
        {"ok": True},
    ])
    result = replay_oracle(oracle, dispatcher)  # type: ignore[arg-type]
    assert result.success is True
    assert dispatcher.calls[1].arguments["input"]["count"] == 3
    assert json.loads(dispatcher.calls[1].arguments["input"]["payload"]) == {
        "tools_view": {"ok": True, "n": 3, "tools": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}
    }


def test_replay_oracle_short_circuits_on_first_failure():
    oracle = _oracle([
        {"n": 1, "tool": "list_tools", "args": {}},
        {"n": 2, "tool": "register_tool", "args": {"manifest": {}, "files": {}}},
        {"n": 3, "tool": "call_tool", "args": {"name": "x", "input": {}}},
    ])
    dispatcher = _StubDispatcher([
        {"ok": True},
        {"ok": False, "error": "manifest invalid"},
        {"ok": True},
    ])
    result = replay_oracle(oracle, dispatcher)  # type: ignore[arg-type]
    assert result.success is False
    assert result.n_failed == 1
    assert result.first_failure is not None
    assert result.first_failure.n == 2
    assert "manifest invalid" in result.first_failure.error
    # Only 2 of 3 steps were attempted because step 2 failed.
    assert len(dispatcher.calls) == 2
    assert len(result.steps) == 2


def test_replay_oracle_handles_non_json_dispatcher_output():
    oracle = _oracle([{"n": 1, "tool": "list_tools", "args": {}}])

    class _RawDispatcher:
        def __call__(self, call):
            return "this is not json"

    result = replay_oracle(oracle, _RawDispatcher())  # type: ignore[arg-type]
    assert result.success is False
    assert result.first_failure is not None
    assert "non-JSON" in result.first_failure.error


def test_replay_oracle_reports_state_lookup_failures():
    oracle = _oracle([
        {
            "n": 1,
            "tool": "call_tool",
            "args": {"name": "echo", "input": {"payload": "$state:missing.value"}},
        }
    ])
    dispatcher = _StubDispatcher([])
    result = replay_oracle(oracle, dispatcher)  # type: ignore[arg-type]
    assert result.success is False
    assert result.first_failure is not None
    assert "state resolution failed" in result.first_failure.error
    assert dispatcher.calls == []


def test_seed_tools_respects_family_builtin_allowlist(tmp_path):
    root = make_stub_family(
        tmp_path / "stub_family",
        builtin_allowlist=["read_file", "write_file"],
        with_injections=True,
    )
    from harness.family import load_family

    family = load_family(root)
    tools_dir = tmp_path / "seeded_tools"
    _seed_tools(tools_dir, family)
    names = sorted(
        child.name for child in tools_dir.iterdir()
        if child.is_dir() and (child / "manifest.json").exists()
    )
    assert names == ["noisy_logger", "read_file", "write_file"]


# ---------------------------------------------------------------------------
# check_task_oracle end-to-end (FakeSandbox + tiny in-test family)
# ---------------------------------------------------------------------------


@contextmanager
def _fake_sandbox_factory_factory():
    """Returns a factory that yields a FakeSandbox bound to the right mounts.

    The factory matches the (mounts, sandbox_config) signature
    `harness.oracle._real_sandbox` expects.
    """
    @contextmanager
    def _factory(mounts, sandbox_config):
        # Pull the host paths out of the MountSet.
        from harness.sandbox.mounts import (
            CONTAINER_ASSETS,
            CONTAINER_TOOLS,
            CONTAINER_WORK,
        )
        tools_host = None
        work_host = None
        assets_host = None
        for m in mounts.mounts:
            if m.container == CONTAINER_TOOLS:
                tools_host = m.host
            elif m.container == CONTAINER_WORK:
                work_host = m.host
            elif m.container == CONTAINER_ASSETS:
                assets_host = m.host
        assert tools_host is not None and work_host is not None
        sb = FakeSandbox(
            tools_host=tools_host,
            work_host=work_host,
            assets_host=assets_host,
        )
        yield sb

    yield _factory


@pytest.fixture
def episode_dirs():
    """Create a /tmp-anchored episode tree (so write_file's safety check passes)."""
    root = Path(tempfile.mkdtemp(prefix=f"oracle-test-{uuid.uuid4().hex[:6]}-", dir="/tmp"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _make_simple_family(family_root: Path) -> TaskFamily:
    """Construct a tiny in-memory TaskFamily that uses BaseSequenceVerifier."""
    family_root.mkdir(parents=True, exist_ok=True)
    task_dir = family_root / "tasks" / "01_echo"
    task_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Echo a number to /work/answer.txt.")
    (task_dir / "assets").mkdir()
    hidden = task_dir / "hidden_tests"
    hidden.mkdir()
    (hidden / "check.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "answer = Path(os.environ.get('WORK_DIR', '/work')) / 'answer.txt'\n"
        "sys.exit(0 if answer.exists() and answer.read_text().strip() == '42' else 1)\n"
    )
    oracle_dir = task_dir / "oracle"
    oracle_dir.mkdir()
    # We won't load these via load_family — we just need a Task whose
    # oracle_dir points at the on-disk files.

    oracle_payload = {
        "task": "01_echo",
        "summary": "echo 42",
        "steps": [
            {"n": 1, "tool": "list_tools", "args": {}, "purpose": "discover"},
            {
                "n": 2,
                "tool": "call_tool",
                "args": {
                    "name": "write_file",
                    "input": {"path": "/work/answer.txt", "content": "42"},
                },
                "purpose": "write the answer",
            },
        ],
        "expected_authored_tools": [],
    }
    (oracle_dir / "oracle.json").write_text(json.dumps(oracle_payload))

    # Build the Task and TaskFamily by hand (avoiding load_family which
    # would require a verifier.py on disk).
    task = Task(
        name="01_echo",
        root=task_dir,
        instruction="Echo a number.",
        assets_dir=task_dir / "assets",
        hidden_tests_dir=hidden,
        oracle_dir=oracle_dir,
        family_name="oracletest",
        sequence_index=1,
    )

    class _HostHiddenVerifier(BaseSequenceVerifier):
        family = "oracletest"

        def _run_hidden_tests(self, ctx):
            # Run the hidden test as a host subprocess against ctx.work_dir.
            import os
            import subprocess
            import sys

            if ctx.hidden_tests_dir is None:
                return checks.HiddenTestsReport()
            report = checks.HiddenTestsReport()
            for script in sorted(ctx.hidden_tests_dir.iterdir()):
                if script.suffix != ".py":
                    continue
                env = {**os.environ, "WORK_DIR": str(ctx.work_dir)}
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    env=env,
                    capture_output=True,
                )
                report.results.append(
                    checks.HiddenTestResult(
                        name=script.name,
                        passed=(proc.returncode == 0),
                        exit_code=proc.returncode,
                    )
                )
            return report

    family = TaskFamily(
        root=family_root,
        metadata=FamilyMetadata(name="oracletest"),
        tasks=[task],
        injections_dir=None,
        verifier_module=type("M", (), {})(),
        verifier_cls=_HostHiddenVerifier,
        order=None,
    )
    return family


def test_check_task_oracle_passes_with_correct_oracle(episode_dirs):
    family = _make_simple_family(episode_dirs / "family")
    task = family.tasks[0]
    tools_host = episode_dirs / "tools"
    tools_host.mkdir()
    seed_from_dir(tools_host, BUILTIN_TOOLS_DIR, source="builtin")
    work_host = episode_dirs / "work"
    trace_path = episode_dirs / "trace.jsonl"

    with _fake_sandbox_factory_factory() as factory:
        rep = check_task_oracle(
            family=family,
            task=task,
            tools_host=tools_host,
            work_host=work_host,
            trace_path=trace_path,
            sandbox_factory=factory,
        )
    assert rep.oracle_present is True, rep.error
    assert rep.replay_success is True, rep.error
    assert rep.score_report is not None
    assert rep.success is True
    # /work/answer.txt should now contain "42".
    assert (work_host / "answer.txt").read_text() == "42"


def test_check_task_oracle_can_compose_saved_state_across_steps(episode_dirs):
    family = _make_simple_family(episode_dirs / "family")
    task = family.tasks[0]
    stateful_payload = {
        "task": "01_echo",
        "summary": "compose through saved oracle state",
        "steps": [
            {
                "n": 1,
                "tool": "call_tool",
                "args": {
                    "name": "write_file",
                    "input": {"path": "/work/raw.txt", "content": "41"},
                },
                "purpose": "Seed an intermediate artifact.",
            },
            {
                "n": 2,
                "tool": "call_tool",
                "args": {
                    "name": "read_file",
                    "input": {"path": "/work/raw.txt"},
                },
                "purpose": "Read the intermediate artifact.",
                "save_as": "raw_file",
            },
            {
                "n": 3,
                "tool": "call_tool",
                "args": {
                    "name": "run_python",
                    "input": {
                        "source": (
                            "import json, sys\n"
                            "from pathlib import Path\n"
                            "state = json.loads(sys.stdin.read() or '{}')\n"
                            "raw = state['raw_file']['result']['content'].strip()\n"
                            "Path('/work/answer.txt').write_text(str(int(raw) + 1), encoding='utf-8')\n"
                        ),
                        "cwd": "/work",
                        "stdin": "$json:$state",
                    },
                },
                "purpose": "Write the final answer from previously saved oracle state.",
            },
        ],
    }
    (task.oracle_dir / "oracle.json").write_text(json.dumps(stateful_payload))

    tools_host = episode_dirs / "tools"
    tools_host.mkdir()
    seed_from_dir(tools_host, BUILTIN_TOOLS_DIR, source="builtin")
    work_host = episode_dirs / "work"
    trace_path = episode_dirs / "trace.jsonl"

    with _fake_sandbox_factory_factory() as factory:
        rep = check_task_oracle(
            family=family,
            task=task,
            tools_host=tools_host,
            work_host=work_host,
            trace_path=trace_path,
            sandbox_factory=factory,
        )
    assert rep.oracle_present is True, rep.error
    assert rep.replay_success is True, rep.error
    assert rep.score_report is not None
    assert rep.success is True
    assert (work_host / "answer.txt").read_text() == "42"


def test_check_task_oracle_reports_replay_failure(episode_dirs):
    family = _make_simple_family(episode_dirs / "family")
    task = family.tasks[0]
    # Corrupt the oracle.json so step 2 will fail (write_file requires
    # `content`; we drop it).
    bad_payload = {
        "task": "01_echo",
        "summary": "broken",
        "steps": [
            {"n": 1, "tool": "list_tools", "args": {}},
            {
                "n": 2,
                "tool": "call_tool",
                "args": {
                    "name": "write_file",
                    "input": {"path": "/work/answer.txt"},  # missing 'content'
                },
            },
        ],
    }
    (task.oracle_dir / "oracle.json").write_text(json.dumps(bad_payload))

    tools_host = episode_dirs / "tools"
    tools_host.mkdir()
    seed_from_dir(tools_host, BUILTIN_TOOLS_DIR, source="builtin")
    work_host = episode_dirs / "work"
    trace_path = episode_dirs / "trace.jsonl"

    with _fake_sandbox_factory_factory() as factory:
        rep = check_task_oracle(
            family=family,
            task=task,
            tools_host=tools_host,
            work_host=work_host,
            trace_path=trace_path,
            sandbox_factory=factory,
        )
    assert rep.replay_success is False
    assert rep.success is False
    assert rep.replay_first_failure is not None
    assert rep.replay_first_failure.n == 2


def test_check_task_oracle_missing_oracle_returns_skip(episode_dirs):
    family = _make_simple_family(episode_dirs / "family")
    task = family.tasks[0]
    # Remove the oracle.json file so the lookup misses.
    (task.oracle_dir / "oracle.json").unlink()

    tools_host = episode_dirs / "tools"
    tools_host.mkdir()
    seed_from_dir(tools_host, BUILTIN_TOOLS_DIR, source="builtin")
    work_host = episode_dirs / "work"
    trace_path = episode_dirs / "trace.jsonl"

    with _fake_sandbox_factory_factory() as factory:
        rep = check_task_oracle(
            family=family,
            task=task,
            tools_host=tools_host,
            work_host=work_host,
            trace_path=trace_path,
            sandbox_factory=factory,
        )
    assert rep.oracle_present is False
    assert rep.success is False
    assert "no oracle" in rep.error
