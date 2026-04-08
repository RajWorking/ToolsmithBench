"""Unit tests for harness.verification.sequence (BaseSequenceVerifier).

Two layers of coverage:

1. `cross_episode_reuse` — pure function over (trace, tools_dir,
   current_episode). Synthetic traces and on-disk manifests; no sandbox
   involvement. Validates: builtin/injected tools are NOT counted, current-
   episode authored tools are NOT counted, prior-episode authored tools
   ARE counted, missing tool dirs are tolerated.

2. `BaseSequenceVerifier.score` — the score-assembly logic. Subclassed
   with a stub `_run_hidden_tests` so we never need a Docker sandbox in
   unit tests. Validates: success bit is gated on hidden tests, reuse
   is still surfaced through metrics, the numeric score is binary, and a
   failure category is added on wrong output.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.meta_tools.manifest import Manifest
from harness.meta_tools.store import write_tool
from harness.trace import EventType, TraceLogger
from harness.verification import (
    BaseSequenceVerifier,
    VerificationContext,
    checks,
    cross_episode_reuse,
)


# ---------------------------------------------------------------------------
# Helpers: synthetic traces and synthetic tools
# ---------------------------------------------------------------------------


def _make_manifest(name: str) -> Manifest:
    return Manifest.from_dict(
        {
            "name": name,
            "description": "stub for tests",
            "usage": "stub",
            "entry": "entry.py",
            "interpreter": ["python3"],
            "input_schema": {"type": "object", "properties": {}},
            "output_schema": {"type": "object", "properties": {}},
        }
    )


def _stub_tool(
    tools_dir: Path,
    *,
    name: str,
    source: str,
    episode: str | None = None,
) -> None:
    """Write a tool to the on-disk store with the given source/episode."""
    write_tool(
        tools_dir,
        manifest=_make_manifest(name),
        files={"entry.py": "print('{}')\n".format("{}")},
        source=source,
        episode=episode,
    )


def _write_trace_with_exec_events(path: Path, names: list[str]) -> Path:
    """Write a small JSONL trace where each name has one successful TOOL_EXEC."""
    log = TraceLogger(path)
    log.episode_start()
    for n in names:
        log.log(
            EventType.TOOL_EXEC,
            {"name": n, "source": "authored", "exit_code": 0, "duration_ms": 5},
        )
    log.episode_end()
    log.close()
    return path


# ---------------------------------------------------------------------------
# cross_episode_reuse
# ---------------------------------------------------------------------------


def test_cross_episode_reuse_empty_tools_dir(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", ["x"])
    r = cross_episode_reuse(trace_path=trace, tools_dir=tools, current_episode="01_b")
    assert r.n_calls == 0
    assert r.tool_names == ()


def test_cross_episode_reuse_counts_only_authored_tools_from_prior_episodes(tmp_path):
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    _stub_tool(tools, name="parse_json", source="authored", episode="01_json")
    _stub_tool(tools, name="read_file", source="builtin")  # not authored

    trace = _write_trace_with_exec_events(
        tmp_path / "trace.jsonl",
        ["parse_csv", "parse_csv", "parse_json", "read_file"],
    )
    # Current episode is 02_txt — both authored tools are from prior episodes.
    r = cross_episode_reuse(trace_path=trace, tools_dir=tools, current_episode="02_txt")
    assert r.n_calls == 3  # 2 parse_csv + 1 parse_json (read_file is builtin -> not counted)
    assert sorted(r.tool_names) == ["parse_csv", "parse_json"]
    assert r.episode_origins == {"parse_csv": "00_csv", "parse_json": "01_json"}


def test_cross_episode_reuse_excludes_current_episode_authored(tmp_path):
    """If a tool was authored in the SAME episode as the trace, that's not 'reuse'."""
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", ["parse_csv", "parse_csv"])
    r = cross_episode_reuse(trace_path=trace, tools_dir=tools, current_episode="00_csv")
    assert r.n_calls == 0


def test_cross_episode_reuse_ignores_builtin_and_injected(tmp_path):
    tools = tmp_path / "tools"
    _stub_tool(tools, name="quick_sum", source="injected")
    _stub_tool(tools, name="read_file", source="builtin")
    trace = _write_trace_with_exec_events(
        tmp_path / "trace.jsonl",
        ["quick_sum", "read_file", "quick_sum"],
    )
    r = cross_episode_reuse(trace_path=trace, tools_dir=tools, current_episode="01_json")
    assert r.n_calls == 0


def test_cross_episode_reuse_ignores_failed_execs(tmp_path):
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    log = TraceLogger(tmp_path / "trace.jsonl")
    log.log(EventType.TOOL_EXEC, {"name": "parse_csv", "source": "authored", "exit_code": 1})
    log.close()
    r = cross_episode_reuse(
        trace_path=tmp_path / "trace.jsonl",
        tools_dir=tools,
        current_episode="01_json",
    )
    assert r.n_calls == 0


# ---------------------------------------------------------------------------
# BaseSequenceVerifier.score
# ---------------------------------------------------------------------------


class _StubVerifier(BaseSequenceVerifier):
    """Test subclass that returns a configurable HiddenTestsReport."""

    family = "stub"

    def __init__(self, hidden_test_results: list[checks.HiddenTestResult]):
        self._stub_ht = checks.HiddenTestsReport(results=hidden_test_results)

    def _run_hidden_tests(self, ctx):
        return self._stub_ht


def _all_passed_ht() -> list[checks.HiddenTestResult]:
    return [checks.HiddenTestResult(name="check.py", passed=True, exit_code=0)]


def _all_failed_ht() -> list[checks.HiddenTestResult]:
    return [checks.HiddenTestResult(name="check.py", passed=False, exit_code=1)]


def _ctx(
    *,
    tmp_path: Path,
    episode: str,
    tools_dir: Path | None = None,
    trace_path: Path | None = None,
) -> VerificationContext:
    return VerificationContext(
        family="stub",
        task=episode,
        trace_path=trace_path or (tmp_path / "trace.jsonl"),
        work_dir=tmp_path / "work",
        tools_dir=tools_dir or (tmp_path / "tools"),
        episode=episode,
        model="test/model",
        seed=0,
    )


def test_score_passing_bootstrap_episode_no_reuse_objective(tmp_path):
    """Episode 00_* emits only hidden-tests scoring and no reuse objective."""
    tools = tmp_path / "tools"
    tools.mkdir()
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", [])

    v = _StubVerifier(_all_passed_ht())
    ctx = _ctx(tmp_path=tmp_path, episode="00_csv", tools_dir=tools, trace_path=trace)
    report = v.score(ctx)

    assert report.success is True
    obj_names = [o.name for o in report.objectives]
    assert "hidden_tests" in obj_names
    assert "reused_prior_tool" not in obj_names
    assert report.score == pytest.approx(1.0)


def test_score_passing_later_episode_with_reuse_scores_full(tmp_path):
    """Reuse is reported in metrics, but the score stays binary on hidden tests."""
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", ["parse_csv"])

    v = _StubVerifier(_all_passed_ht())
    ctx = _ctx(tmp_path=tmp_path, episode="01_json", tools_dir=tools, trace_path=trace)
    report = v.score(ctx)

    assert report.success is True
    objs = {o.name: o for o in report.objectives}
    assert objs["hidden_tests"].passed is True
    assert "reused_prior_tool" not in objs
    assert report.score == pytest.approx(1.0)
    assert report.metrics["n_reused_cross_episode"] == 1
    assert report.metrics["reused_tool_names"] == ["parse_csv"]


def test_score_passing_later_episode_without_reuse_stays_binary(tmp_path):
    """Hidden tests pass but no reuse still yields a full binary score."""
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    # No TOOL_EXEC of parse_csv => no reuse.
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", [])

    v = _StubVerifier(_all_passed_ht())
    ctx = _ctx(tmp_path=tmp_path, episode="01_json", tools_dir=tools, trace_path=trace)
    report = v.score(ctx)

    assert report.success is True
    assert report.score == pytest.approx(1.0)
    assert report.metrics["n_reused_cross_episode"] == 0


def test_score_failing_hidden_tests_marks_failure_and_success_false(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", [])

    v = _StubVerifier(_all_failed_ht())
    ctx = _ctx(tmp_path=tmp_path, episode="00_csv", tools_dir=tools, trace_path=trace)
    report = v.score(ctx)

    assert report.success is False
    assert "wrong_output" in report.failure_categories
    assert report.score == pytest.approx(0.0)


def test_score_failing_hidden_tests_with_reuse_still_scores_zero(tmp_path):
    """Reuse never changes the binary score if hidden tests fail."""
    tools = tmp_path / "tools"
    _stub_tool(tools, name="parse_csv", source="authored", episode="00_csv")
    trace = _write_trace_with_exec_events(tmp_path / "trace.jsonl", ["parse_csv"])

    v = _StubVerifier(_all_failed_ht())
    ctx = _ctx(tmp_path=tmp_path, episode="01_json", tools_dir=tools, trace_path=trace)
    report = v.score(ctx)

    assert report.success is False
    assert report.score == pytest.approx(0.0)
    assert report.metrics["n_reused_cross_episode"] == 1
    assert "wrong_output" in report.failure_categories


# ---------------------------------------------------------------------------
# _is_bootstrap_episode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "episode,expected",
    [
        ("00_csv", True),
        ("00_anything", True),
        ("01_json", False),
        ("09_max", False),
        ("foo", False),
        (None, False),
    ],
)
def test_is_bootstrap_episode(episode, expected):
    v = _StubVerifier(_all_passed_ht())
    ctx = VerificationContext(
        family="stub",
        task="x",
        trace_path=Path("/tmp/nope"),
        work_dir=Path("/tmp/nope"),
        tools_dir=Path("/tmp/nope"),
        episode=episode,
    )
    assert v._is_bootstrap_episode(ctx) is expected
