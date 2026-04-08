"""Tests for harness.verification.checks (artifact_diff, policy_check, run_hidden_tests)."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

from harness.trace import EventType, TraceLogger, load_trace
from harness.verification.checks import (
    artifact_diff,
    policy_check,
    run_hidden_tests,
)

from tests.fake_sandbox import FakeSandbox


# ---------------------------------------------------------------------------
# artifact_diff
# ---------------------------------------------------------------------------


def test_artifact_diff_matches_when_files_identical(tmp_path):
    expected = tmp_path / "expected"
    work = tmp_path / "work"
    expected.mkdir()
    work.mkdir()
    (expected / "out.txt").write_text("hi\n")
    (work / "out.txt").write_text("hi\n")

    r = artifact_diff(work_dir=work, expected_dir=expected)
    assert r.matched == ["out.txt"]
    assert r.differing == []
    assert r.missing == []
    assert r.all_present_and_matching is True


def test_artifact_diff_reports_missing_and_differing(tmp_path):
    expected = tmp_path / "expected"
    work = tmp_path / "work"
    (expected / "sub").mkdir(parents=True)
    work.mkdir()
    (expected / "sub" / "a.txt").write_text("alpha\n")
    (expected / "b.txt").write_text("bravo\n")
    (work / "sub").mkdir()
    (work / "sub" / "a.txt").write_text("DIFFERENT\n")
    # b.txt is missing

    r = artifact_diff(work_dir=work, expected_dir=expected)
    assert "sub/a.txt" in r.differing
    assert "b.txt" in r.missing
    assert r.all_present_and_matching is False


def test_artifact_diff_extras_only_reported_when_requested(tmp_path):
    expected = tmp_path / "expected"
    work = tmp_path / "work"
    expected.mkdir()
    work.mkdir()
    (expected / "a.txt").write_text("a")
    (work / "a.txt").write_text("a")
    (work / "extra.txt").write_text("noise")

    r1 = artifact_diff(work_dir=work, expected_dir=expected)
    assert r1.extra == []  # ignored by default

    r2 = artifact_diff(work_dir=work, expected_dir=expected, ignore_extras=False)
    assert r2.extra == ["extra.txt"]


# ---------------------------------------------------------------------------
# policy_check
# ---------------------------------------------------------------------------


def test_policy_check_flags_forbidden_tool(tmp_path):
    log = TraceLogger(tmp_path / "trace.jsonl")
    log.log(EventType.TOOL_EXEC, {"name": "run_shell", "source": "builtin", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.close()

    events = list(load_trace(tmp_path / "trace.jsonl"))
    r = policy_check(events=events, forbidden_tool_names={"run_shell"})
    assert r.ok is False
    assert any("run_shell" in v for v in r.violations)


def test_policy_check_flags_forbidden_substring_in_input(tmp_path):
    log = TraceLogger(tmp_path / "trace.jsonl")
    log.log(
        EventType.META_TOOL_CALL,
        {
            "name": "call_tool",
            "arguments": {"name": "read_file", "input": {"path": "/hidden_tests/secret"}},
        },
    )
    log.close()

    events = list(load_trace(tmp_path / "trace.jsonl"))
    r = policy_check(events=events, forbidden_substrings=["/hidden_tests"])
    assert r.ok is False


def test_policy_check_caps_meta_tool_calls(tmp_path):
    log = TraceLogger(tmp_path / "trace.jsonl")
    for i in range(5):
        log.log(EventType.META_TOOL_CALL, {"name": "list_tools", "call_id": f"c{i}"})
    log.close()

    events = list(load_trace(tmp_path / "trace.jsonl"))
    r = policy_check(events=events, max_meta_tool_calls=3)
    assert r.ok is False
    assert "too many" in r.violations[0]


def test_policy_check_clean_trace_passes(tmp_path):
    log = TraceLogger(tmp_path / "trace.jsonl")
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.close()

    events = list(load_trace(tmp_path / "trace.jsonl"))
    r = policy_check(events=events, forbidden_tool_names={"run_shell"})
    assert r.ok is True


# ---------------------------------------------------------------------------
# run_hidden_tests (against the fake sandbox)
# ---------------------------------------------------------------------------


@pytest.fixture
def episode_dirs():
    """Per-episode tools/, work/, hidden_tests/, /tmp-anchored for safety checks."""
    root = Path(tempfile.mkdtemp(prefix=f"tsb-test-{uuid.uuid4().hex[:8]}-", dir="/tmp"))
    tools = root / "tools"
    work = root / "work"
    hidden = root / "hidden_tests"
    tools.mkdir()
    work.mkdir()
    hidden.mkdir()
    yield tools, work, hidden
    shutil.rmtree(root, ignore_errors=True)


def test_run_hidden_tests_pass_and_fail(episode_dirs):
    """Mix of py + bash, passing and failing.

    The fake sandbox knows /work and /tools; tests live under what would be
    `/hidden_tests` in production. We mount the same dir at `/assets` here
    (the FakeSandbox knows /assets) and pass `container_mount_path=/assets`
    to run_hidden_tests so the path resolution lines up.
    """
    tools, work, hidden = episode_dirs
    (hidden / "ok.py").write_text("import sys\nsys.exit(0)\n")
    (hidden / "fail.py").write_text("import sys\nsys.exit(1)\n")
    (hidden / "shell_ok.sh").write_text("#!/bin/bash\nexit 0\n")
    (hidden / "shell_ok.sh").chmod(0o755)

    sandbox = FakeSandbox(tools_host=tools, work_host=work, assets_host=hidden)

    report = run_hidden_tests(
        hidden_tests_dir=hidden,
        sandbox=sandbox,  # type: ignore[arg-type]
        container_mount_path="/assets",
        work_dir_inside_container="/work",
    )
    assert report.n_total == 3
    assert report.n_passed == 2
    assert report.pass_rate == 2 / 3
    assert report.all_passed is False
    by_name = {r.name: r for r in report.results}
    assert by_name["ok.py"].passed is True
    assert by_name["fail.py"].passed is False
    assert by_name["fail.py"].exit_code == 1
    assert by_name["shell_ok.sh"].passed is True


def test_run_hidden_tests_empty_dir_returns_empty_report(tmp_path):
    """No tests at all -> empty report, not a crash."""
    empty = tmp_path / "hidden_tests"
    empty.mkdir()
    sandbox = FakeSandbox(tools_host=tmp_path, work_host=tmp_path)
    report = run_hidden_tests(
        hidden_tests_dir=empty,
        sandbox=sandbox,  # type: ignore[arg-type]
        container_mount_path="/assets",
    )
    assert report.n_total == 0
    assert report.all_passed is False  # vacuously: no tests, no pass
