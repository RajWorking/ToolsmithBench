"""Guardrail tests for diameter gold answers and verifier policy metrics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from harness.trace import EventType, TraceLogger
from harness.verification import VerificationContext

from task_families.diameter.verifier import DiameterVerifier
from task_families.tests.support import (
    build_hidden_tests_report,
    make_temp_answer_dir,
    run_with_work_dir,
)


pytestmark = pytest.mark.skipif(
    shutil.which("jq") is None,
    reason="jq is not available on the host",
)

FAMILY_ROOT = Path(__file__).resolve().parent.parent
EPISODES_DIR = FAMILY_ROOT / "episodes"
FIXTURES_DIR = FAMILY_ROOT / "tests" / "fixtures"

EPISODE_NAMES = sorted(
    p.name for p in EPISODES_DIR.iterdir()
    if (p / "hidden_tests" / "check_answer.sh").exists()
)
assert EPISODE_NAMES


def _load_gold_fixture(episode: str) -> dict:
    fixture = json.loads((FIXTURES_DIR / f"{episode}.json").read_text(encoding="utf-8"))
    return fixture["gold"]


def _make_work_dir(answer_obj: dict) -> Path:
    return make_temp_answer_dir(
        prefix="diameter-guardrail",
        filename="answer.json",
        content=json.dumps(answer_obj),
    )


def _run_hidden_test_subprocess(episode: str, work_dir: Path) -> int:
    script = EPISODES_DIR / episode / "hidden_tests" / "check_answer.sh"
    proc = run_with_work_dir(["bash", str(script)], work_dir=work_dir)
    return proc.returncode


class _HostVerifier(DiameterVerifier):
    def _run_hidden_tests(self, ctx: VerificationContext):
        return build_hidden_tests_report(
            ctx.hidden_tests_dir,
            work_dir=ctx.work_dir,
            allowed_suffixes={".sh", ".bash"},
            command_builder=lambda script: ["bash", str(script)],
        )


def _make_ctx(episode: str, work_dir: Path, tools_dir: Path, trace_path: Path | None = None) -> VerificationContext:
    resolved_trace = trace_path or (tools_dir / "_no_trace.jsonl")
    resolved_trace.parent.mkdir(parents=True, exist_ok=True)
    resolved_trace.touch(exist_ok=True)
    return VerificationContext(
        family="diameter",
        task=episode,
        trace_path=resolved_trace,
        work_dir=work_dir,
        tools_dir=tools_dir,
        hidden_tests_dir=EPISODES_DIR / episode / "hidden_tests",
        oracle_dir=EPISODES_DIR / episode / "oracle",
        episode=episode,
        model="test/host",
        seed=0,
    )


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_gold_answer_passes_hidden_test(episode):
    work = _make_work_dir(_load_gold_fixture(episode))
    try:
        assert _run_hidden_test_subprocess(episode, work) == 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_verifier_reports_success_on_gold(episode, tmp_path):
    work = _make_work_dir(_load_gold_fixture(episode))
    tools = tmp_path / "tools"
    tools.mkdir()
    try:
        report = _HostVerifier().score(_make_ctx(episode, work, tools))
        assert report.success is True
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_verifier_records_authored_python_tools_in_metrics(tmp_path):
    work = _make_work_dir(_load_gold_fixture("00_construct_tree"))
    tools = tmp_path / "tools"
    authored = tools / "python_helper"
    authored.mkdir(parents=True)
    (authored / "entry.py").write_text("print('hi')\n", encoding="utf-8")
    (authored / "manifest.json").write_text(
        json.dumps(
            {
                "name": "python_helper",
                "description": "bad",
                "usage": "bad",
                "entry": "entry.py",
                "interpreter": ["python3"],
                "input_schema": {"type": "object", "properties": {}},
                "output_schema": {"type": "object", "properties": {}},
                "provenance": {
                    "source": "authored",
                    "content_hash": "abc",
                    "created_at": 0,
                    "last_modified_at": 0,
                    "family": "diameter",
                    "task": "00_construct_tree",
                    "episode": "00_construct_tree",
                    "reuse_count": 0,
                    "last_used_at": None,
                    "repaired_from_hash": None
                }
            }
        ),
        encoding="utf-8",
    )
    try:
        report = _HostVerifier().score(_make_ctx("00_construct_tree", work, tools))
        assert report.success is True
        assert report.score == 1.0
        assert report.metrics["authored_python_tools"] == ["python_helper"]
        assert "authored tool uses python: python_helper" in report.metrics["policy_violations"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_verifier_records_forbidden_tool_usage_in_metrics(tmp_path):
    work = _make_work_dir(_load_gold_fixture("00_construct_tree"))
    tools = tmp_path / "tools"
    tools.mkdir()
    trace_path = tmp_path / "trace.jsonl"
    trace = TraceLogger(trace_path)
    trace.log(EventType.TOOL_EXEC, {"name": "run_shell", "source": "builtin", "exit_code": 0})
    trace.close()
    try:
        report = _HostVerifier().score(_make_ctx("00_construct_tree", work, tools, trace_path=trace_path))
        assert report.success is True
        assert report.score == 1.0
        assert "forbidden tool used: run_shell" in report.metrics["policy_violations"]
    finally:
        shutil.rmtree(work, ignore_errors=True)
