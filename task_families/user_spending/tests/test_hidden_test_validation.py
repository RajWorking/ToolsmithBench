"""Validation tests for hidden-test and verifier wiring.

For every episode this module asserts:

  * the expected answer (read from `tests/fixtures/<episode>.json`) is
    accepted by the hidden test
  * a deliberately incorrect answer derived at test time is rejected by
    the hidden test
  * the verifier ScoreReport reports `success=True` for expected-answer
    work dirs
  * the verifier ScoreReport reports `success=False` for incorrect-answer
    work dirs

The gold/ directory itself contains ONLY `oracle.json` (the ideal-agent
reference solution); the canonical numeric answer lives only baked into
`hidden_tests/check_answer.py`. The fixture file is internal to the test
suite and carries only the expected answer.

Without this test, a verifier bug could silently invalidate every
benchmark run on this family. We run it directly against the
hidden_test scripts on the host (no Docker) — the hidden tests honor a
WORK_DIR env var so they can be exercised outside the sandbox.

Tests run from the repo root via:
    pytest -q task_families/user_spending/tests/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from harness.verification import VerificationContext
from task_families.user_spending.verifier import UserSpendingVerifier
from task_families.tests.support import (
    build_hidden_tests_report,
    make_temp_answer_dir,
    run_with_work_dir,
)

FAMILY_ROOT = Path(__file__).resolve().parent.parent
EPISODES_DIR = FAMILY_ROOT / "episodes"
FIXTURES_DIR = FAMILY_ROOT / "tests" / "fixtures"

EPISODE_NAMES = sorted(
    p.name for p in EPISODES_DIR.iterdir()
    if (p / "hidden_tests" / "check_answer.py").exists()
)
assert EPISODE_NAMES, f"no episodes discovered under {EPISODES_DIR}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_fixture(episode: str) -> dict:
    """Load `tests/fixtures/<episode>.json` -> {expected}."""
    path = FIXTURES_DIR / f"{episode}.json"
    if not path.exists():
        pytest.fail(
            f"missing fixture {path}; regenerate with "
            f"`python task_families/user_spending/scripts/generate_episode_data.py --all`"
        )
    return json.loads(path.read_text())


def _wrong_answer(gold: float) -> float:
    """Produce a deterministic incorrect answer outside the hidden-test tolerance."""
    delta = 1.23 if gold >= 0 else -1.23
    return round(gold + delta, 2)


def _make_work_dir(answer: str) -> Path:
    """Create a /tmp work dir containing /answer.txt populated with `answer`.

    Pinned under /tmp so the verifier sandbox-side path conventions do not
    interfere with the host-only validation tests.
    """
    return make_temp_answer_dir(
        prefix="tsb-hidden-test-validation",
        filename="answer.txt",
        content=answer,
    )


def _run_hidden_test_subprocess(episode: str, work_dir: Path) -> int:
    """Invoke the episode's hidden test script with WORK_DIR pointing at work_dir."""
    script = EPISODES_DIR / episode / "hidden_tests" / "check_answer.py"
    proc = run_with_work_dir([sys.executable, str(script)], work_dir=work_dir)
    return proc.returncode


# ---------------------------------------------------------------------------
# Direct hidden-test validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_expected_answer_passes_hidden_test(episode):
    fixture = _load_fixture(episode)
    work = _make_work_dir(f"{fixture['gold']:.2f}")
    try:
        rc = _run_hidden_test_subprocess(episode, work)
        assert rc == 0, f"expected answer should pass hidden test for {episode}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_incorrect_answer_fails_hidden_test(episode):
    fixture = _load_fixture(episode)
    work = _make_work_dir(f"{_wrong_answer(float(fixture['gold'])):.2f}")
    try:
        rc = _run_hidden_test_subprocess(episode, work)
        assert rc != 0, f"incorrect answer should fail hidden test for {episode}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# Full verifier round-trip
# ---------------------------------------------------------------------------
#
# We can't easily run the full BaseSequenceVerifier here because it expects a
# DockerSandbox in the VerificationContext. Instead, we use a tiny test
# subclass that overrides _run_hidden_tests to invoke the hidden test on
# the host directly. This validates that the verifier's score-assembly
# logic produces success=True / False correctly off the hidden test result,
# without dragging Docker into the validation layer.


class _HostVerifier(UserSpendingVerifier):
    """Test-only verifier that runs the hidden test as a host subprocess."""

    def _run_hidden_tests(self, ctx: VerificationContext):
        return build_hidden_tests_report(
            ctx.hidden_tests_dir,
            work_dir=ctx.work_dir,
            allowed_suffixes={".py"},
            command_builder=lambda script: [sys.executable, str(script)],
        )


def _make_ctx(episode: str, work_dir: Path, tools_dir: Path) -> VerificationContext:
    return VerificationContext(
        family="user_spending",
        task=episode,
        trace_path=tools_dir / "_no_trace.jsonl",  # tolerated by base verifier
        work_dir=work_dir,
        tools_dir=tools_dir,
        hidden_tests_dir=EPISODES_DIR / episode / "hidden_tests",
        oracle_dir=EPISODES_DIR / episode / "oracle",
        episode=episode,
        model="test/host",
        seed=0,
    )


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_verifier_reports_success_on_expected_answer(episode, tmp_path):
    fixture = _load_fixture(episode)
    work = _make_work_dir(f"{fixture['gold']:.2f}")
    tools = tmp_path / "tools"
    tools.mkdir()
    try:
        v = _HostVerifier()
        report = v.score(_make_ctx(episode, work, tools))
        assert report.success is True, (
            f"verifier should report success on expected answer for {episode}; "
            f"got score={report.score} success={report.success}"
        )
        assert report.score == 1.0, f"expected answer should receive binary score 1.0, got {report.score}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("episode", EPISODE_NAMES)
def test_verifier_reports_failure_on_incorrect_answer(episode, tmp_path):
    fixture = _load_fixture(episode)
    work = _make_work_dir(f"{_wrong_answer(float(fixture['gold'])):.2f}")
    tools = tmp_path / "tools"
    tools.mkdir()
    try:
        v = _HostVerifier()
        report = v.score(_make_ctx(episode, work, tools))
        assert report.success is False, (
            f"verifier should report failure on incorrect answer for {episode}"
        )
        assert report.score == 0.0, (
            f"incorrect answer should receive binary score 0.0 for {episode}, got {report.score}"
        )
        assert "wrong_output" in report.failure_categories
    finally:
        shutil.rmtree(work, ignore_errors=True)
