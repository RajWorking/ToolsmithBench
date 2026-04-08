"""Shared helpers for family-level hidden-test validation."""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from harness.verification import checks


def make_temp_answer_dir(*, prefix: str, filename: str, content: str) -> Path:
    """Create a temporary work directory with one answer file populated."""
    root = Path(tempfile.mkdtemp(prefix=f"{prefix}-{uuid.uuid4().hex[:8]}-", dir="/tmp"))
    (root / filename).write_text(content, encoding="utf-8")
    return root


def run_with_work_dir(argv: Sequence[str], *, work_dir: Path) -> subprocess.CompletedProcess[bytes]:
    """Run a hidden-test command with WORK_DIR pointed at the candidate output."""
    env = {**os.environ, "WORK_DIR": str(work_dir)}
    return subprocess.run(list(argv), env=env, capture_output=True)


def build_hidden_tests_report(
    hidden_tests_dir: Path | None,
    *,
    work_dir: Path,
    allowed_suffixes: Collection[str],
    command_builder: Callable[[Path], Sequence[str]],
) -> checks.HiddenTestsReport:
    """Execute hidden-test scripts on the host and return a standard report."""
    if hidden_tests_dir is None or not hidden_tests_dir.exists():
        return checks.HiddenTestsReport()

    report = checks.HiddenTestsReport()
    for script in sorted(hidden_tests_dir.iterdir()):
        if not script.is_file() or script.suffix not in allowed_suffixes:
            continue
        proc = run_with_work_dir(command_builder(script), work_dir=work_dir)
        report.results.append(
            checks.HiddenTestResult(
                name=script.name,
                passed=(proc.returncode == 0),
                exit_code=proc.returncode,
                stdout_preview=proc.stdout.decode("utf-8", "replace")[:500],
                stderr_preview=proc.stderr.decode("utf-8", "replace")[:500],
            )
        )
    return report
