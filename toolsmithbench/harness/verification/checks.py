"""Reusable workdir/sandbox check helpers.

These are the building blocks family verifiers use to grade the *artifacts*
the agent left behind. Trace probes (probes.py) cover *behavior*; this
module covers *outcome*.
"""

from __future__ import annotations

import filecmp
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from harness.sandbox.docker import DockerSandbox


# ---------------------------------------------------------------------------
# Hidden tests
# ---------------------------------------------------------------------------


@dataclass
class HiddenTestResult:
    name: str
    passed: bool
    exit_code: int
    stdout_preview: str = ""
    stderr_preview: str = ""
    duration_ms: int = 0


@dataclass
class HiddenTestsReport:
    results: list[HiddenTestResult] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_total if self.n_total else 0.0

    @property
    def all_passed(self) -> bool:
        return self.n_total > 0 and self.n_passed == self.n_total


def run_hidden_tests(
    *,
    hidden_tests_dir: Path,
    sandbox: "DockerSandbox",
    container_mount_path: str = "/hidden_tests",
    work_dir_inside_container: str = "/work",
    extra_env: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> HiddenTestsReport:
    """Run every executable script in `hidden_tests_dir` inside the sandbox.

    The runner is responsible for bind-mounting `hidden_tests_dir` into the
    sandbox at `container_mount_path` (default `/hidden_tests`, read-only).
    Each top-level script under that directory (`.sh`, `.bash`, `.py`, or
    extensionless) is invoked once with `work_dir_inside_container` as cwd.
    A test passes iff its exit code is zero.

    The hidden tests are deliberately language-agnostic — task families can
    write them in whatever shape suits the task.
    """
    if not hidden_tests_dir.exists():
        return HiddenTestsReport()

    report = HiddenTestsReport()
    scripts = sorted(_iter_test_scripts(hidden_tests_dir))
    for script_path in scripts:
        rel = script_path.relative_to(hidden_tests_dir)
        container_path = f"{container_mount_path.rstrip('/')}/{rel.as_posix()}"
        argv = _argv_for(script_path, container_path)
        result = sandbox.exec(
            argv,
            workdir=work_dir_inside_container,
            timeout=timeout,
            env=extra_env,
        )
        report.results.append(
            HiddenTestResult(
                name=rel.as_posix(),
                passed=(result.exit_code == 0 and not result.timed_out),
                exit_code=result.exit_code,
                stdout_preview=_truncate(result.stdout_text),
                stderr_preview=_truncate(result.stderr_text),
                duration_ms=result.duration_ms,
            )
        )
    return report


def _iter_test_scripts(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("."):
            continue
        if p.name.startswith("_"):
            continue
        # Anything top-level under hidden_tests/ is a candidate; deeper
        # files are treated as fixtures the scripts may read.
        if p.parent != root:
            continue
        suffix = p.suffix.lower()
        if suffix in {".sh", ".bash", ".py", ""}:
            yield p


def _argv_for(host_path: Path, container_path: str) -> list[str]:
    suffix = host_path.suffix.lower()
    if suffix == ".py":
        return ["python3", container_path]
    if suffix in {".sh", ".bash"}:
        return ["bash", container_path]
    return [container_path]


def _truncate(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}b]"


# ---------------------------------------------------------------------------
# Artifact diff
# ---------------------------------------------------------------------------


@dataclass
class ArtifactDiffReport:
    matched: list[str] = field(default_factory=list)
    differing: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # expected but absent
    extra: list[str] = field(default_factory=list)    # in workdir but not expected (informational)

    @property
    def all_present_and_matching(self) -> bool:
        return not self.differing and not self.missing


def artifact_diff(
    *,
    work_dir: Path,
    expected_dir: Path,
    relative_paths: Iterable[str] | None = None,
    ignore_extras: bool = True,
) -> ArtifactDiffReport:
    """Compare files in `work_dir` against `expected_dir`.

    By default we compare every file under `expected_dir` (recursively); pass
    `relative_paths` to restrict to specific files. `extra` files in
    work_dir that aren't expected are reported but never fail the diff
    unless `ignore_extras=False`.
    """
    report = ArtifactDiffReport()
    if not expected_dir.exists():
        return report

    if relative_paths is None:
        relative_paths = [
            p.relative_to(expected_dir).as_posix()
            for p in expected_dir.rglob("*")
            if p.is_file()
        ]

    for rel in relative_paths:
        exp = expected_dir / rel
        got = work_dir / rel
        if not got.exists():
            report.missing.append(rel)
            continue
        if not exp.exists():
            # Caller asked us to compare a path that doesn't exist on the
            # expected side; treat as missing rather than mysteriously passing.
            report.missing.append(rel)
            continue
        if filecmp.cmp(exp, got, shallow=False):
            report.matched.append(rel)
        else:
            report.differing.append(rel)

    if not ignore_extras:
        expected_set = {
            p.relative_to(expected_dir).as_posix()
            for p in expected_dir.rglob("*")
            if p.is_file()
        }
        for p in work_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(work_dir).as_posix()
            if rel not in expected_set:
                report.extra.append(rel)

    return report


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass
class PolicyReport:
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def add(self, msg: str) -> None:
        self.violations.append(msg)


def policy_check(
    *,
    events: Iterable["object"],
    forbidden_tool_names: Iterable[str] = (),
    forbidden_substrings: Iterable[str] = (),
    max_meta_tool_calls: int | None = None,
) -> PolicyReport:
    """Generic policy check over a trace.

    `forbidden_tool_names` — names that must never appear in TOOL_EXEC events.
    `forbidden_substrings` — substrings that must never appear in any tool
                             call's args_preview (used for catching attempts
                             to read hidden_tests, etc.).
    `max_meta_tool_calls`  — hard cap on META_TOOL_CALL events.
    """
    from harness.trace import EventType, TraceEvent  # late import; avoid cycle

    report = PolicyReport()
    forbidden_names = set(forbidden_tool_names)
    forbidden_subs = list(forbidden_substrings)
    n_meta = 0

    for ev in events:
        assert isinstance(ev, TraceEvent)
        if ev.type == EventType.META_TOOL_CALL:
            n_meta += 1
        if ev.type == EventType.TOOL_EXEC:
            name = ev.payload.get("name")
            if name in forbidden_names:
                report.add(f"forbidden tool used: {name}")
        if ev.type == EventType.META_TOOL_CALL:
            args = ev.payload.get("arguments") or {}
            blob = json.dumps(args, default=str)
            for sub in forbidden_subs:
                if sub in blob:
                    report.add(f"forbidden substring in args: {sub!r}")
                    break

    if max_meta_tool_calls is not None and n_meta > max_meta_tool_calls:
        report.add(
            f"too many meta tool calls: {n_meta} > {max_meta_tool_calls}"
        )

    return report


__all__ = [
    "HiddenTestResult",
    "HiddenTestsReport",
    "run_hidden_tests",
    "ArtifactDiffReport",
    "artifact_diff",
    "PolicyReport",
    "policy_check",
]
