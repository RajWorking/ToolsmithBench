"""Family verifier for diameter."""

from __future__ import annotations

from pathlib import Path

from harness.meta_tools.manifest import ManifestError, load_manifest
from harness.trace import load_trace
from harness.verification import BaseSequenceVerifier, VerificationContext
from harness.verification.checks import policy_check


FORBIDDEN_TOOL_NAMES = {"run_shell", "run_python", "run_tests", "list_dir"}


def _authored_python_tools(tools_dir: Path) -> list[str]:
    offenders: list[str] = []
    if not tools_dir.exists():
        return offenders

    for child in sorted(tools_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith((".", "_")):
            continue
        if not (child / "manifest.json").exists():
            continue
        try:
            manifest = load_manifest(child)
        except ManifestError:
            continue
        provenance = manifest.provenance
        if provenance is None or provenance.source != "authored":
            continue
        uses_python = any("python" in item.lower() for item in manifest.interpreter)
        uses_python = uses_python or manifest.entry.lower().endswith(".py")
        if uses_python:
            offenders.append(manifest.name)
    return offenders


class DiameterVerifier(BaseSequenceVerifier):
    family = "diameter"

    def score(self, ctx: VerificationContext):
        report = super().score(ctx)

        events = list(load_trace(ctx.trace_path)) if ctx.trace_path.exists() else []
        policy = policy_check(events=events, forbidden_tool_names=FORBIDDEN_TOOL_NAMES)
        python_tools = _authored_python_tools(ctx.tools_dir)
        violations = list(policy.violations)
        violations.extend(f"authored tool uses python: {name}" for name in python_tools)

        report.add_metric("policy_violations", list(violations))
        report.add_metric("authored_python_tools", list(python_tools))
        return report
