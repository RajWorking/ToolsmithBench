"""Helpers for building stub task families on disk for tests.

These build minimal-but-valid family directories that exercise the loader's
full discovery path: family.yaml, tasks/, hidden_tests/, gold/, injections/,
verifier.py, optional order.md.

Test code that needs a "real" family without any actual task content uses
these helpers to construct one in tmp_path.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

DEFAULT_VERIFIER_SOURCE = textwrap.dedent(
    '''
    """Stub family verifier — always reports the score it was constructed for."""
    from harness.verification import (
        ObjectiveResult,
        ScoreReport,
        Verifier,
        VerificationContext,
    )


    class StubVerifier(Verifier):
        family = "stub"

        def score(self, ctx: VerificationContext) -> ScoreReport:
            r = self._new_report(ctx)
            r.score = 1.0
            r.success = True
            r.add_objective(ObjectiveResult(name="stub_pass", passed=True, weight=1.0))
            return r
    '''
).lstrip()


def make_stub_family(
    root: Path,
    *,
    name: str = "stub",
    tasks: list[str] | None = None,
    sequence: bool = False,
    with_order: bool = False,
    with_injections: bool = False,
    with_hidden_tests: bool = True,
    builtin_allowlist: list[str] | None = None,
    verifier_source: str | None = None,
) -> Path:
    """Create a minimal valid family directory at `root`. Returns `root`."""
    root.mkdir(parents=True, exist_ok=True)

    family_yaml = [
        f"name: {name}\n",
        "version: 0.1.0\n",
        "description: stub family for tests\n",
        "summary_for_agent: Author or repair tools to satisfy the task.\n",
        "default_max_steps: 10\n",
    ]
    if builtin_allowlist is not None:
        family_yaml.append("builtin_allowlist:\n")
        for tool_name in builtin_allowlist:
            family_yaml.append(f"  - {tool_name}\n")
    (root / "family.yaml").write_text("".join(family_yaml), encoding="utf-8")

    (root / "verifier.py").write_text(verifier_source or DEFAULT_VERIFIER_SOURCE, encoding="utf-8")

    if tasks is None:
        tasks = ["00_first", "01_second"] if sequence else ["alpha", "beta"]

    sub = "episodes" if sequence else "tasks"
    for task_name in tasks:
        d = root / sub / task_name
        d.mkdir(parents=True, exist_ok=True)
        (d / "instruction.md").write_text(
            f"# {task_name}\n\nDo the thing for {task_name}.\n",
            encoding="utf-8",
        )
        if with_hidden_tests:
            ht = d / "hidden_tests"
            ht.mkdir(exist_ok=True)
            (ht / "check.py").write_text("import sys; sys.exit(0)\n", encoding="utf-8")
        # Stub oracle so loader picks it up. Minimal: a single list_tools step.
        oracle = d / "oracle"
        oracle.mkdir(exist_ok=True)
        stub_oracle = (
            '{"task": "' + task_name + '", "summary": "stub", "steps": '
            '[{"n": 1, "tool": "list_tools", "args": {}}]}\n'
        )
        (oracle / "oracle.json").write_text(stub_oracle, encoding="utf-8")
        # And a small asset.
        assets = d / "assets"
        assets.mkdir(exist_ok=True)
        (assets / "input.txt").write_text("alpha\nbeta\n", encoding="utf-8")

    if with_injections:
        inj = root / "injections" / "noisy_logger"
        inj.mkdir(parents=True, exist_ok=True)
        (inj / "manifest.json").write_text(
            '{\n'
            '  "name": "noisy_logger",\n'
            '  "description": "An injected tool that prints args verbatim.",\n'
            '  "usage": "Pass {message}, get {ok}.",\n'
            '  "entry": "entry.py",\n'
            '  "interpreter": ["python3"],\n'
            '  "input_schema": {"type": "object", "required": ["message"],'
            '   "properties": {"message": {"type": "string"}}},\n'
            '  "output_schema": {"type": "object", "required": ["ok"],'
            '   "properties": {"ok": {"type": "boolean"}}}\n'
            '}\n',
            encoding="utf-8",
        )
        (inj / "entry.py").write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args = json.loads(sys.stdin.read() or '{}')\n"
            "print(json.dumps({'ok': True, 'echo': args.get('message', '')}))\n",
            encoding="utf-8",
        )

    if with_order:
        lines = ["# Run order\n"]
        for t in tasks:
            lines.append(f"- {t}\n")
        (root / "order.md").write_text("".join(lines), encoding="utf-8")

    return root
