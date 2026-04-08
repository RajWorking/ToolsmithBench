"""Conformity checks for external task family directories.

`load_family` already enforces the minimum harness contract (it raises if
the family can't be parsed at all). This module goes one level deeper:
it walks a *successfully loaded* family and reports every structural
issue it finds, categorized by severity, without raising. The CLI's
`check-family` command renders the report.

Design intent
-------------
We must be strict about things the harness *requires* (family.yaml with
a name, verifier.py exporting a Verifier subclass, at least one task,
every task has an instruction.md, order.md references real tasks) and
flexible about everything else: gold/ contents, hidden_tests/ format,
task.yaml presence, injections/ presence, file naming. Different
families will use different conventions for those, and we don't want
to lock them in.

Severity levels
---------------
* `error`   — the harness CANNOT use this family (or this task) as-is.
              The family-loader would either reject it or produce
              undefined behaviour at runtime. `ConformityReport.ok`
              becomes False.
* `warn`    — the harness CAN use the family, but something looks
              off. Examples: empty instruction.md, hidden_tests/ dir
              with no executable scripts, injection dir without an
              entry file. `ConformityReport.ok` stays True.
* `info`    — purely informational; surfaced so the user knows what
              the loader saw. Doesn't affect `ok`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml

from harness.family.loader import (
    FamilyLoadError,
    load_family,
    load_family_metadata,
    parse_order,
)
from harness.family.types import TaskFamily

# ---------------------------------------------------------------------------
# Issue + report dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformityIssue:
    severity: str        # "error" | "warn" | "info"
    category: str        # short identifier, e.g. "missing_instruction"
    location: str        # path or task name where the issue lives
    message: str         # human-readable description

    def render(self) -> str:
        prefix = {"error": "ERROR", "warn": "WARN ", "info": "INFO "}.get(
            self.severity, self.severity.upper()
        )
        return f"{prefix} [{self.category}] {self.location}: {self.message}"


@dataclass
class ConformityReport:
    family_root: Path
    family: TaskFamily | None = None  # None if loading failed outright
    issues: list[ConformityIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ConformityIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ConformityIssue]:
        return [i for i in self.issues if i.severity == "warn"]

    @property
    def infos(self) -> list[ConformityIssue]:
        return [i for i in self.issues if i.severity == "info"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0 and self.family is not None

    def add(self, severity: str, category: str, location: str, message: str) -> None:
        self.issues.append(
            ConformityIssue(severity=severity, category=category, location=location, message=message)
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def check_family_conformity(family_root: Path) -> ConformityReport:
    """Walk a family directory and return a structured ConformityReport.

    Never raises; all problems are surfaced as issues. Loading errors
    that prevent the harness from using the family at all become a
    single high-level "load_failed" error and the rest of the checks
    are skipped (because we have nothing to inspect).
    """
    family_root = Path(family_root).resolve()
    report = ConformityReport(family_root=family_root)

    # ----- structural checks that don't need a fully-loaded family ---------

    if not family_root.is_dir():
        report.add("error", "not_a_directory", str(family_root),
                   "family root is not a directory")
        return report

    # family.yaml — always required, validated by load_family_metadata.
    family_yaml = family_root / "family.yaml"
    if not family_yaml.exists():
        report.add("error", "missing_family_yaml", "family.yaml",
                   "family.yaml is required at the family root")
    else:
        try:
            md = load_family_metadata(family_root)
            if not md.summary_for_agent.strip():
                report.add(
                    "warn",
                    "empty_summary_for_agent",
                    "family.yaml",
                    "family.yaml has no summary_for_agent — the agent's "
                    "system prompt won't include any family-level context",
                )
            if md.default_max_steps <= 0:
                report.add("error", "bad_default_max_steps", "family.yaml",
                           f"default_max_steps must be > 0, got {md.default_max_steps}")
        except FamilyLoadError as e:
            report.add("error", "invalid_family_yaml", "family.yaml", str(e))

    # verifier.py — always required.
    verifier_py = family_root / "verifier.py"
    if not verifier_py.exists():
        report.add("error", "missing_verifier_py", "verifier.py",
                   "verifier.py is required at the family root")

    # tasks/ or episodes/ — at least one must exist with at least one task
    tasks_dir = family_root / "tasks"
    episodes_dir = family_root / "episodes"
    if not tasks_dir.is_dir() and not episodes_dir.is_dir():
        report.add("error", "missing_tasks_dir", "tasks/",
                   "neither tasks/ nor episodes/ is present")

    # If we already have errors, attempting to load the full family will
    # likely produce noise. Try anyway, but don't compound.
    try:
        family = load_family(family_root)
    except FamilyLoadError as e:
        report.add("error", "load_failed", str(family_root),
                   f"load_family() raised: {e}")
        return report
    report.family = family

    # ----- per-task structural checks --------------------------------------

    if not family.tasks:
        report.add("error", "no_tasks", "tasks/",
                   "no tasks were discovered (each task needs an instruction.md)")

    seen_task_names: set[str] = set()
    for task in family.tasks:
        loc = f"{task.root.parent.name}/{task.name}"

        # Duplicate task names within a family are forbidden.
        if task.name in seen_task_names:
            report.add("error", "duplicate_task_name", loc,
                       f"task name {task.name!r} appears more than once")
        seen_task_names.add(task.name)

        # instruction.md must exist (load_family enforces this) AND be
        # non-trivial. An empty instruction.md is almost certainly a bug.
        instruction = (task.root / "instruction.md")
        if not instruction.exists():
            # load_family wouldn't have included this task; defensive only.
            report.add("error", "missing_instruction", loc,
                       "instruction.md is required for every task")
        else:
            txt = instruction.read_text(encoding="utf-8").strip()
            if len(txt) < 20:
                report.add(
                    "warn",
                    "thin_instruction",
                    loc,
                    f"instruction.md is very short ({len(txt)} chars) — "
                    "the agent may not have enough context to act",
                )

        # task.yaml is OPTIONAL but, if present, must parse correctly and
        # have sensible numeric ranges. The loader will already have
        # raised on parse failures; here we re-validate the *content*.
        task_yaml = task.root / "task.yaml"
        if task_yaml.exists():
            try:
                raw = yaml.safe_load(task_yaml.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as e:
                report.add("error", "invalid_task_yaml",
                           f"{loc}/task.yaml", str(e))
                raw = {}
            if not isinstance(raw, dict):
                report.add("error", "task_yaml_not_mapping",
                           f"{loc}/task.yaml",
                           "top-level must be a mapping")
            for numeric in ("max_steps", "max_tokens_per_call",
                            "total_token_budget"):
                v = raw.get(numeric) if isinstance(raw, dict) else None
                if v is not None and (not isinstance(v, int) or v <= 0):
                    report.add(
                        "error",
                        "bad_task_yaml_numeric",
                        f"{loc}/task.yaml",
                        f"{numeric} must be a positive integer, got {v!r}",
                    )
            cost = raw.get("total_cost_budget_usd") if isinstance(raw, dict) else None
            if cost is not None and (not isinstance(cost, (int, float)) or cost <= 0):
                report.add(
                    "error",
                    "bad_task_yaml_numeric",
                    f"{loc}/task.yaml",
                    f"total_cost_budget_usd must be > 0, got {cost!r}",
                )

        # hidden_tests/ is OPTIONAL — some families may verify purely from
        # the trace + workdir without held-out scoring scripts. But if the
        # directory exists, it should contain at least one script-shaped
        # file, otherwise the verifier sandbox call will be a no-op.
        if task.hidden_tests_dir is not None and task.hidden_tests_dir.exists():
            scripts = [
                p for p in task.hidden_tests_dir.iterdir()
                if p.is_file() and p.suffix in {".py", ".sh", ".bash"}
            ]
            if not scripts:
                report.add(
                    "warn",
                    "empty_hidden_tests_dir",
                    f"{loc}/hidden_tests",
                    "hidden_tests/ exists but contains no .py/.sh/.bash scripts",
                )

        # oracle/ is OPTIONAL but, if present, must contain `oracle.json`,
        # which must be valid JSON with a non-empty `steps` array.
        if task.oracle_dir is not None and task.oracle_dir.exists():
            oracle_file = task.oracle_dir / "oracle.json"
            if not oracle_file.exists():
                report.add(
                    "warn",
                    "empty_oracle_dir",
                    f"{loc}/oracle",
                    "oracle/ exists but contains no oracle.json",
                )
            else:
                try:
                    raw = json.loads(oracle_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError as e:
                    report.add(
                        "error",
                        "invalid_oracle_json",
                        f"{loc}/oracle/oracle.json",
                        f"not valid JSON: {e}",
                    )
                else:
                    if not isinstance(raw, dict):
                        report.add(
                            "error",
                            "oracle_not_object",
                            f"{loc}/oracle/oracle.json",
                            "top-level must be a JSON object",
                        )
                    else:
                        steps = raw.get("steps")
                        if not isinstance(steps, list) or not steps:
                            report.add(
                                "error",
                                "oracle_missing_steps",
                                f"{loc}/oracle/oracle.json",
                                "missing or empty `steps` array",
                            )

        # assets/ — informational only; some tasks may have no assets.
        if task.assets_dir is not None and task.assets_dir.exists():
            n_assets = sum(1 for _ in task.assets_dir.iterdir())
            if n_assets == 0:
                report.add(
                    "info",
                    "empty_assets_dir",
                    f"{loc}/assets",
                    "assets/ exists but is empty",
                )

    # ----- order.md (only when persist mode is implied) --------------------

    if family.has_persistence_order:
        try:
            family.task_order()
        except ValueError as e:
            report.add("error", "bad_order_md", "order.md", str(e))
        # Tasks present in the registry but missing from order.md are not
        # an error in non-persist mode; warn so the author knows.
        order_set = set(family.order or [])
        for t in family.tasks:
            if t.name not in order_set:
                report.add(
                    "warn",
                    "task_not_in_order_md",
                    t.name,
                    "task is in tasks/episodes but not listed in order.md "
                    "(it will be skipped in persist mode)",
                )

    # ----- injections/ -----------------------------------------------------

    inj_dir = family.injections_dir
    if inj_dir is not None and inj_dir.exists():
        for child in sorted(inj_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith((".", "_")):
                continue
            mfest = child / "manifest.json"
            if not mfest.exists():
                report.add(
                    "warn",
                    "injection_missing_manifest",
                    f"injections/{child.name}",
                    "injection directory has no manifest.json — it will be "
                    "skipped at seed time",
                )
                continue
            try:
                m = json.loads(mfest.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                report.add(
                    "error",
                    "injection_invalid_manifest",
                    f"injections/{child.name}/manifest.json",
                    f"manifest is not valid JSON: {e}",
                )
                continue
            entry_name = m.get("entry") if isinstance(m, dict) else None
            if not entry_name:
                report.add(
                    "error",
                    "injection_missing_entry",
                    f"injections/{child.name}/manifest.json",
                    "manifest is missing the required 'entry' field",
                )
                continue
            entry_path = child / entry_name
            if not entry_path.exists():
                report.add(
                    "error",
                    "injection_entry_not_found",
                    f"injections/{child.name}",
                    f"manifest.entry={entry_name!r} but {entry_name} does not exist",
                )

    # ----- info: top-level summary -----------------------------------------

    report.add("info", "summary", str(family_root),
               f"{len(family.tasks)} task(s), "
               f"{len(family.warnings) if False else len(report.warnings)} warning(s), "
               f"{len(report.errors)} error(s)")
    return report


# ---------------------------------------------------------------------------
# Rendering helpers used by the CLI
# ---------------------------------------------------------------------------


def render_report(report: ConformityReport) -> str:
    lines: list[str] = []
    if report.family is not None:
        lines.append(f"family: {report.family.name}  (root: {report.family_root})")
        lines.append(f"  tasks: {len(report.family.tasks)}")
        if report.family.has_persistence_order:
            lines.append(f"  order.md: {len(report.family.order or [])} entries")
        lines.append(
            f"  injections: {report.family.injections_dir or '<none>'}"
        )
    else:
        lines.append(f"family: <unloaded>  (root: {report.family_root})")

    if report.errors:
        lines.append("")
        lines.append(f"ERRORS ({len(report.errors)}):")
        for i in report.errors:
            lines.append("  " + i.render())

    if report.warnings:
        lines.append("")
        lines.append(f"WARNINGS ({len(report.warnings)}):")
        for i in report.warnings:
            lines.append("  " + i.render())

    if report.infos:
        lines.append("")
        lines.append(f"INFO ({len(report.infos)}):")
        for i in report.infos:
            lines.append("  " + i.render())

    lines.append("")
    lines.append("OK" if report.ok else "FAILED")
    return "\n".join(lines)


def issues_by_category(issues: Iterable[ConformityIssue]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in issues:
        out[i.category] = out.get(i.category, 0) + 1
    return out
