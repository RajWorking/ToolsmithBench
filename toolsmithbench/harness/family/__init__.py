"""Loader for external task families.

Task families live OUTSIDE the harness package — they are passed in as a
directory path at runtime via the toolsmithbench CLI. This subpackage is
the *plumbing* that loads them; it does not contain any actual family.

A task family directory looks like:

    <family_root>/
        family.yaml          # name, version, summary_for_agent, defaults
        injections/          # tools dropped into /tools at family/episode start
            <tool_name>/
                manifest.json
                entry...
        tasks/               # OR episodes/ for sequence families
            <task_name>/
                instruction.md
                task.yaml           (optional, per-task config overrides)
                assets/             (optional)
                hidden_tests/       (the verifier's source of truth)
                gold/oracle.json    (the ideal-agent reference solution)
        verifier.py          # exposes a Verifier subclass
        order.md             # optional; required when running with --persist-mode

The loader returns a TaskFamily dataclass; the episode driver consumes it.
"""

from harness.family.conform import (
    ConformityIssue,
    ConformityReport,
    check_family_conformity,
    render_report,
)
from harness.family.loader import (
    FamilyLoadError,
    list_tasks,
    load_family,
    load_family_metadata,
    parse_order,
)
from harness.family.types import FamilyMetadata, Task, TaskConfig, TaskFamily

__all__ = [
    "FamilyMetadata",
    "Task",
    "TaskConfig",
    "TaskFamily",
    "FamilyLoadError",
    "list_tasks",
    "load_family",
    "load_family_metadata",
    "parse_order",
    "ConformityIssue",
    "ConformityReport",
    "check_family_conformity",
    "render_report",
]
