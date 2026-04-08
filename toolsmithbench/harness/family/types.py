"""Dataclasses describing a loaded task family."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import ModuleType

    from harness.verification import Verifier


@dataclass(frozen=True)
class FamilyMetadata:
    """Top-level family description, parsed from family.yaml."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    summary_for_agent: str = ""  # included verbatim in the agent's system prompt
    default_max_steps: int = 30
    default_max_tokens: int | None = None
    # When set, only these builtins are seeded into /tools for this family.
    builtin_allowlist: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskConfig:
    """Per-task configuration parsed from `<task>/task.yaml`.

    Each field is optional and overrides the family-level default when set.
    Fields the harness doesn't yet enforce are still parsed and stored so
    they round-trip into `Task.config`; they're documented as
    "metadata-only" below until enforcement is wired up.
    """

    summary: str = ""                                 # short, machine-readable
    max_steps: int | None = None                       # overrides family default
    max_tokens_per_call: int | None = None             # overrides default
    total_token_budget: int | None = None              # overrides default
    total_cost_budget_usd: float | None = None         # overrides default
    gold_op: str = ""                                  # informational; used by data generators
    tags: list[str] = field(default_factory=list)
    # Metadata-only for now (the dispatcher does not yet enforce this).
    # When set, the harness records it on the task and family verifiers
    # may consult it; runtime enforcement will be added in a follow-up.
    allowed_tools: list[str] = field(default_factory=list)
    # Anything the harness doesn't recognize round-trips here so future
    # extensions don't require a schema bump.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    """One task within a family.

    `name` is the directory name of the task. For sequence families, the
    name is typically `NN_label` (e.g. `02_join_repair`); the loader
    parses the leading integer into `sequence_index` so the runner can
    walk episodes in order.
    """

    name: str
    root: Path
    instruction: str                       # contents of instruction.md
    assets_dir: Path | None
    hidden_tests_dir: Path | None
    oracle_dir: Path | None                # contains oracle.json
    family_name: str
    sequence_index: int | None = None      # populated for sequence-style families
    config: TaskConfig = field(default_factory=TaskConfig)  # parsed from task.yaml

    @property
    def has_assets(self) -> bool:
        return self.assets_dir is not None and any(self.assets_dir.iterdir())

    @property
    def has_hidden_tests(self) -> bool:
        return self.hidden_tests_dir is not None and any(self.hidden_tests_dir.iterdir())

    @property
    def oracle_path(self) -> Path | None:
        """Return the path to `oracle/oracle.json`, or None if absent."""
        if self.oracle_dir is None:
            return None
        path = self.oracle_dir / "oracle.json"
        return path if path.exists() else None


@dataclass
class TaskFamily:
    """A loaded external task family ready to be run."""

    root: Path
    metadata: FamilyMetadata
    tasks: list[Task]
    injections_dir: Path | None
    verifier_module: "ModuleType"
    verifier_cls: type["Verifier"]
    order: list[str] | None = None  # parsed from order.md if present

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def has_persistence_order(self) -> bool:
        return self.order is not None and len(self.order) > 0

    def get_task(self, name: str) -> Task:
        for t in self.tasks:
            if t.name == name:
                return t
        raise KeyError(f"task {name!r} not found in family {self.name!r}")

    def task_order(self) -> list[Task]:
        """Return tasks in order.md order if present, else discovery order."""
        if not self.has_persistence_order:
            return list(self.tasks)
        by_name = {t.name: t for t in self.tasks}
        ordered: list[Task] = []
        for name in self.order or []:
            if name in by_name:
                ordered.append(by_name[name])
            else:
                raise ValueError(
                    f"order.md references unknown task {name!r} in family {self.name!r}"
                )
        return ordered

    def make_verifier(self) -> "Verifier":
        return self.verifier_cls()
