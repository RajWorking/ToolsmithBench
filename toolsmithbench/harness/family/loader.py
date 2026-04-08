"""External task family loader.

Reads a directory matching the family-layout convention and returns a
populated `TaskFamily`. Dynamically imports the family's `verifier.py` and
locates a `harness.verification.Verifier` subclass inside it.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

from harness.family.types import FamilyMetadata, Task, TaskConfig, TaskFamily
from harness.verification import Verifier


class FamilyLoadError(RuntimeError):
    """Raised when a family directory cannot be loaded."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_family(family_root: Path) -> TaskFamily:
    """Load and validate a task family directory."""
    family_root = Path(family_root).resolve()
    if not family_root.is_dir():
        raise FamilyLoadError(f"family root is not a directory: {family_root}")

    metadata = load_family_metadata(family_root)
    tasks = list_tasks(family_root, family_name=metadata.name)
    if not tasks:
        raise FamilyLoadError(
            f"family {metadata.name!r} at {family_root} has no tasks "
            f"(expected tasks/<name>/instruction.md or episodes/<name>/instruction.md)"
        )

    injections_dir = family_root / "injections"
    if not injections_dir.is_dir():
        injections_dir = None

    verifier_module, verifier_cls = _import_family_verifier(family_root)

    order = parse_order(family_root / "order.md")
    return TaskFamily(
        root=family_root,
        metadata=metadata,
        tasks=tasks,
        injections_dir=injections_dir,
        verifier_module=verifier_module,
        verifier_cls=verifier_cls,
        order=order,
    )


def load_family_metadata(family_root: Path) -> FamilyMetadata:
    """Read family.yaml. Required fields: name. Everything else has defaults."""
    yaml_path = family_root / "family.yaml"
    if not yaml_path.exists():
        raise FamilyLoadError(f"missing family.yaml in {family_root}")
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise FamilyLoadError(f"invalid family.yaml: {e}") from e
    if not isinstance(raw, dict):
        raise FamilyLoadError("family.yaml top-level must be a mapping")
    name = raw.get("name")
    if not name or not isinstance(name, str):
        raise FamilyLoadError("family.yaml: 'name' is required and must be a string")

    known = {
        "name", "version", "description", "summary_for_agent",
        "default_max_steps", "default_max_tokens", "builtin_allowlist",
    }
    extra = {k: v for k, v in raw.items() if k not in known}

    builtin_allowlist = raw.get("builtin_allowlist")
    if builtin_allowlist is not None:
        if not isinstance(builtin_allowlist, list) or not all(
            isinstance(name, str) and name for name in builtin_allowlist
        ):
            raise FamilyLoadError(
                "family.yaml: 'builtin_allowlist' must be a list of non-empty strings"
            )

    return FamilyMetadata(
        name=name,
        version=str(raw.get("version", "0.1.0")),
        description=str(raw.get("description", "")),
        summary_for_agent=str(raw.get("summary_for_agent", "")),
        default_max_steps=int(raw.get("default_max_steps", 30)),
        default_max_tokens=(
            int(raw["default_max_tokens"])
            if raw.get("default_max_tokens") is not None
            else None
        ),
        builtin_allowlist=list(builtin_allowlist) if builtin_allowlist is not None else None,
        extra=extra,
    )


def list_tasks(family_root: Path, *, family_name: str) -> list[Task]:
    """Discover tasks (or episodes) by walking the family tree.

    A task is *any* directory under `tasks/` or `episodes/` that contains
    `instruction.md`. The discovered list is sorted by directory name so
    sequence families with NN-prefixed names come out in order.
    """
    candidates: list[Path] = []
    for sub in ("tasks", "episodes"):
        d = family_root / sub
        if not d.is_dir():
            continue
        for child in sorted(d.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith((".", "_")):
                continue
            if (child / "instruction.md").exists():
                candidates.append(child)

    tasks: list[Task] = []
    for task_dir in candidates:
        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
        assets = task_dir / "assets" if (task_dir / "assets").is_dir() else None
        hidden = task_dir / "hidden_tests" if (task_dir / "hidden_tests").is_dir() else None
        oracle = task_dir / "oracle" if (task_dir / "oracle").is_dir() else None
        seq_idx = _parse_sequence_index(task_dir.name)
        config = _load_task_config(task_dir / "task.yaml")
        tasks.append(
            Task(
                name=task_dir.name,
                root=task_dir,
                instruction=instruction,
                assets_dir=assets,
                hidden_tests_dir=hidden,
                oracle_dir=oracle,
                family_name=family_name,
                sequence_index=seq_idx,
                config=config,
            )
        )
    return tasks


def _load_task_config(task_yaml_path: Path) -> TaskConfig:
    """Read `<task>/task.yaml` if present, returning a populated TaskConfig.

    All fields are optional; missing fields fall back to TaskConfig defaults
    (which in turn fall back to family-level defaults at runtime). Unknown
    fields are preserved in `extra` so future schema additions don't break
    existing families.
    """
    if not task_yaml_path.exists():
        return TaskConfig()
    try:
        raw = yaml.safe_load(task_yaml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise FamilyLoadError(f"invalid task.yaml at {task_yaml_path}: {e}") from e
    if not isinstance(raw, dict):
        raise FamilyLoadError(f"task.yaml at {task_yaml_path}: top-level must be a mapping")

    known = {
        "summary", "max_steps", "max_tokens_per_call",
        "total_token_budget", "total_cost_budget_usd",
        "gold_op", "tags", "allowed_tools",
    }
    extra = {k: v for k, v in raw.items() if k not in known}

    def _opt_int(name: str) -> int | None:
        v = raw.get(name)
        return int(v) if v is not None else None

    def _opt_float(name: str) -> float | None:
        v = raw.get(name)
        return float(v) if v is not None else None

    return TaskConfig(
        summary=str(raw.get("summary", "")),
        max_steps=_opt_int("max_steps"),
        max_tokens_per_call=_opt_int("max_tokens_per_call"),
        total_token_budget=_opt_int("total_token_budget"),
        total_cost_budget_usd=_opt_float("total_cost_budget_usd"),
        gold_op=str(raw.get("gold_op", "")),
        tags=list(raw.get("tags", []) or []),
        allowed_tools=list(raw.get("allowed_tools", []) or []),
        extra=extra,
    )


_LIST_ITEM_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.+)$")


def parse_order(order_md_path: Path) -> list[str] | None:
    """Parse order.md into a list of task names.

    Only lines that begin with a markdown list marker (`-`, `*`, `+`,
    `1.`, `2)`) are interpreted as task references. Everything else —
    headings, prose, blank lines — is ignored. The task name is the first
    whitespace-separated token after the marker, with surrounding
    backticks stripped.

    Returns None if the file does not exist.
    """
    if not order_md_path.exists():
        return None
    out: list[str] = []
    for line in order_md_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        m = _LIST_ITEM_RE.match(stripped)
        if not m:
            continue
        token = m.group(1).split()[0].strip("`")
        if token:
            out.append(token)
    return out


# ---------------------------------------------------------------------------
# Verifier import
# ---------------------------------------------------------------------------


def _import_family_verifier(family_root: Path) -> tuple[Any, type[Verifier]]:
    verifier_path = family_root / "verifier.py"
    if not verifier_path.exists():
        raise FamilyLoadError(f"missing verifier.py in {family_root}")

    # Make the family's own directory importable so verifier.py can pull
    # in helpers from sibling files inside the family (e.g.
    # `from helpers.parsers import parse_csv` where `helpers/` lives next
    # to verifier.py). Shared verifier *patterns* (BaseSequenceVerifier,
    # cross_episode_reuse, etc.) live in the harness package itself
    # (`from harness.verification import BaseSequenceVerifier`) and do not
    # need any sys.path tricks. We do not remove this entry after loading
    # because the family verifier may import lazily later (e.g. inside
    # its `score` method).
    family_dir = str(family_root)
    if family_dir not in sys.path:
        sys.path.insert(0, family_dir)

    # Use a unique module name so loading two different family verifiers in
    # the same process never collides.
    mod_name = f"_tsb_family_verifier_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(mod_name, verifier_path)
    if spec is None or spec.loader is None:
        raise FamilyLoadError(f"cannot import {verifier_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        raise FamilyLoadError(
            f"verifier.py failed to import: {e}"
        ) from e

    cls = _find_verifier_subclass(module)
    if cls is None:
        raise FamilyLoadError(
            f"verifier.py in {family_root} does not define a Verifier subclass"
        )
    return module, cls


def _find_verifier_subclass(module: Any) -> type[Verifier] | None:
    """Find the (single) Verifier subclass declared in the family module."""
    candidates: list[type[Verifier]] = []
    for _, value in inspect.getmembers(module, inspect.isclass):
        if value is Verifier:
            continue
        if issubclass(value, Verifier) and value.__module__ == module.__name__:
            candidates.append(value)
    if not candidates:
        return None
    if len(candidates) > 1:
        # Multiple subclasses defined: pick one whose class name doesn't
        # start with `_` (private). Otherwise, take the first.
        public = [c for c in candidates if not c.__name__.startswith("_")]
        return public[0] if public else candidates[0]
    return candidates[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_sequence_index(dirname: str) -> int | None:
    """Pull the leading integer from a directory like '02_join_repair'."""
    head = dirname.split("_", 1)[0]
    return int(head) if head.isdigit() else None
