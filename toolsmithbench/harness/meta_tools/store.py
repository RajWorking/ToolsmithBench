"""Filesystem-backed store for the agent-visible `tools/` directory.

Layout convention:

    <host_tools_dir>/
        <tool_name_a>/
            manifest.json
            entry              (or entry.py / entry.sh / ...)
            tests/             (optional)
            <other source files>
        <tool_name_b>/
            ...

This module owns the read/write/delete primitives. The dispatcher composes
them into call_tool / register_tool / list_tools handlers. Verifiers may
read the store directly (read-only) when scoring.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from harness.meta_tools.manifest import (
    Manifest,
    ManifestError,
    ManifestProvenance,
    hash_tool_dir,
    load_manifest,
    save_manifest,
    stamp_new_provenance,
)


_RESERVED_NAMES = {"list_tools", "call_tool", "register_tool"}


@dataclass(frozen=True)
class StoredTool:
    """A tool currently present in the host tools directory."""

    name: str
    dir: Path
    manifest: Manifest


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def list_tools(host_tools_dir: Path) -> list[StoredTool]:
    """Return every tool with a valid manifest, sorted by name."""
    if not host_tools_dir.exists():
        return []
    out: list[StoredTool] = []
    for child in sorted(host_tools_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith((".", "_")):
            continue
        if not (child / "manifest.json").exists():
            continue
        try:
            manifest = load_manifest(child)
        except ManifestError:
            # Skip malformed dirs but keep going. Real bugs surface in tests.
            continue
        out.append(StoredTool(name=manifest.name, dir=child, manifest=manifest))
    return out


def read_tool(host_tools_dir: Path, name: str) -> StoredTool:
    """Load a single tool by name. Raises KeyError if missing."""
    tool_dir = host_tools_dir / name
    if not tool_dir.is_dir():
        raise KeyError(f"no tool named {name!r} in {host_tools_dir}")
    manifest = load_manifest(tool_dir)
    return StoredTool(name=manifest.name, dir=tool_dir, manifest=manifest)


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


def write_tool(
    host_tools_dir: Path,
    *,
    manifest: Manifest,
    files: Mapping[str, str | bytes],
    source: str,
    family: str | None = None,
    task: str | None = None,
    episode: str | None = None,
    overwrite: bool = False,
) -> StoredTool:
    """Persist a tool to disk and stamp provenance.

    `files` maps relative paths inside the tool dir to file contents. The
    `entry` declared in the manifest must be one of those keys (or already
    exist on disk for the overwrite case).

    Setting `overwrite=True` allows replacing an existing tool of the same
    name; the previous content hash is recorded as `repaired_from_hash` so
    the verifier can detect repairs of injected/builtin tools.
    """
    if manifest.name in _RESERVED_NAMES:
        raise ManifestError(
            f"tool name {manifest.name!r} is reserved for the meta-tool surface"
        )

    host_tools_dir.mkdir(parents=True, exist_ok=True)
    tool_dir = host_tools_dir / manifest.name

    repaired_from_hash: str | None = None
    if tool_dir.exists():
        if not overwrite:
            raise ManifestError(
                f"tool {manifest.name!r} already exists; pass overwrite=True to replace it"
            )
        # Capture the old hash so we can record the repair lineage.
        try:
            repaired_from_hash = hash_tool_dir(tool_dir)
        except Exception:
            repaired_from_hash = None
        shutil.rmtree(tool_dir)

    tool_dir.mkdir(parents=True)

    # Write all files first.
    for rel_path, content in files.items():
        target = tool_dir / rel_path
        if not _is_safe_relpath(target, tool_dir):
            raise ManifestError(f"unsafe relative path in files: {rel_path!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            target.write_text(content, encoding="utf-8")
        else:
            target.write_bytes(content)
        # Mark the entry executable for the user, just in case.
        if rel_path == manifest.entry:
            try:
                target.chmod(0o755)
            except OSError:
                pass

    # Confirm the entry is on disk after the writes.
    entry_path = tool_dir / manifest.entry
    if not entry_path.exists():
        # Roll back so we don't leave a half-written tool.
        shutil.rmtree(tool_dir, ignore_errors=True)
        raise ManifestError(
            f"manifest.entry={manifest.entry!r} not found among submitted files"
        )

    # Stamp provenance and persist the manifest.
    content_hash = hash_tool_dir(tool_dir)
    manifest.provenance = stamp_new_provenance(
        source=source,  # type: ignore[arg-type]  -- validated by ManifestProvenance
        content_hash=content_hash,
        family=family,
        task=task,
        episode=episode,
        repaired_from_hash=repaired_from_hash,
    )
    save_manifest(tool_dir, manifest)

    return StoredTool(name=manifest.name, dir=tool_dir, manifest=manifest)


def delete_tool(host_tools_dir: Path, name: str) -> None:
    tool_dir = host_tools_dir / name
    if tool_dir.exists():
        shutil.rmtree(tool_dir)


# ---------------------------------------------------------------------------
# Mutations on existing tools
# ---------------------------------------------------------------------------


def bump_reuse(stored: StoredTool) -> None:
    """Record one successful call_tool dispatch on this tool."""
    if stored.manifest.provenance is None:
        # Should not happen for tools written by `write_tool`, but be defensive.
        stored.manifest.provenance = ManifestProvenance(
            source="injected",
            content_hash=hash_tool_dir(stored.dir),
            created_at=time.time(),
            last_modified_at=time.time(),
        )
    stored.manifest.provenance.reuse_count += 1
    stored.manifest.provenance.last_used_at = time.time()
    save_manifest(stored.dir, stored.manifest)


# ---------------------------------------------------------------------------
# Bulk seeding (used by the runner at episode start)
# ---------------------------------------------------------------------------


def seed_from_dir(
    host_tools_dir: Path,
    source_dir: Path,
    *,
    source: str,
    family: str | None = None,
    names: Iterable[str] | None = None,
    overwrite: bool = True,
) -> list[StoredTool]:
    """Copy every tool subdir from `source_dir` into `host_tools_dir`.

    Used to seed the initial state of `tools/` from `harness/builtin_tools/`
    and from a task family's `injections/` directory. Each copied tool gets
    its provenance freshly stamped with the supplied source.
    """
    if not source_dir.exists():
        return []

    allowed_names = set(names) if names is not None else None
    seeded: list[StoredTool] = []
    for child in sorted(source_dir.iterdir()):
        if not child.is_dir():
            continue
        # Skip non-tool sibling dirs (e.g. __pycache__, hidden dirs, build
        # artifacts). A directory is treated as a tool only if it has a
        # manifest.json. A *malformed* manifest is still an error.
        if child.name.startswith((".", "_")):
            continue
        if not (child / "manifest.json").exists():
            continue
        if allowed_names is not None and child.name not in allowed_names:
            continue
        try:
            manifest = load_manifest(child)
        except ManifestError as e:
            raise ManifestError(
                f"cannot seed {child}: {e}"
            ) from e

        files: dict[str, str | bytes] = {}
        for src_file in child.rglob("*"):
            if not src_file.is_file() or src_file.name == "manifest.json":
                continue
            rel = src_file.relative_to(child).as_posix()
            try:
                files[rel] = src_file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                files[rel] = src_file.read_bytes()

        # Drop any pre-existing provenance; we re-stamp on copy.
        manifest.provenance = None
        seeded.append(
            write_tool(
                host_tools_dir,
                manifest=manifest,
                files=files,
                source=source,
                family=family,
                overwrite=overwrite,
            )
        )
    return seeded


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_safe_relpath(target: Path, base: Path) -> bool:
    """Block path-traversal escapes from a writable tool dir."""
    try:
        resolved = target.resolve()
        base_resolved = base.resolve()
        return base_resolved in resolved.parents or resolved == base_resolved
    except OSError:
        return False
