"""Tests for harness.meta_tools.store (filesystem CRUD on tools/)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.meta_tools.manifest import (
    Manifest,
    ManifestError,
    load_manifest,
)
from harness.meta_tools.store import (
    bump_reuse,
    delete_tool,
    list_tools,
    read_tool,
    seed_from_dir,
    write_tool,
)


def _make_manifest(name: str = "uppercaser") -> Manifest:
    return Manifest.from_dict(
        {
            "name": name,
            "description": "Uppercase a string.",
            "usage": "Pass {text}, get {result}.",
            "entry": "entry.py",
            "interpreter": ["python3"],
            "input_schema": {
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}},
            },
            "output_schema": {
                "type": "object",
                "required": ["result"],
                "properties": {"result": {"type": "string"}},
            },
        }
    )


def test_write_tool_persists_files_and_stamps_provenance(tmp_path: Path):
    m = _make_manifest()
    stored = write_tool(
        tmp_path,
        manifest=m,
        files={"entry.py": "print('hi')\n"},
        source="authored",
        family="hidden_failure",
        task="silent_csv",
        episode="ep01",
    )
    assert stored.dir.is_dir()
    assert (stored.dir / "entry.py").read_text() == "print('hi')\n"

    on_disk = load_manifest(stored.dir)
    assert on_disk.provenance is not None
    assert on_disk.provenance.source == "authored"
    assert on_disk.provenance.family == "hidden_failure"
    assert on_disk.provenance.task == "silent_csv"
    assert on_disk.provenance.episode == "ep01"
    assert on_disk.provenance.reuse_count == 0
    assert on_disk.provenance.content_hash  # non-empty


def test_write_tool_refuses_collision_without_overwrite(tmp_path: Path):
    m = _make_manifest()
    write_tool(tmp_path, manifest=m, files={"entry.py": "x"}, source="injected")
    with pytest.raises(ManifestError):
        write_tool(tmp_path, manifest=m, files={"entry.py": "y"}, source="injected")


def test_write_tool_overwrite_records_repair_lineage(tmp_path: Path):
    m = _make_manifest()
    first = write_tool(tmp_path, manifest=m, files={"entry.py": "old"}, source="injected")
    first_hash = first.manifest.provenance.content_hash  # type: ignore[union-attr]

    second = write_tool(
        tmp_path, manifest=m, files={"entry.py": "new"}, source="authored", overwrite=True
    )
    assert second.manifest.provenance is not None
    assert second.manifest.provenance.repaired_from_hash == first_hash
    assert second.manifest.provenance.content_hash != first_hash


def test_write_tool_rejects_reserved_name(tmp_path: Path):
    bad = _make_manifest(name="call_tool")
    with pytest.raises(ManifestError):
        write_tool(tmp_path, manifest=bad, files={"entry.py": "x"}, source="authored")


def test_write_tool_rejects_path_traversal(tmp_path: Path):
    m = _make_manifest()
    with pytest.raises(ManifestError):
        write_tool(
            tmp_path,
            manifest=m,
            files={"../escape.py": "boom", "entry.py": "ok"},
            source="authored",
        )


def test_write_tool_requires_entry_among_files(tmp_path: Path):
    m = _make_manifest()
    with pytest.raises(ManifestError):
        write_tool(tmp_path, manifest=m, files={"helper.py": "x"}, source="authored")
    # And no half-written tool dir is left behind.
    assert not (tmp_path / m.name).exists()


def test_list_tools_skips_dirs_without_manifest(tmp_path: Path):
    write_tool(tmp_path, manifest=_make_manifest("a"), files={"entry.py": "x"}, source="builtin")
    (tmp_path / "loose_dir").mkdir()
    (tmp_path / "loose_dir" / "random").write_text("noise")
    out = list_tools(tmp_path)
    assert [t.name for t in out] == ["a"]


def test_bump_reuse_increments_and_persists(tmp_path: Path):
    write_tool(tmp_path, manifest=_make_manifest(), files={"entry.py": "x"}, source="injected")
    s = read_tool(tmp_path, "uppercaser")
    bump_reuse(s)
    bump_reuse(s)
    s2 = read_tool(tmp_path, "uppercaser")
    assert s2.manifest.provenance.reuse_count == 2  # type: ignore[union-attr]
    assert s2.manifest.provenance.last_used_at is not None  # type: ignore[union-attr]


def test_delete_tool_removes_dir(tmp_path: Path):
    write_tool(tmp_path, manifest=_make_manifest(), files={"entry.py": "x"}, source="injected")
    delete_tool(tmp_path, "uppercaser")
    assert not (tmp_path / "uppercaser").exists()


def test_seed_from_dir_copies_all_builtins(tmp_path: Path):
    seeded = seed_from_dir(tmp_path, BUILTIN_TOOLS_DIR, source="builtin")
    names = sorted(t.name for t in seeded)
    assert names == ["list_dir", "read_file", "run_python", "run_shell", "run_tests", "write_file"]
    # Each one is a real loadable manifest with the right source stamp.
    for s in seeded:
        loaded = load_manifest(s.dir)
        assert loaded.provenance is not None
        assert loaded.provenance.source == "builtin"
        assert (s.dir / loaded.entry).exists()


def test_seed_from_dir_can_filter_to_named_tools(tmp_path: Path):
    seeded = seed_from_dir(
        tmp_path,
        BUILTIN_TOOLS_DIR,
        source="builtin",
        names=["read_file", "write_file"],
    )
    assert sorted(t.name for t in seeded) == ["read_file", "write_file"]
