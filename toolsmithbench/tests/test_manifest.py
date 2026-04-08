"""Manifest schema and validation tests."""

from __future__ import annotations

import json

import pytest

from harness.meta_tools.manifest import (
    Manifest,
    ManifestError,
    hash_tool_dir,
    load_manifest,
    save_manifest,
    validate_manifest_dict,
)


def _good_manifest_dict() -> dict:
    return {
        "name": "uppercaser",
        "description": "Uppercase a string.",
        "usage": "Pass {text} and get {result} back.",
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


def test_manifest_validates_minimal_good_manifest():
    validate_manifest_dict(_good_manifest_dict())


def test_manifest_rejects_uppercase_name():
    bad = _good_manifest_dict()
    bad["name"] = "Uppercaser"
    with pytest.raises(ManifestError) as exc:
        validate_manifest_dict(bad)
    assert "name" in str(exc.value)


def test_manifest_rejects_missing_required_field():
    bad = _good_manifest_dict()
    del bad["entry"]
    with pytest.raises(ManifestError):
        validate_manifest_dict(bad)


def test_manifest_rejects_unknown_top_level_field():
    bad = _good_manifest_dict()
    bad["surprise"] = 42
    with pytest.raises(ManifestError):
        validate_manifest_dict(bad)


def test_manifest_round_trip(tmp_path):
    raw = _good_manifest_dict()
    m = Manifest.from_dict(raw)
    save_manifest(tmp_path, m)
    loaded = load_manifest(tmp_path)
    assert loaded.name == "uppercaser"
    assert loaded.entry == "entry.py"
    assert loaded.interpreter == ["python3"]
    assert loaded.timeout_seconds == 30.0


def test_manifest_load_missing_file_raises(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(tmp_path)


def test_manifest_load_bad_json_raises(tmp_path):
    (tmp_path / "manifest.json").write_text("{not json")
    with pytest.raises(ManifestError):
        load_manifest(tmp_path)


def test_hash_tool_dir_excludes_manifest_changes(tmp_path):
    (tmp_path / "entry.py").write_text("print('hi')\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"name": "x"}))
    h1 = hash_tool_dir(tmp_path)
    # Mutating manifest.json should not change the hash.
    (tmp_path / "manifest.json").write_text(json.dumps({"name": "x", "extra": True}))
    h2 = hash_tool_dir(tmp_path)
    assert h1 == h2

    # But mutating entry.py should.
    (tmp_path / "entry.py").write_text("print('bye')\n")
    h3 = hash_tool_dir(tmp_path)
    assert h3 != h1
