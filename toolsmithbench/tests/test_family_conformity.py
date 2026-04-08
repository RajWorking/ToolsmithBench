"""Conformity tests for `check_family_conformity`.

These exercise the structural validation that runs in `toolsmithbench
check-family`. The conformity check is intentionally strict on
*required* harness contracts and lenient on *optional* family
conventions, so the tests verify both directions:

1. A clean stub family produces zero errors and at most informational
   notes.
2. Each known error category is triggered exactly when its underlying
   defect is present, and not when the family is correct in that
   dimension.
3. Optional pieces (gold/, hidden_tests/, task.yaml, injections/,
   order.md) can be missing or empty without producing errors —
   anything stricter would lock authors into one convention.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.family import check_family_conformity

from tests.stub_family import make_stub_family


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _categories(report) -> set[str]:
    return {i.category for i in report.issues}


def _errors_for(report, category: str) -> list:
    return [i for i in report.errors if i.category == category]


def _warnings_for(report, category: str) -> list:
    return [i for i in report.warnings if i.category == category]


# ---------------------------------------------------------------------------
# Happy path: a clean stub family is conformant
# ---------------------------------------------------------------------------


def test_clean_stub_family_is_conformant(tmp_path):
    root = make_stub_family(tmp_path / "stub", with_order=True, with_injections=True)
    report = check_family_conformity(root)
    assert report.ok is True
    assert report.errors == []
    # Stub instructions are short — that's a known warning.
    # We don't assert that warnings == [] because the stub deliberately uses
    # short instruction.md content; we just confirm there are no errors.


def test_minimal_family_no_optionals_is_conformant(tmp_path):
    """No injections, no order.md — still conformant."""
    root = make_stub_family(tmp_path / "stub")  # defaults: no injections, no order
    report = check_family_conformity(root)
    assert report.ok is True
    assert report.errors == []


# ---------------------------------------------------------------------------
# Required-structure errors
# ---------------------------------------------------------------------------


def test_missing_family_yaml_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "family.yaml").unlink()
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "missing_family_yaml")


def test_missing_verifier_py_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "verifier.py").unlink()
    report = check_family_conformity(root)
    assert report.ok is False
    # Either missing_verifier_py is reported directly OR load_failed is
    # reported (because load_family raises). Both flag the issue.
    assert _errors_for(report, "missing_verifier_py") or _errors_for(report, "load_failed")


def test_no_tasks_or_episodes_dir_is_error(tmp_path):
    """Family with neither tasks/ nor episodes/ → error."""
    root = tmp_path / "empty_family"
    root.mkdir()
    (root / "family.yaml").write_text("name: empty\n")
    (root / "verifier.py").write_text(
        "from harness.verification import Verifier\n"
        "class V(Verifier):\n"
        "    def score(self, ctx): return self._new_report(ctx)\n"
    )
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "missing_tasks_dir")


def test_family_root_is_a_file_not_a_directory(tmp_path):
    not_a_dir = tmp_path / "afile"
    not_a_dir.write_text("hi")
    report = check_family_conformity(not_a_dir)
    assert report.ok is False
    assert _errors_for(report, "not_a_directory")


# ---------------------------------------------------------------------------
# Per-task errors
# ---------------------------------------------------------------------------


def test_thin_instruction_md_is_warning_not_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    # The stub already has short instructions ("Do the thing for ..."), so
    # this should produce a thin_instruction warning by default.
    report = check_family_conformity(root)
    assert report.ok is True  # warning, not error
    # We don't insist on the warning firing for the stub — but if we
    # explicitly write a tiny instruction, it MUST fire.
    (root / "tasks" / "alpha" / "instruction.md").write_text("hi\n")
    report2 = check_family_conformity(root)
    assert _warnings_for(report2, "thin_instruction")


def test_invalid_task_yaml_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "tasks" / "alpha" / "task.yaml").write_text(": invalid: yaml: :::\n")
    report = check_family_conformity(root)
    assert report.ok is False
    cats = _categories(report)
    # Either the conform module's parse fails OR the loader's parse fails.
    assert "invalid_task_yaml" in cats or "load_failed" in cats


def test_bad_task_yaml_numeric_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "tasks" / "alpha" / "task.yaml").write_text(
        "max_steps: -5\n"
        "total_cost_budget_usd: 0\n"
    )
    report = check_family_conformity(root)
    assert report.ok is False
    bad = _errors_for(report, "bad_task_yaml_numeric")
    assert len(bad) >= 2
    assert any("max_steps" in i.message for i in bad)
    assert any("total_cost_budget_usd" in i.message for i in bad)


def test_well_formed_task_yaml_is_clean(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "tasks" / "alpha" / "task.yaml").write_text(
        "summary: Do alpha\n"
        "max_steps: 25\n"
        "max_tokens_per_call: 4096\n"
        "tags: [alpha, smoke]\n"
    )
    report = check_family_conformity(root)
    assert report.ok is True
    assert "bad_task_yaml_numeric" not in _categories(report)


def test_missing_task_yaml_is_fine(tmp_path):
    """task.yaml is OPTIONAL — no warning, no error if it's absent."""
    root = make_stub_family(tmp_path / "stub")
    report = check_family_conformity(root)
    cats = _categories(report)
    assert "invalid_task_yaml" not in cats
    assert "bad_task_yaml_numeric" not in cats


# ---------------------------------------------------------------------------
# hidden_tests/ and gold/ — flexible
# ---------------------------------------------------------------------------


def test_empty_hidden_tests_dir_is_warning(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    # Wipe the existing hidden test scripts to leave the dir empty.
    ht = root / "tasks" / "alpha" / "hidden_tests"
    for p in ht.iterdir():
        p.unlink()
    report = check_family_conformity(root)
    assert report.ok is True  # warning, not error
    assert _warnings_for(report, "empty_hidden_tests_dir")


def test_no_hidden_tests_dir_is_fine(tmp_path):
    """Hidden tests are optional — verifier may score from trace alone."""
    root = make_stub_family(tmp_path / "stub", with_hidden_tests=False)
    report = check_family_conformity(root)
    assert report.ok is True
    assert "empty_hidden_tests_dir" not in _categories(report)


def test_empty_oracle_dir_is_warning(tmp_path):
    """oracle/ exists but contains no oracle.json."""
    root = make_stub_family(tmp_path / "stub")
    oracle = root / "tasks" / "alpha" / "oracle"
    for p in oracle.iterdir():
        p.unlink()
    report = check_family_conformity(root)
    assert report.ok is True  # warning, not error
    assert _warnings_for(report, "empty_oracle_dir")


def test_invalid_oracle_json_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "tasks" / "alpha" / "oracle" / "oracle.json").write_text("{ not json")
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "invalid_oracle_json")


def test_oracle_missing_steps_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub")
    (root / "tasks" / "alpha" / "oracle" / "oracle.json").write_text(
        json.dumps({"task": "alpha", "summary": "no steps"})
    )
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "oracle_missing_steps")


# ---------------------------------------------------------------------------
# order.md
# ---------------------------------------------------------------------------


def test_order_md_referencing_unknown_task_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub", with_order=True)
    (root / "order.md").write_text("- alpha\n- ghost\n")
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "bad_order_md")


def test_task_missing_from_order_md_is_warning(tmp_path):
    """Tasks present on disk but absent from order.md → warning, not error."""
    root = make_stub_family(tmp_path / "stub", with_order=True)
    (root / "order.md").write_text("- alpha\n")  # drop beta
    report = check_family_conformity(root)
    assert report.ok is True
    miss = _warnings_for(report, "task_not_in_order_md")
    assert miss
    assert any(i.location == "beta" for i in miss)


# ---------------------------------------------------------------------------
# injections/
# ---------------------------------------------------------------------------


def test_injection_missing_manifest_is_warning(tmp_path):
    root = make_stub_family(tmp_path / "stub", with_injections=True)
    # Strip the manifest from the only injection.
    (root / "injections" / "noisy_logger" / "manifest.json").unlink()
    report = check_family_conformity(root)
    # Without a manifest, the injection won't load, but the harness will
    # silently skip it. We surface a warning.
    assert report.ok is True
    assert _warnings_for(report, "injection_missing_manifest")


def test_injection_invalid_manifest_json_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub", with_injections=True)
    (root / "injections" / "noisy_logger" / "manifest.json").write_text("{ not json")
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "injection_invalid_manifest")


def test_injection_entry_file_missing_is_error(tmp_path):
    root = make_stub_family(tmp_path / "stub", with_injections=True)
    (root / "injections" / "noisy_logger" / "entry.py").unlink()
    report = check_family_conformity(root)
    assert report.ok is False
    assert _errors_for(report, "injection_entry_not_found")


def test_no_injections_dir_is_fine(tmp_path):
    root = make_stub_family(tmp_path / "stub")  # default: no injections
    report = check_family_conformity(root)
    assert report.ok is True
    cats = _categories(report)
    assert not any(c.startswith("injection_") for c in cats)


# ---------------------------------------------------------------------------
# Real family: user_spending should be conformant after the refactor
# ---------------------------------------------------------------------------


def test_user_spending_family_is_conformant():
    """Smoke test against the actual production family."""
    family_root = Path(__file__).resolve().parent.parent.parent / "task_families" / "user_spending"
    if not family_root.exists():
        pytest.skip(f"user_spending family not present at {family_root}")
    report = check_family_conformity(family_root)
    if not report.ok:
        from harness.family import render_report
        pytest.fail("user_spending failed conformity:\n" + render_report(report))
    assert report.ok is True
