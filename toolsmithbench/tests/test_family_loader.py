"""External task family loader tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.family import (
    FamilyLoadError,
    list_tasks,
    load_family,
    load_family_metadata,
    parse_order,
)
from harness.verification import Verifier

from tests.stub_family import make_stub_family


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_load_family_metadata_required_name(tmp_path):
    (tmp_path / "family.yaml").write_text("version: 0.1.0\n")
    with pytest.raises(FamilyLoadError):
        load_family_metadata(tmp_path)


def test_load_family_metadata_pulls_known_fields(tmp_path):
    (tmp_path / "family.yaml").write_text(
        "name: hidden_failure\n"
        "version: 0.2.0\n"
        "description: silent CSV bugs\n"
        "summary_for_agent: Some agents need to repair tools.\n"
        "default_max_steps: 25\n"
        "default_max_tokens: 50000\n"
        "builtin_allowlist:\n"
        "  - read_file\n"
        "  - write_file\n"
        "custom_field: hello\n",
        encoding="utf-8",
    )
    md = load_family_metadata(tmp_path)
    assert md.name == "hidden_failure"
    assert md.version == "0.2.0"
    assert md.description == "silent CSV bugs"
    assert md.default_max_steps == 25
    assert md.default_max_tokens == 50000
    assert md.builtin_allowlist == ["read_file", "write_file"]
    assert md.extra == {"custom_field": "hello"}


def test_load_family_metadata_rejects_bad_builtin_allowlist(tmp_path):
    (tmp_path / "family.yaml").write_text(
        "name: hidden_failure\n"
        "builtin_allowlist: read_file\n",
        encoding="utf-8",
    )
    with pytest.raises(FamilyLoadError, match="builtin_allowlist"):
        load_family_metadata(tmp_path)


# ---------------------------------------------------------------------------
# Task discovery
# ---------------------------------------------------------------------------


def test_list_tasks_finds_tasks_under_tasks_dir(tmp_path):
    root = make_stub_family(tmp_path / "stub_family")
    tasks = list_tasks(root, family_name="stub")
    names = sorted(t.name for t in tasks)
    assert names == ["alpha", "beta"]
    for t in tasks:
        assert t.assets_dir is not None
        assert t.hidden_tests_dir is not None
        assert t.oracle_dir is not None
        assert "Do the thing" in t.instruction
        # Stub oracles ship a single oracle.json.
        assert t.oracle_path is not None


def test_list_tasks_finds_tasks_under_episodes_dir(tmp_path):
    root = make_stub_family(tmp_path / "seq_family", sequence=True)
    tasks = list_tasks(root, family_name="stub")
    assert [t.name for t in tasks] == ["00_first", "01_second"]
    assert [t.sequence_index for t in tasks] == [0, 1]


def test_list_tasks_returns_empty_when_no_instruction_md(tmp_path):
    (tmp_path / "tasks" / "broken").mkdir(parents=True)
    assert list_tasks(tmp_path, family_name="stub") == []


# ---------------------------------------------------------------------------
# Order parsing
# ---------------------------------------------------------------------------


def test_parse_order_handles_markdown_lists(tmp_path):
    p = tmp_path / "order.md"
    p.write_text(
        "# Run order\n"
        "\n"
        "Some preamble.\n"
        "\n"
        "- 00_first\n"
        "- `01_second`\n"
        "1. 02_third\n"
        "* 03_fourth\n"
        "\n"
        "## Notes\n"
        "Random text\n",
        encoding="utf-8",
    )
    out = parse_order(p)
    assert out == ["00_first", "01_second", "02_third", "03_fourth"]


def test_parse_order_returns_none_when_missing(tmp_path):
    assert parse_order(tmp_path / "no_such_file.md") is None


# ---------------------------------------------------------------------------
# Full load
# ---------------------------------------------------------------------------


def test_load_family_full_round_trip(tmp_path):
    root = make_stub_family(
        tmp_path / "stub_family",
        sequence=True,
        with_order=True,
        with_injections=True,
        builtin_allowlist=["read_file", "write_file"],
    )
    family = load_family(root)

    assert family.name == "stub"
    assert len(family.tasks) == 2
    assert family.has_persistence_order is True
    assert family.injections_dir is not None
    assert family.injections_dir.is_dir()
    assert family.metadata.builtin_allowlist == ["read_file", "write_file"]

    # The order resolves to the discovered tasks.
    ordered = family.task_order()
    assert [t.name for t in ordered] == ["00_first", "01_second"]

    # Verifier was imported and is a real Verifier subclass.
    assert issubclass(family.verifier_cls, Verifier)
    instance = family.make_verifier()
    assert isinstance(instance, Verifier)


def test_load_family_persist_mode_without_order_md(tmp_path):
    root = make_stub_family(tmp_path / "no_order")
    family = load_family(root)
    assert family.has_persistence_order is False


def test_load_family_missing_verifier_raises(tmp_path):
    root = make_stub_family(tmp_path / "stub", verifier_source="# nothing here\n")
    with pytest.raises(FamilyLoadError):
        load_family(root)


def test_load_family_no_tasks_raises(tmp_path):
    # Build a family with no tasks at all (skip the tasks step manually).
    (tmp_path / "family.yaml").write_text("name: empty\n")
    (tmp_path / "verifier.py").write_text(
        "from harness.verification import Verifier, VerificationContext, ScoreReport\n"
        "class V(Verifier):\n"
        "    def score(self, ctx): return self._new_report(ctx)\n",
        encoding="utf-8",
    )
    with pytest.raises(FamilyLoadError):
        load_family(tmp_path)


def test_get_task_lookup(tmp_path):
    root = make_stub_family(tmp_path / "stub_family")
    family = load_family(root)
    assert family.get_task("alpha").name == "alpha"
    with pytest.raises(KeyError):
        family.get_task("missing")


def test_task_order_validates_order_md_references(tmp_path):
    root = make_stub_family(tmp_path / "stub_family", with_order=True)
    # Manually corrupt order.md to reference an unknown task.
    (root / "order.md").write_text("- alpha\n- ghost\n", encoding="utf-8")
    family = load_family(root)
    with pytest.raises(ValueError, match="ghost"):
        family.task_order()


# ---------------------------------------------------------------------------
# Per-task config (task.yaml)
# ---------------------------------------------------------------------------


def test_task_config_default_when_no_task_yaml(tmp_path):
    """Tasks without a task.yaml get a default-empty TaskConfig."""
    root = make_stub_family(tmp_path / "stub_family")
    family = load_family(root)
    for t in family.tasks:
        assert t.config.summary == ""
        assert t.config.max_steps is None
        assert t.config.gold_op == ""
        assert t.config.tags == []
        assert t.config.allowed_tools == []
        assert t.config.extra == {}


def test_task_config_parsed_from_yaml(tmp_path):
    """All known fields round-trip through the loader; unknown fields go to extra."""
    root = make_stub_family(tmp_path / "stub_family")
    task_yaml = root / "tasks" / "alpha" / "task.yaml"
    task_yaml.write_text(
        "summary: Sum user_A spending across CSV files\n"
        "max_steps: 25\n"
        "max_tokens_per_call: 8192\n"
        "total_token_budget: 50000\n"
        "total_cost_budget_usd: 0.50\n"
        "gold_op: sum\n"
        "tags:\n"
        "  - csv\n"
        "  - sum\n"
        "allowed_tools:\n"
        "  - read_file\n"
        "  - write_file\n"
        "  - run_shell\n"
        "future_field: 42\n",
        encoding="utf-8",
    )
    family = load_family(root)
    alpha = family.get_task("alpha")
    assert alpha.config.summary == "Sum user_A spending across CSV files"
    assert alpha.config.max_steps == 25
    assert alpha.config.max_tokens_per_call == 8192
    assert alpha.config.total_token_budget == 50000
    assert alpha.config.total_cost_budget_usd == 0.5
    assert alpha.config.gold_op == "sum"
    assert alpha.config.tags == ["csv", "sum"]
    assert alpha.config.allowed_tools == ["read_file", "write_file", "run_shell"]
    assert alpha.config.extra == {"future_field": 42}

    # Beta has no task.yaml so its config is the empty default.
    beta = family.get_task("beta")
    assert beta.config.max_steps is None
    assert beta.config.summary == ""


def test_task_config_invalid_yaml_raises(tmp_path):
    root = make_stub_family(tmp_path / "stub_family")
    (root / "tasks" / "alpha" / "task.yaml").write_text(": not valid : yaml :::\n", encoding="utf-8")
    with pytest.raises(FamilyLoadError):
        load_family(root)
