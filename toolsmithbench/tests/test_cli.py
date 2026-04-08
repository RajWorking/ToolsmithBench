"""CLI surface tests.

These cover the subcommands that don't need Docker or a network: list-tasks,
check-family, --help, --version. The `run` subcommand needs both Docker and
OpenRouter, so it's not covered here.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from harness.cli import main
from harness.episode import EpisodeOutcome
from harness.verification import ScoreReport

from tests.stub_family import make_stub_family


# ---------------------------------------------------------------------------
# --help / --version
# ---------------------------------------------------------------------------


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "toolsmithbench" in out
    assert "list-tasks" in out
    assert "build-image" in out
    assert "run" in out
    assert "report" in out


def test_cli_version_prints_version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "toolsmithbench" in out


def test_cli_no_command_prints_help_and_returns_two(capsys):
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 2
    assert "toolsmithbench" in out


# ---------------------------------------------------------------------------
# list-tasks
# ---------------------------------------------------------------------------


def test_cli_list_tasks_prints_discovered_tasks(tmp_path, capsys):
    root = make_stub_family(tmp_path / "stub", with_injections=True)
    rc = main(["list-tasks", "--family", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "family: stub" in out
    assert "alpha" in out
    assert "beta" in out
    assert "assets" in out
    assert "hidden_tests" in out
    assert "oracle" in out
    # Injection dir is reported too.
    assert "injections" in out


def test_cli_list_tasks_shows_sequence_indices(tmp_path, capsys):
    root = make_stub_family(tmp_path / "seq", sequence=True, with_order=True)
    rc = main(["list-tasks", "--family", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "#00 00_first" in out
    assert "#01 01_second" in out
    assert "order.md present" in out


def test_cli_list_tasks_returns_3_on_load_error(tmp_path, capsys):
    """Empty directory: no family.yaml -> FamilyLoadError -> rc=3."""
    rc = main(["list-tasks", "--family", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 3
    assert "family.yaml" in err


# ---------------------------------------------------------------------------
# check-family
# ---------------------------------------------------------------------------


def test_cli_check_family_ok(tmp_path, capsys):
    root = make_stub_family(tmp_path / "stub", with_order=True)
    rc = main(["check-family", "--family", str(root)])
    out = capsys.readouterr().out
    assert rc == 0
    # Conformity-based output: family header, task count, terminating OK
    assert "family: stub" in out
    assert "tasks: 2" in out
    assert "order.md: 2 entries" in out
    assert "ERRORS" not in out
    assert out.rstrip().endswith("OK")


def test_cli_check_family_fails_on_bad_order(tmp_path, capsys):
    root = make_stub_family(tmp_path / "stub", with_order=True)
    # Corrupt order.md to reference an unknown task.
    (root / "order.md").write_text("- alpha\n- ghost\n", encoding="utf-8")
    rc = main(["check-family", "--family", str(root)])
    captured = capsys.readouterr()
    assert rc == 1
    # The conformity report goes to stderr on failure.
    assert "ghost" in captured.err
    assert "bad_order_md" in captured.err
    assert "FAILED" in captured.err


def test_cli_check_family_reports_multiple_errors(tmp_path, capsys):
    """Conformity check reports every error, not just the first."""
    root = make_stub_family(tmp_path / "stub", with_injections=True)
    # Two distinct defects: bad order.md AND a missing injection entry file.
    (root / "order.md").write_text("- alpha\n- ghost\n", encoding="utf-8")
    (root / "injections" / "noisy_logger" / "entry.py").unlink()
    rc = main(["check-family", "--family", str(root)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "bad_order_md" in err
    assert "injection_entry_not_found" in err


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@patch("harness.cli.run_family")
@patch("harness.cli.load_family")
@patch("harness.provider.OpenRouterAdapter")
@patch("harness.cli.docker_available")
def test_cli_run_returns_zero_even_when_some_episodes_fail(
    mock_docker_available,
    mock_openrouter,
    mock_load_family,
    mock_run_family,
    tmp_path,
    capsys,
):
    mock_docker_available.return_value = True
    mock_openrouter.return_value = object()

    root = make_stub_family(tmp_path / "stub")
    from harness.family import load_family as real_load_family

    family = real_load_family(root)
    mock_load_family.return_value = family

    mock_run_family.return_value = [
        EpisodeOutcome(
            score_report=ScoreReport(
                family=family.name,
                task="alpha",
                score=1.0,
                success=True,
                metrics={
                    "steps": 3,
                    "n_tool_calls": 2,
                    "total_tokens": 100,
                    "cost_usd": 0.01,
                },
                episode="alpha",
                model="openai/gpt-5.4",
                seed=0,
            ),
            trace_path=Path("/dev/null"),
            work_host=Path("/dev/null"),
            tools_host=Path("/dev/null"),
        ),
        EpisodeOutcome(
            score_report=ScoreReport(
                family=family.name,
                task="beta",
                score=0.0,
                success=False,
                metrics={
                    "steps": 5,
                    "n_tool_calls": 4,
                    "total_tokens": 150,
                    "cost_usd": 0.02,
                },
                episode="beta",
                model="openai/gpt-5.4",
                seed=0,
            ),
            trace_path=Path("/dev/null"),
            work_host=Path("/dev/null"),
            tools_host=Path("/dev/null"),
        ),
    ]

    rc = main(
        [
            "run",
            "--family",
            str(root),
            "--model",
            "openai/gpt-5.4",
            "--out",
            str(tmp_path / "runs"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "1/2 episodes succeeded" in out
    assert "PASS  alpha" in out
    assert "FAIL  beta" in out
    assert "total_tool_calls=6" in out
    assert "total_cost_usd=0.030000" in out
    assert "mean_steps=4.000" in out
    assert "run_manifest=" in out

    manifest = json.loads((tmp_path / "runs" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["run_config"]["persist_mode"] is False
    assert manifest["run_config"]["seed"] == 0
    assert manifest["run_config"]["n_runs"] == 1
    assert manifest["provider"]["model"] == "openai/gpt-5.4"
    assert manifest["summary"]["n_episodes"] == 2
    assert manifest["summary"]["n_succeeded"] == 1
    assert manifest["summary"]["total_tool_calls"] == 6
    assert manifest["summary"]["total_cost_usd"] == 0.03


@patch("harness.cli.run_family")
@patch("harness.cli.load_family")
@patch("harness.provider.OpenRouterAdapter")
@patch("harness.cli.docker_available")
def test_cli_run_writes_task_aggregate_json_for_multiple_runs(
    mock_docker_available,
    mock_openrouter,
    mock_load_family,
    mock_run_family,
    tmp_path,
    capsys,
):
    mock_docker_available.return_value = True
    mock_openrouter.return_value = object()

    root = make_stub_family(tmp_path / "stub")
    from harness.family import load_family as real_load_family

    family = real_load_family(root)
    mock_load_family.return_value = family

    run_root = tmp_path / "runs"
    model_dir = run_root / family.name / "alpha" / "openai_gpt-5.4"
    seed0 = model_dir / "seed-0"
    seed1 = model_dir / "seed-1"

    mock_run_family.return_value = [
        EpisodeOutcome(
            score_report=ScoreReport(
                family=family.name,
                task="alpha",
                score=1.0,
                success=True,
                metrics={
                    "steps": 3,
                    "n_tool_calls": 2,
                    "total_tokens": 100,
                    "cost_usd": 0.01,
                },
                episode="alpha",
                model="openai/gpt-5.4",
                seed=0,
            ),
            trace_path=seed0 / "trace.jsonl",
            work_host=seed0 / "work",
            tools_host=Path("/dev/null"),
        ),
        EpisodeOutcome(
            score_report=ScoreReport(
                family=family.name,
                task="alpha",
                score=0.0,
                success=False,
                metrics={
                    "steps": 5,
                    "n_tool_calls": 4,
                    "total_tokens": 150,
                    "cost_usd": 0.02,
                },
                episode="alpha",
                model="openai/gpt-5.4",
                seed=1,
            ),
            trace_path=seed1 / "trace.jsonl",
            work_host=seed1 / "work",
            tools_host=Path("/dev/null"),
        ),
    ]

    rc = main(
        [
            "run",
            "--family",
            str(root),
            "--model",
            "openai/gpt-5.4",
            "--task",
            "alpha",
            "--n-runs",
            "2",
            "--out",
            str(run_root),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert "Per-task aggregates:" in out
    assert "alpha" in out
    assert "runs=2" in out
    assert "success_rate=0.500" in out
    assert "mean_score=0.500" in out
    assert "mean_tool_calls=3.000" in out
    assert "PASS  alpha" not in out
    assert "FAIL  alpha" not in out
    assert "seeds=" not in out
    aggregate = json.loads((model_dir / "aggregate.json").read_text(encoding="utf-8"))
    assert aggregate["family"] == family.name
    assert aggregate["task"] == "alpha"
    assert aggregate["model"] == "openai/gpt-5.4"
    assert aggregate["n_runs"] == 2
    assert aggregate["summary"]["n_episodes"] == 2
    assert aggregate["summary"]["n_succeeded"] == 1
    assert aggregate["summary"]["success_rate"] == 0.5
    assert aggregate["summary"]["mean_score"] == 0.5
    assert aggregate["summary"]["total_steps"] == 8
    assert aggregate["summary"]["total_tool_calls"] == 6
    assert aggregate["summary"]["mean_steps"] == 4.0
    assert aggregate["summary"]["mean_tool_calls"] == 3.0
    assert aggregate["summary"]["seeds"] == [0, 1]
    assert [run["seed_dir_name"] for run in aggregate["runs"]] == ["seed-0", "seed-1"]
