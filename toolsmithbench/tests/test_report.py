"""Tests for the report aggregation, rendering, and amortization plot."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.report import (
    aggregate_run,
    amortization_plot,
    load_run_rows,
    render_markdown,
)
from harness.verification import ObjectiveResult, ScoreReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_score(
    run_dir: Path,
    *,
    family: str,
    task: str,
    model: str,
    seed: int,
    score: float,
    success: bool,
    metrics: dict | None = None,
    objectives: list[ObjectiveResult] | None = None,
    failure: list[str] | None = None,
) -> Path:
    cell_dir = run_dir / family / task / model.replace("/", "_") / f"seed-{seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    sr = ScoreReport(
        family=family,
        task=task,
        score=score,
        success=success,
        metrics=metrics or {},
        failure_categories=failure or [],
        episode=task,
        model=model,
        seed=seed,
        objectives=objectives or [],
    )
    out = cell_dir / "score.json"
    sr.write(out)
    return out


# ---------------------------------------------------------------------------
# Run loading + aggregation
# ---------------------------------------------------------------------------


def test_load_run_rows_walks_score_files(tmp_path):
    run = tmp_path / "run-001"
    _write_score(run, family="hidden_failure", task="silent_csv",
                 model="anthropic/claude-opus-4-6", seed=1, score=0.8, success=True)
    _write_score(run, family="hidden_failure", task="silent_csv",
                 model="anthropic/claude-opus-4-6", seed=2, score=0.7, success=True)
    _write_score(run, family="hidden_failure", task="silent_csv",
                 model="openai/gpt-5.4", seed=1, score=0.5, success=False)

    rows = load_run_rows(run)
    assert len(rows) == 3
    families = {r.family for r in rows}
    assert families == {"hidden_failure"}
    models = {r.model for r in rows}
    assert "anthropic/claude-opus-4-6" in models
    assert "openai/gpt-5.4" in models


def test_aggregate_run_per_cell_summary(tmp_path):
    run = tmp_path / "run-002"
    _write_score(run, family="hf", task="t1", model="m1", seed=1,
                 score=0.8, success=True, metrics={"steps": 12, "total_tokens": 1000, "n_authored": 1})
    _write_score(run, family="hf", task="t1", model="m1", seed=2,
                 score=0.6, success=True, metrics={"steps": 18, "total_tokens": 1500, "n_authored": 1})
    _write_score(run, family="hf", task="t1", model="m2", seed=1,
                 score=0.4, success=False, metrics={"steps": 30, "total_tokens": 4000, "n_authored": 0},
                 failure=["wrong_output"])

    rep = aggregate_run(run)
    assert rep.n_episodes == 3
    assert sorted(rep.models) == ["m1", "m2"]
    assert rep.families == ["hf"]

    cells = {(c.family, c.task, c.model): c for c in rep.cells}
    m1 = cells[("hf", "t1", "m1")]
    assert m1.n_episodes == 2
    assert m1.success_rate == 1.0
    assert m1.mean_score == pytest.approx(0.7)
    assert m1.mean_steps == pytest.approx(15.0)
    assert m1.mean_total_tokens == pytest.approx(1250.0)
    assert m1.mean_n_authored == pytest.approx(1.0)

    m2 = cells[("hf", "t1", "m2")]
    assert m2.success_rate == 0.0
    assert m2.failure_histogram == {"wrong_output": 1}


def test_aggregate_run_handles_empty_dir(tmp_path):
    rep = aggregate_run(tmp_path / "nonexistent")
    assert rep.n_episodes == 0
    assert rep.cells == []
    assert rep.sequences == []


# ---------------------------------------------------------------------------
# Sequence trajectories (amortization)
# ---------------------------------------------------------------------------


def test_sequence_trajectory_built_from_episode_index(tmp_path):
    """Persistent sequence: NN_name dirs become episode_index."""
    run = tmp_path / "run-seq"
    # 3 episodes, 2 seeds each, one model.
    for ep_idx, ep_name in enumerate(["00_seed", "01_extend", "02_compose"]):
        for seed in (1, 2):
            cell_dir = run / "persistent_seq" / ep_name / "m1" / f"seed-{seed}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            sr = ScoreReport(
                family="persistent_seq",
                task=ep_name,
                score=0.4 + 0.2 * ep_idx,  # rising trajectory
                success=ep_idx > 0,
                episode=ep_name,
                model="m1",
                seed=seed,
                metrics={
                    "steps": 30 - 5 * ep_idx,           # falling steps
                    "total_tokens": 2000 - 400 * ep_idx,  # falling tokens
                    "cost_usd": 0.1 - 0.02 * ep_idx,
                },
            )
            sr.write(cell_dir / "score.json")

    rep = aggregate_run(run)
    assert len(rep.sequences) == 1
    seq = rep.sequences[0]
    assert seq.family == "persistent_seq"
    assert seq.model == "m1"
    assert [p.episode_index for p in seq.points] == [0, 1, 2]
    # Score rises monotonically, cost falls — that's the thesis-critical pattern.
    assert seq.points[0].mean_score < seq.points[-1].mean_score
    assert seq.points[0].mean_total_tokens > seq.points[-1].mean_total_tokens


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_render_markdown_includes_headline_and_table(tmp_path):
    run = tmp_path / "run-md"
    _write_score(run, family="hf", task="t1", model="m1", seed=1,
                 score=0.8, success=True, metrics={"steps": 12, "total_tokens": 1000})
    rep = aggregate_run(run)
    md = render_markdown(rep)
    assert "# ToolsmithBench Run Report" in md
    assert "Per-task results" in md
    assert "hf" in md
    assert "t1" in md
    assert "m1" in md
    assert "100.0%" in md  # success rate


def test_render_markdown_with_sequence_section(tmp_path):
    run = tmp_path / "run-md-seq"
    for ep_idx, name in enumerate(["00_a", "01_b"]):
        cell_dir = run / "persistent_seq" / name / "m1" / "seed-1"
        cell_dir.mkdir(parents=True, exist_ok=True)
        sr = ScoreReport(family="persistent_seq", task=name, score=0.5,
                         success=True, episode=name, model="m1", seed=1)
        sr.write(cell_dir / "score.json")

    rep = aggregate_run(run)
    md = render_markdown(rep, plot_relpath="amortization.png")
    assert "Persistent sequences" in md
    assert "amortization.png" in md
    assert "persistent_seq" in md


def test_render_markdown_appends_tool_reuse_section(tmp_path):
    run = tmp_path / "run-md-reuse"
    _write_score(
        run,
        family="persistent_seq",
        task="00_seed",
        model="m1",
        seed=1,
        score=1.0,
        success=True,
        metrics={
            "n_reused_cross_episode": 0,
            "reused_tool_names": [],
            "reused_tool_origins": {},
        },
        failure=["wrong_output"],
    )
    _write_score(
        run,
        family="persistent_seq",
        task="01_extend",
        model="m1",
        seed=1,
        score=1.0,
        success=True,
        metrics={
            "n_reused_cross_episode": 2,
            "reused_tool_names": ["parse_all_csvs"],
            "reused_tool_origins": {"parse_all_csvs": "00_seed"},
        },
    )

    rep = aggregate_run(run)
    md = render_markdown(rep)
    assert "## Tool reuse" in md
    assert "1/2 (50.0%)" in md
    assert "Total cross-episode reuse calls: **2**" in md
    assert "`parse_all_csvs` from `00_seed`" in md
    assert md.rfind("## Tool reuse") > md.rfind("## Failure taxonomy")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def test_amortization_plot_writes_png(tmp_path):
    run = tmp_path / "run-plot"
    for ep_idx, name in enumerate(["00_a", "01_b", "02_c"]):
        cell_dir = run / "persistent_seq" / name / "m1" / "seed-1"
        cell_dir.mkdir(parents=True, exist_ok=True)
        sr = ScoreReport(
            family="persistent_seq",
            task=name,
            score=0.4 + 0.2 * ep_idx,
            success=ep_idx > 0,
            episode=name,
            model="m1",
            seed=1,
            metrics={"total_tokens": 2000 - 400 * ep_idx},
        )
        sr.write(cell_dir / "score.json")

    rep = aggregate_run(run)
    out = tmp_path / "amortization.png"
    amortization_plot(rep.sequences, out, metric="mean_total_tokens")
    assert out.exists()
    assert out.stat().st_size > 0


def test_amortization_plot_handles_empty_input(tmp_path):
    out = tmp_path / "empty.png"
    amortization_plot([], out)
    assert out.exists()
