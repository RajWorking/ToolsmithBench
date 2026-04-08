"""Aggregate ScoreReport files across many episodes into one analysis bundle.

The runner writes one `<run_dir>/<family>/<task>/<model>/<seed>/score.json`
per episode. This module:

  * walks a run directory and loads every score.json into a flat list of
    EpisodeRow records;
  * groups them by (family, task, model) into per-cell summaries;
  * for *persistent* sequences (the centerpiece of the thesis), preserves
    the per-episode trajectory needed by amortization_plot.

It is intentionally pandas-free — we have small datasets and want zero
extra deps for the report tooling.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from harness.verification.report import ScoreReport


# ---------------------------------------------------------------------------
# Per-episode row
# ---------------------------------------------------------------------------


@dataclass
class EpisodeRow:
    """One leaf score.json + the directory metadata it was discovered in."""

    family: str
    task: str
    model: str
    seed: int | None
    episode_index: int | None  # for persistent sequences (0..N-1), else None
    score: float
    success: bool
    metrics: dict[str, Any]
    failure_categories: list[str]
    objectives: dict[str, bool]
    source_path: Path

    @classmethod
    def from_score_report(
        cls,
        sr: ScoreReport,
        *,
        episode_index: int | None,
        source_path: Path,
    ) -> "EpisodeRow":
        return cls(
            family=sr.family,
            task=sr.task,
            model=sr.model or "<unknown>",
            seed=sr.seed,
            episode_index=episode_index,
            score=sr.score,
            success=sr.success,
            metrics=dict(sr.metrics),
            failure_categories=list(sr.failure_categories),
            objectives={o.name: o.passed for o in sr.objectives},
            source_path=source_path,
        )


def load_run_rows(run_dir: Path) -> list[EpisodeRow]:
    """Walk a run directory tree and return one EpisodeRow per score.json.

    The runner writes scores to:
        <run_dir>/<family>/<task_or_episode>/<model>/seed-<N>/score.json
    For persistent sequences `<task_or_episode>` is `NN_name` (the order
    index baked into the directory name); we parse that to get
    `episode_index`.
    """
    rows: list[EpisodeRow] = []
    if not run_dir.exists():
        return rows
    for score_path in sorted(run_dir.rglob("score.json")):
        try:
            sr = ScoreReport.read(score_path)
        except Exception:
            continue
        episode_index = _extract_episode_index(score_path)
        rows.append(
            EpisodeRow.from_score_report(
                sr,
                episode_index=episode_index,
                source_path=score_path,
            )
        )
    return rows


def _extract_episode_index(score_path: Path) -> int | None:
    """Pull the integer prefix from a directory like '03_join_repair'."""
    for part in score_path.parts:
        head = part.split("_", 1)[0]
        if head.isdigit():
            return int(head)
    return None


# ---------------------------------------------------------------------------
# Cell summary (one (family, task, model) cell across seeds)
# ---------------------------------------------------------------------------


@dataclass
class CellSummary:
    family: str
    task: str
    model: str
    n_episodes: int
    success_rate: float
    mean_score: float
    median_score: float
    score_stddev: float
    mean_steps: float | None
    mean_total_tokens: float | None
    mean_cost_usd: float | None
    mean_n_tool_calls: float | None
    mean_n_authored: float | None
    mean_n_repaired: float | None
    failure_histogram: dict[str, int]


def _safe_mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _summarize_cell(rows: list[EpisodeRow]) -> CellSummary:
    rep = rows[0]  # all rows share family/task/model in a cell
    scores = [r.score for r in rows]
    successes = [1.0 if r.success else 0.0 for r in rows]

    failure_hist: dict[str, int] = defaultdict(int)
    for r in rows:
        for cat in r.failure_categories:
            failure_hist[cat] += 1

    def metric_avg(name: str) -> float | None:
        vals = [float(r.metrics[name]) for r in rows if name in r.metrics and r.metrics[name] is not None]
        return _safe_mean(vals)

    return CellSummary(
        family=rep.family,
        task=rep.task,
        model=rep.model,
        n_episodes=len(rows),
        success_rate=statistics.fmean(successes),
        mean_score=statistics.fmean(scores),
        median_score=statistics.median(scores),
        score_stddev=(statistics.pstdev(scores) if len(scores) > 1 else 0.0),
        mean_steps=metric_avg("steps"),
        mean_total_tokens=metric_avg("total_tokens"),
        mean_cost_usd=metric_avg("cost_usd"),
        mean_n_tool_calls=metric_avg("n_tool_calls"),
        mean_n_authored=metric_avg("n_authored"),
        mean_n_repaired=metric_avg("n_repaired"),
        failure_histogram=dict(failure_hist),
    )


# ---------------------------------------------------------------------------
# Sequence trajectory (the amortization signal)
# ---------------------------------------------------------------------------


@dataclass
class SequencePoint:
    episode_index: int
    mean_score: float
    success_rate: float
    mean_steps: float | None
    mean_total_tokens: float | None
    mean_cost_usd: float | None


@dataclass
class SequenceTrajectory:
    family: str
    model: str
    points: list[SequencePoint]


def _build_sequence_trajectories(rows: list[EpisodeRow]) -> list[SequenceTrajectory]:
    """For each (family, model) where rows have episode_index, build a trajectory."""
    by_family_model: dict[tuple[str, str], list[EpisodeRow]] = defaultdict(list)
    for r in rows:
        if r.episode_index is None:
            continue
        by_family_model[(r.family, r.model)].append(r)

    out: list[SequenceTrajectory] = []
    for (family, model), group in sorted(by_family_model.items()):
        by_idx: dict[int, list[EpisodeRow]] = defaultdict(list)
        for r in group:
            by_idx[r.episode_index].append(r)  # type: ignore[arg-type]

        points: list[SequencePoint] = []
        for idx in sorted(by_idx):
            ep_rows = by_idx[idx]
            scores = [r.score for r in ep_rows]
            successes = [1.0 if r.success else 0.0 for r in ep_rows]
            steps = [float(r.metrics.get("steps")) for r in ep_rows if r.metrics.get("steps") is not None]
            tokens = [float(r.metrics.get("total_tokens")) for r in ep_rows if r.metrics.get("total_tokens") is not None]
            costs = [float(r.metrics.get("cost_usd")) for r in ep_rows if r.metrics.get("cost_usd") is not None]
            points.append(
                SequencePoint(
                    episode_index=idx,
                    mean_score=statistics.fmean(scores),
                    success_rate=statistics.fmean(successes),
                    mean_steps=(statistics.fmean(steps) if steps else None),
                    mean_total_tokens=(statistics.fmean(tokens) if tokens else None),
                    mean_cost_usd=(statistics.fmean(costs) if costs else None),
                )
            )
        out.append(SequenceTrajectory(family=family, model=model, points=points))
    return out


# ---------------------------------------------------------------------------
# Top-level aggregate
# ---------------------------------------------------------------------------


@dataclass
class AggregateReport:
    run_dir: Path
    rows: list[EpisodeRow]
    cells: list[CellSummary] = field(default_factory=list)
    sequences: list[SequenceTrajectory] = field(default_factory=list)

    # Headline numbers across the whole run
    overall_success_rate: float = 0.0
    overall_mean_score: float = 0.0
    n_episodes: int = 0
    models: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "n_episodes": self.n_episodes,
            "overall_success_rate": self.overall_success_rate,
            "overall_mean_score": self.overall_mean_score,
            "models": self.models,
            "families": self.families,
            "cells": [c.__dict__ for c in self.cells],
            "sequences": [
                {
                    "family": s.family,
                    "model": s.model,
                    "points": [p.__dict__ for p in s.points],
                }
                for s in self.sequences
            ],
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8"
        )


def aggregate_run(run_dir: Path, *, rows: Iterable[EpisodeRow] | None = None) -> AggregateReport:
    """Build an AggregateReport from a run dir (or pre-loaded rows)."""
    rows_list = list(rows) if rows is not None else load_run_rows(run_dir)

    by_cell: dict[tuple[str, str, str], list[EpisodeRow]] = defaultdict(list)
    for r in rows_list:
        by_cell[(r.family, r.task, r.model)].append(r)

    cells = [_summarize_cell(group) for _, group in sorted(by_cell.items())]
    sequences = _build_sequence_trajectories(rows_list)

    n = len(rows_list)
    success_rate = (
        statistics.fmean(1.0 if r.success else 0.0 for r in rows_list) if n else 0.0
    )
    mean_score = statistics.fmean(r.score for r in rows_list) if n else 0.0
    models = sorted({r.model for r in rows_list})
    families = sorted({r.family for r in rows_list})

    return AggregateReport(
        run_dir=run_dir,
        rows=rows_list,
        cells=cells,
        sequences=sequences,
        overall_success_rate=success_rate,
        overall_mean_score=mean_score,
        n_episodes=n,
        models=models,
        families=families,
    )
