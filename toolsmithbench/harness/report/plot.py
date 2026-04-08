"""Amortization plot.

The thesis-critical visualization: per-episode mean score and per-episode
mean cost vs episode index, one line per (family, model). Reuse should
*lower* cost as the sequence progresses for models that are amortizing
authored tools.

matplotlib is an optional extra (`pip install -e ".[plot]"`). If it isn't
installed, this module raises a clear error rather than failing at import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from harness.report.aggregate import SequenceTrajectory


def amortization_plot(
    sequences: Iterable[SequenceTrajectory],
    out_path: Path,
    *,
    metric: str = "mean_total_tokens",
    title: str = "Amortization curve",
) -> Path:
    """Render an amortization plot to `out_path` (PNG).

    `metric` selects what to plot on the y-axis: "mean_score",
    "success_rate", "mean_steps", "mean_total_tokens", or "mean_cost_usd".
    Returns the path written.

    Per family/model trajectory, we plot one line.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # never try to open a window during a run
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is not installed. Install with `pip install -e .[plot]`."
        ) from e

    seqs = [s for s in sequences if s.points]
    if not seqs:
        # Still emit something so callers don't have to special-case this.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, "no sequence data", ha="center", va="center")
        plt.axis("off")
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in seqs:
        xs = [p.episode_index for p in s.points]
        ys = [getattr(p, metric) for p in s.points]
        ys = [(y if y is not None else float("nan")) for y in ys]
        label = f"{s.family} / {s.model}"
        ax.plot(xs, ys, marker="o", label=label)

    ax.set_xlabel("episode index in sequence")
    ax.set_ylabel(_pretty_metric(metric))
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _pretty_metric(name: str) -> str:
    return {
        "mean_score": "mean score",
        "success_rate": "success rate",
        "mean_steps": "mean steps",
        "mean_total_tokens": "mean total tokens",
        "mean_cost_usd": "mean cost (USD)",
    }.get(name, name)
