"""Aggregation and rendering of run results across episodes/models/seeds."""

from harness.report.aggregate import (
    AggregateReport,
    EpisodeRow,
    aggregate_run,
    load_run_rows,
)
from harness.report.render import render_markdown
from harness.report.plot import amortization_plot

__all__ = [
    "AggregateReport",
    "EpisodeRow",
    "aggregate_run",
    "load_run_rows",
    "render_markdown",
    "amortization_plot",
]
