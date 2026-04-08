"""Render an AggregateReport as Markdown.

The output is intentionally compact: a headline section, a per-cell
results table, a per-sequence trajectory table, and a final tool-reuse
summary. The amortization plot is added separately by
`plot.amortization_plot` and embedded if its path is supplied.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

from harness.report.aggregate import AggregateReport, CellSummary, SequenceTrajectory


def render_markdown(
    report: AggregateReport,
    *,
    plot_relpath: str | None = None,
) -> str:
    parts: list[str] = []
    parts.append(_headline(report))
    parts.append(_per_cell_table(report.cells))
    if report.sequences:
        parts.append(_sequence_section(report.sequences, plot_relpath=plot_relpath))
    if any(c.failure_histogram for c in report.cells):
        parts.append(_failure_taxonomy(report.cells))
    reuse_section = _reuse_section(report.rows)
    if reuse_section:
        parts.append(reuse_section)
    return "\n\n".join(parts).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _headline(report: AggregateReport) -> str:
    lines = [
        "# ToolsmithBench Run Report",
        "",
        f"- Run directory: `{report.run_dir}`",
        f"- Episodes scored: **{report.n_episodes}**",
        f"- Overall success rate: **{_fmt_pct(report.overall_success_rate)}**",
        f"- Overall mean score: **{report.overall_mean_score:.3f}**",
        f"- Models: {', '.join(f'`{m}`' for m in report.models) or '_none_'}",
        f"- Families: {', '.join(f'`{f}`' for f in report.families) or '_none_'}",
    ]
    return "\n".join(lines)


def _per_cell_table(cells: Iterable[CellSummary]) -> str:
    cells = list(cells)
    if not cells:
        return "## Per-task results\n\n_No cells._"
    header = (
        "| Family | Task | Model | N | Success | Mean score | Mean steps | Mean tokens | Authored | Repaired |"
    )
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for c in cells:
        rows.append(
            "| {fam} | {task} | {model} | {n} | {sr} | {ms:.3f} | {steps} | {toks} | {auth} | {rep} |".format(
                fam=_escape(c.family),
                task=_escape(c.task),
                model=_escape(c.model),
                n=c.n_episodes,
                sr=_fmt_pct(c.success_rate),
                ms=c.mean_score,
                steps=_fmt_num(c.mean_steps),
                toks=_fmt_num(c.mean_total_tokens),
                auth=_fmt_num(c.mean_n_authored),
                rep=_fmt_num(c.mean_n_repaired),
            )
        )
    return "## Per-task results\n\n" + "\n".join(rows)


def _sequence_section(
    seqs: Iterable[SequenceTrajectory],
    *,
    plot_relpath: str | None,
) -> str:
    seqs = list(seqs)
    parts = ["## Persistent sequences (amortization signal)"]
    if plot_relpath:
        parts.append("")
        parts.append(f"![amortization]({plot_relpath})")
    for s in seqs:
        parts.append("")
        parts.append(f"### `{s.family}` — `{s.model}`")
        parts.append("")
        parts.append("| Episode | Mean score | Success | Mean steps | Mean tokens | Mean cost ($) |")
        parts.append("|---:|---:|---:|---:|---:|---:|")
        for p in s.points:
            parts.append(
                "| {idx} | {ms:.3f} | {sr} | {steps} | {toks} | {cost} |".format(
                    idx=p.episode_index,
                    ms=p.mean_score,
                    sr=_fmt_pct(p.success_rate),
                    steps=_fmt_num(p.mean_steps),
                    toks=_fmt_num(p.mean_total_tokens),
                    cost=_fmt_num(p.mean_cost_usd, decimals=4),
                )
            )
    return "\n".join(parts)


def _failure_taxonomy(cells: Iterable[CellSummary]) -> str:
    totals: dict[str, int] = {}
    for c in cells:
        for cat, n in c.failure_histogram.items():
            totals[cat] = totals.get(cat, 0) + n
    if not totals:
        return ""
    lines = ["## Failure taxonomy", "", "| Category | Count |", "|---|---:|"]
    for cat, n in sorted(totals.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{_escape(cat)}` | {n} |")
    return "\n".join(lines)


def _reuse_section(rows) -> str:
    relevant = [r for r in rows if "n_reused_cross_episode" in r.metrics]
    if not relevant:
        return ""

    total_calls = 0
    episodes_with_reuse = 0
    reused_tools: dict[str, str | None] = {}
    by_family_model = defaultdict(list)

    for row in relevant:
        calls = int(row.metrics.get("n_reused_cross_episode") or 0)
        total_calls += calls
        if calls > 0:
            episodes_with_reuse += 1

        origins = row.metrics.get("reused_tool_origins") or {}
        for name in row.metrics.get("reused_tool_names") or []:
            reused_tools.setdefault(name, origins.get(name))

        by_family_model[(row.family, row.model)].append(row)

    lines = ["## Tool reuse", ""]
    lines.append(
        f"- Episodes with cross-episode reuse: **{episodes_with_reuse}/{len(relevant)}"
        f" ({_fmt_pct(episodes_with_reuse / len(relevant))})**"
    )
    lines.append(f"- Total cross-episode reuse calls: **{total_calls}**")
    lines.append(
        f"- Mean cross-episode reuse calls per episode: **{total_calls / len(relevant):.2f}**"
    )
    if reused_tools:
        rendered_tools = []
        for name in sorted(reused_tools):
            origin = reused_tools[name]
            if origin:
                rendered_tools.append(f"`{_escape(name)}` from `{_escape(origin)}`")
            else:
                rendered_tools.append(f"`{_escape(name)}`")
        lines.append(f"- Distinct reused authored tools: {', '.join(rendered_tools)}")
    else:
        lines.append("- Distinct reused authored tools: _none_")

    lines.append("")
    lines.append("| Family | Model | Episodes | Reuse episodes | Reuse rate | Mean reuse calls |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for (family, model), group in sorted(by_family_model.items()):
        group_calls = sum(int(r.metrics.get("n_reused_cross_episode") or 0) for r in group)
        group_reuse_episodes = sum(
            1 for r in group if int(r.metrics.get("n_reused_cross_episode") or 0) > 0
        )
        lines.append(
            "| {family} | {model} | {episodes} | {reuse_eps} | {reuse_rate} | {mean_calls:.2f} |".format(
                family=_escape(family),
                model=_escape(model),
                episodes=len(group),
                reuse_eps=group_reuse_episodes,
                reuse_rate=_fmt_pct(group_reuse_episodes / len(group)),
                mean_calls=group_calls / len(group),
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_num(x: float | None, *, decimals: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x:.{decimals}f}"


def _escape(s: str) -> str:
    return s.replace("|", "\\|")


def write_markdown(report: AggregateReport, path: Path, *, plot_relpath: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report, plot_relpath=plot_relpath), encoding="utf-8")
