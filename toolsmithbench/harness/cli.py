"""`toolsmithbench` console script.

Subcommands:

    toolsmithbench list-tasks --family PATH
    toolsmithbench build-image [--force]
    toolsmithbench run --family PATH --model MODEL [...]
    toolsmithbench report --run RUN_DIR [--out OUT_DIR]
    toolsmithbench check-family --family PATH

Run with --help on any subcommand to see its full options.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from harness import __version__
from harness.episode import EpisodeConfig, EpisodeOutcome, run_family
from harness.family import FamilyLoadError, load_family
from harness.report import aggregate_run, amortization_plot
from harness.report.render import write_markdown
from harness.sandbox import SandboxConfig, build_image, docker_available


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except FamilyLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolsmithbench",
        description="ToolsmithBench — a benchmark harness for tool-authoring agents.",
    )
    parser.add_argument("--version", action="version", version=f"toolsmithbench {__version__}")
    sub = parser.add_subparsers(dest="command")

    # list-tasks
    p = sub.add_parser("list-tasks", help="List tasks discovered in a family directory.")
    p.add_argument("--family", required=True, type=Path, help="Path to a task family directory.")
    p.set_defaults(func=_cmd_list_tasks)

    # check-family
    p = sub.add_parser("check-family", help="Validate a family directory without running it.")
    p.add_argument("--family", required=True, type=Path)
    p.set_defaults(func=_cmd_check_family)

    # build-image
    p = sub.add_parser("build-image", help="Build the sandbox docker image.")
    p.add_argument("--tag", default="toolsmithbench:latest")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_build_image)

    # run
    p = sub.add_parser("run", help="Run a task family against a model.")
    p.add_argument("--family", required=True, type=Path)
    p.add_argument("--model", required=True, help="OpenRouter model id, e.g. anthropic/claude-opus-4-6")
    p.add_argument("--task", default=None, help="Run a single task by name (default: all tasks in the family).")
    p.add_argument("--persist-mode", action="store_true",
                   help="Persist /tools across tasks; requires order.md in the family.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None,
                   help="Run output dir (default: runs/<timestamp>-<uuid>/).")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-tokens-per-call", type=int, default=4096)
    p.add_argument("--total-token-budget", type=int, default=None)
    p.add_argument("--total-cost-budget-usd", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--image", default="toolsmithbench:latest")
    p.add_argument(
        "--n-runs", type=int, default=None,
        help="Number of independent runs with different seeds "
             "(seed, seed+1, …, seed+N-1) for noise robustness. "
             "In persist mode this replays the entire task sequence "
             "N times, each with isolated tool state.",
    )
    p.set_defaults(func=_cmd_run)

    # report
    p = sub.add_parser("report", help="Aggregate a run dir into markdown + amortization plot.")
    p.add_argument("--run", required=True, type=Path, help="Run directory previously written by `run`.")
    p.add_argument("--out", type=Path, default=None,
                   help="Output dir for report.md and amortization.png (default: <run>/report).")
    p.add_argument("--metric", default="mean_total_tokens",
                   choices=["mean_score", "success_rate", "mean_steps",
                            "mean_total_tokens", "mean_cost_usd"])
    p.set_defaults(func=_cmd_report)

    # healthy-oracle
    p = sub.add_parser(
        "healthy-oracle",
        help="Replay each task's oracle and verify it passes the hidden tests.",
    )
    p.add_argument("--family", required=True, type=Path)
    p.add_argument("--task", default=None,
                   help="Run a single task by name (default: all tasks in the family).")
    p.add_argument("--image", default="toolsmithbench:latest")
    p.set_defaults(func=_cmd_healthy_oracle)

    return parser


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    family = load_family(args.family)
    print(f"family: {family.name} (v{family.metadata.version})")
    if family.metadata.description:
        print(f"        {family.metadata.description}")
    print(f"  root: {family.root}")
    if family.has_persistence_order:
        print(f"  order.md present ({len(family.order or [])} entries)")
    print(f"  injections: {family.injections_dir or '<none>'}")
    print(f"  tasks ({len(family.tasks)}):")
    for t in family.tasks:
        marks = []
        if t.has_assets:
            marks.append("assets")
        if t.has_hidden_tests:
            marks.append("hidden_tests")
        if t.oracle_dir is not None:
            marks.append("oracle")
        suffix = f"  [{', '.join(marks)}]" if marks else ""
        idx = f"#{t.sequence_index:02d} " if t.sequence_index is not None else ""
        print(f"    - {idx}{t.name}{suffix}")
    return 0


def _cmd_check_family(args: argparse.Namespace) -> int:
    """Conformity check: structural validation of an external family directory.

    Reports every issue found, categorized by severity. Exits 0 if there are
    no errors (warnings are allowed); exits 1 if any error is present.
    """
    from harness.family import check_family_conformity, render_report

    report = check_family_conformity(args.family)
    rendered = render_report(report)
    if report.ok:
        print(rendered)
        return 0
    print(rendered, file=sys.stderr)
    return 1


def _cmd_build_image(args: argparse.Namespace) -> int:
    print(f"Building sandbox image {args.tag} ...")
    try:
        build_image(args.tag, force=args.force)
    except Exception as e:
        print(f"build failed: {e}", file=sys.stderr)
        return 1
    print(f"OK   {args.tag}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if not docker_available():
        print(
            "error: docker daemon is not reachable. Start Docker Desktop and try again.",
            file=sys.stderr,
        )
        return 4

    # Lazy import so `--help` doesn't require an OPENROUTER_API_KEY.
    from harness.provider import OpenRouterAdapter, ProviderError

    try:
        provider = OpenRouterAdapter()
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 5

    family = load_family(args.family)

    runs_root = args.out or Path("runs") / _make_run_id()
    runs_root.mkdir(parents=True, exist_ok=True)

    config = EpisodeConfig(
        model=args.model,
        seed=args.seed,
        max_steps=args.max_steps or family.metadata.default_max_steps,
        max_tokens_per_call=args.max_tokens_per_call,
        total_token_budget=args.total_token_budget,
        total_cost_budget_usd=args.total_cost_budget_usd,
        temperature=args.temperature,
        sandbox=SandboxConfig(image=args.image),
    )

    n_runs = args.n_runs or 1
    started_at = _utc_now_iso()
    start_monotonic = time.monotonic()
    manifest_path = runs_root / "run_manifest.json"
    _write_run_manifest(
        path=manifest_path,
        family=family,
        runs_root=runs_root,
        args=args,
        config=config,
        n_runs=n_runs,
        status="running",
        started_at=started_at,
        completed_at=None,
        duration_seconds=None,
        summary=None,
    )

    print(f"running family={family.name} model={args.model} seed={args.seed} n_runs={n_runs}")
    print(f"run dir: {runs_root}")
    print(f"persist_mode={args.persist_mode}")

    outcomes = run_family(
        family=family,
        provider=provider,
        config=config,
        runs_root=runs_root,
        persist_mode=args.persist_mode,
        only_task=args.task,
        n_runs_override=args.n_runs,
    )

    duration_seconds = round(time.monotonic() - start_monotonic, 3)
    summary = _summarize_outcomes(outcomes)
    _write_task_aggregate_files(outcomes=outcomes, n_runs=n_runs)
    _write_run_manifest(
        path=manifest_path,
        family=family,
        runs_root=runs_root,
        args=args,
        config=config,
        n_runs=n_runs,
        status="completed",
        started_at=started_at,
        completed_at=_utc_now_iso(),
        duration_seconds=duration_seconds,
        summary=summary,
    )

    n_success = summary["n_succeeded"]
    print(f"\n{n_success}/{len(outcomes)} episodes succeeded")
    if n_runs > 1:
        print("Per-task aggregates:")
        for row in _task_aggregate_rows(outcomes):
            print(
                f"  {row['task']:<30}  runs={row['n_runs']}  "
                f"success_rate={row['success_rate']:.3f}  "
                f"mean_score={row['mean_score']:.3f}  "
                f"mean_steps={row['mean_steps_str']}  "
                f"mean_tool_calls={row['mean_tool_calls_str']}  "
                f"mean_total_tokens={row['mean_total_tokens_str']}  "
                f"mean_cost_usd={row['mean_cost_str']}"
            )
    else:
        for o in outcomes:
            sr = o.score_report
            flag = "PASS" if sr.success else "FAIL"
            print(f"  {flag}  {sr.task:<30}  score={sr.score:.3f}")
    print("\nSummary:")
    print(
        f"  success_rate={summary['success_rate']:.3f}  "
        f"mean_score={summary['mean_score']:.3f}  "
        f"duration_s={duration_seconds:.3f}"
    )
    print(
        f"  total_steps={summary['total_steps']}  "
        f"total_tool_calls={summary['total_tool_calls']}  "
        f"total_tokens={summary['total_tokens']}"
    )
    mean_steps = summary["mean_steps"]
    mean_tool_calls = summary["mean_tool_calls"]
    mean_total_tokens = summary["mean_total_tokens"]
    mean_steps_str = f"{mean_steps:.3f}" if mean_steps is not None else "n/a"
    mean_tool_calls_str = f"{mean_tool_calls:.3f}" if mean_tool_calls is not None else "n/a"
    mean_total_tokens_str = f"{mean_total_tokens:.3f}" if mean_total_tokens is not None else "n/a"
    print(
        f"  mean_steps={mean_steps_str}  "
        f"mean_tool_calls={mean_tool_calls_str}  "
        f"mean_total_tokens={mean_total_tokens_str}"
    )
    total_cost = summary["total_cost_usd"]
    mean_cost = summary["mean_cost_usd"]
    total_cost_str = f"{total_cost:.6f}" if total_cost is not None else "n/a"
    mean_cost_str = f"{mean_cost:.6f}" if mean_cost is not None else "n/a"
    print(
        f"  total_cost_usd={total_cost_str}  "
        f"mean_cost_usd={mean_cost_str}"
    )
    print(f"  run_manifest={manifest_path}")
    # A benchmark run completing with some failed episodes is still a
    # successful CLI invocation; the per-episode pass/fail signal lives in
    # the written score reports and the printed summary, not the process code.
    return 0


def _cmd_healthy_oracle(args: argparse.Namespace) -> int:
    """Replay each task's oracle in a sandbox and verify it solves the task.

    Exits 0 only when every requested task passes.
    """
    if not docker_available():
        print(
            "error: docker daemon is not reachable. Start Docker Desktop and try again.",
            file=sys.stderr,
        )
        return 4

    # Lazy imports so the CLI's --help doesn't pull in the oracle module.
    from harness.family import load_family
    from harness.oracle import (
        check_family_oracle_health,
        cleanup_run_root,
    )

    family = load_family(args.family)
    sandbox_config = SandboxConfig(image=args.image)

    print(f"\n=== healthy-oracle: family={family.name} ===")
    run_root = Path(tempfile.mkdtemp(prefix="tsb-oracle-", dir="/tmp"))
    try:
        report = check_family_oracle_health(
            family=family,
            only_task=args.task,
            sandbox_config=sandbox_config,
            runs_root=run_root,
        )
    finally:
        cleanup_run_root(run_root)

    for r in report.reports:
        flag = "PASS" if r.success else ("SKIP" if not r.oracle_present else "FAIL")
        tail = ""
        if r.score_report is not None:
            tail = f"  score={r.score_report.score:.2f}"
        elif r.error:
            tail = f"  ({r.error})"
        print(f"  {flag}  {r.task:<30}{tail}")

    passed = report.n_success
    total = report.n_total - report.n_skipped
    print(f"  -> {passed}/{total} tasks passed "
          f"({report.n_skipped} skipped)")

    return 0 if report.all_passed else 7


def _cmd_report(args: argparse.Namespace) -> int:
    out_dir = args.out or (args.run / "report")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = aggregate_run(args.run)
    report.write_json(out_dir / "aggregate.json")

    plot_path = out_dir / "amortization.png"
    amortization_plot(report.sequences, plot_path, metric=args.metric)

    md_path = out_dir / "report.md"
    write_markdown(report, md_path, plot_relpath=plot_path.name)

    print(f"wrote {md_path}")
    print(f"wrote {plot_path}")
    print(f"wrote {out_dir / 'aggregate.json'}")
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_run_id() -> str:
    return f"{int(time.time())}-{uuid.uuid4().hex[:8]}"


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _metric_number(sr: ScoreReport, name: str) -> float | None:
    value = sr.metrics.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _summarize_outcomes(outcomes: list[EpisodeOutcome]) -> dict[str, object]:
    n_episodes = len(outcomes)
    n_succeeded = sum(1 for o in outcomes if o.score_report.success)
    scores = [o.score_report.score for o in outcomes]
    steps = [_metric_number(o.score_report, "steps") for o in outcomes]
    tool_calls = [_metric_number(o.score_report, "n_tool_calls") for o in outcomes]
    tokens = [_metric_number(o.score_report, "total_tokens") for o in outcomes]
    costs = [_metric_number(o.score_report, "cost_usd") for o in outcomes]
    numeric_costs = [c for c in costs if c is not None]

    def _sum_metric(values: list[float | None]) -> int:
        return int(sum(v for v in values if v is not None))

    def _mean_metric(values: list[float | None]) -> float | None:
        numeric = [v for v in values if v is not None]
        if not numeric:
            return None
        return sum(numeric) / len(numeric)

    return {
        "n_episodes": n_episodes,
        "n_succeeded": n_succeeded,
        "n_failed": n_episodes - n_succeeded,
        "success_rate": (n_succeeded / n_episodes) if n_episodes else 0.0,
        "mean_score": (sum(scores) / len(scores)) if scores else 0.0,
        "total_steps": _sum_metric(steps),
        "total_tool_calls": _sum_metric(tool_calls),
        "total_tokens": _sum_metric(tokens),
        "total_cost_usd": (sum(numeric_costs) if numeric_costs else None),
        "mean_steps": _mean_metric(steps),
        "mean_tool_calls": _mean_metric(tool_calls),
        "mean_total_tokens": _mean_metric(tokens),
        "mean_cost_usd": _mean_metric(costs),
        "seeds": sorted({sr.seed for o in outcomes if (sr := o.score_report).seed is not None}),
    }


def _write_task_aggregate_files(*, outcomes: list[EpisodeOutcome], n_runs: int) -> None:
    """Write one aggregate.json beside the seed-* dirs for each task/model cell.

    These files are only emitted for multi-run executions, where the
    task/model directory contains multiple seed directories to summarize.
    """
    if n_runs <= 1:
        return

    by_cell: dict[tuple[str, str, str], list[EpisodeOutcome]] = {}
    for outcome in outcomes:
        sr = outcome.score_report
        key = (sr.family, sr.task, sr.model or "<unknown>")
        by_cell.setdefault(key, []).append(outcome)

    for (family, task, model), group in sorted(by_cell.items()):
        seeds = {o.score_report.seed for o in group if o.score_report.seed is not None}
        if len(group) <= 1 or len(seeds) <= 1:
            continue

        model_dir = group[0].trace_path.parent.parent
        aggregate_path = model_dir / "aggregate.json"
        aggregate_path.parent.mkdir(parents=True, exist_ok=True)

        per_seed_runs: list[dict[str, Any]] = []
        for outcome in sorted(
            group,
            key=lambda o: (
                o.score_report.seed if o.score_report.seed is not None else -1,
                str(o.trace_path),
            ),
        ):
            sr = outcome.score_report
            seed_dir = outcome.trace_path.parent
            per_seed_runs.append(
                {
                    "seed": sr.seed,
                    "seed_dir_name": seed_dir.name,
                    "seed_dir": str(seed_dir),
                    "trace_path": str(outcome.trace_path),
                    "score_path": str(seed_dir / "score.json"),
                    "work_dir": str(outcome.work_host),
                    "success": sr.success,
                    "score": sr.score,
                    "metrics": dict(sr.metrics),
                    "failure_categories": list(sr.failure_categories),
                    "notes": list(sr.notes),
                    "error": outcome.error,
                }
            )

        payload = {
            "family": family,
            "task": task,
            "model": model,
            "model_dir": str(model_dir),
            "n_runs": len(per_seed_runs),
            "summary": _summarize_outcomes(group),
            "runs": per_seed_runs,
        }
        aggregate_path.write_text(
            json.dumps(payload, indent=2, default=str),
            encoding="utf-8",
        )


def _task_aggregate_rows(outcomes: list[EpisodeOutcome]) -> list[dict[str, object]]:
    by_task: dict[tuple[str, str], list[EpisodeOutcome]] = {}
    for outcome in outcomes:
        sr = outcome.score_report
        key = (sr.task, sr.model or "<unknown>")
        by_task.setdefault(key, []).append(outcome)

    rows: list[dict[str, object]] = []
    for (task, _model), group in sorted(by_task.items()):
        summary = _summarize_outcomes(group)
        mean_steps = summary["mean_steps"]
        mean_tool_calls = summary["mean_tool_calls"]
        mean_total_tokens = summary["mean_total_tokens"]
        mean_cost = summary["mean_cost_usd"]
        rows.append(
            {
                "task": task,
                "n_runs": len(group),
                "success_rate": float(summary["success_rate"]),
                "mean_score": float(summary["mean_score"]),
                "mean_steps_str": f"{mean_steps:.3f}" if mean_steps is not None else "n/a",
                "mean_tool_calls_str": (
                    f"{mean_tool_calls:.3f}" if mean_tool_calls is not None else "n/a"
                ),
                "mean_total_tokens_str": (
                    f"{mean_total_tokens:.3f}" if mean_total_tokens is not None else "n/a"
                ),
                "mean_cost_str": f"{mean_cost:.6f}" if mean_cost is not None else "n/a",
            }
        )
    return rows


def _write_run_manifest(
    *,
    path: Path,
    family,
    runs_root: Path,
    args: argparse.Namespace,
    config: EpisodeConfig,
    n_runs: int,
    status: str,
    started_at: str,
    completed_at: str | None,
    duration_seconds: float | None,
    summary: dict[str, object] | None,
) -> None:
    manifest = {
        "toolsmithbench_version": __version__,
        "command": "run",
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_seconds": duration_seconds,
        "run_dir": str(runs_root.resolve()),
        "family": {
            "name": family.name,
            "version": family.metadata.version,
            "root": str(family.root),
            "description": family.metadata.description,
            "summary_for_agent": family.metadata.summary_for_agent,
            "default_max_steps": family.metadata.default_max_steps,
            "default_max_tokens": family.metadata.default_max_tokens,
            "builtin_allowlist": family.metadata.builtin_allowlist,
            "has_persistence_order": family.has_persistence_order,
            "order": list(family.order or []),
        },
        "provider": {
            "adapter": "OpenRouterAdapter",
            "model": args.model,
        },
        "run_config": {
            "family_path": str(args.family),
            "task": args.task,
            "persist_mode": args.persist_mode,
            "seed": args.seed,
            "n_runs": n_runs,
            "seed_values": [args.seed + i for i in range(n_runs)],
            "out": str(runs_root),
            "max_steps": config.max_steps,
            "max_tokens_per_call": config.max_tokens_per_call,
            "total_token_budget": config.total_token_budget,
            "total_cost_budget_usd": config.total_cost_budget_usd,
            "temperature": config.temperature,
            "image": config.sandbox.image,
        },
        "summary": summary,
    }
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
