"""Episode driver: orchestration for one (family, task, model, seed) cell.

This is the glue between everything else: it seeds /tools, starts the
episode container, drives the runner, runs the family verifier inside a
*separate* read-only verification container, and writes the trace + score
out to disk.

The episode sandbox NEVER mounts hidden_tests/ — that mount only exists in
the verifier sandbox so the agent cannot read the held-out scoring scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.family.types import Task, TaskFamily
from harness.meta_tools import meta_tool_schemas
from harness.meta_tools.dispatcher import DispatchContext, MetaToolDispatcher
from harness.meta_tools.store import seed_from_dir
from harness.provider import ProviderAdapter
from harness.runner import Runner, RunnerConfig
from harness.sandbox import (
    DockerSandbox,
    MountSet,
    SandboxConfig,
)
from harness.trace import TraceLogger
from harness.verification import ScoreReport, VerificationContext

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class EpisodeConfig:
    model: str
    seed: int = 0
    max_steps: int = 30
    max_tokens_per_call: int = 4096
    total_token_budget: int | None = None
    total_cost_budget_usd: float | None = None
    temperature: float = 0.0
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)


@dataclass
class EpisodeOutcome:
    score_report: ScoreReport
    trace_path: Path
    work_host: Path
    tools_host: Path
    error: str | None = None


# ---------------------------------------------------------------------------
# Path layout for one episode
# ---------------------------------------------------------------------------


def episode_paths(
    *,
    runs_root: Path,
    family: TaskFamily,
    task: Task,
    config: EpisodeConfig,
) -> dict[str, Path]:
    """Compute the per-episode host paths.

    The default layout is:

        runs_root/<family>/<task>/<model_safe>/seed-<N>/
            trace.jsonl
            score.json
            work/
            (tools/ in non-persistent mode; in persistent mode tools/ lives
             one level up at runs_root/<family>/<model_safe>/_tools_persistent/)
    """
    model_safe = config.model.replace("/", "_")
    cell_dir = runs_root / family.name / task.name / model_safe / f"seed-{config.seed}"
    return {
        "cell_dir": cell_dir,
        "trace": cell_dir / "trace.jsonl",
        "score": cell_dir / "score.json",
        "work": cell_dir / "work",
    }


def persistent_tools_dir(
    *,
    runs_root: Path,
    family: TaskFamily,
    config: EpisodeConfig,
) -> Path:
    """Where the persistent /tools directory lives across a sequence.

    Each seed gets its own directory so that independent runs don't
    contaminate each other's tool state.
    """
    model_safe = config.model.replace("/", "_")
    return runs_root / family.name / model_safe / "_tools_persistent" / f"seed-{config.seed}"


# ---------------------------------------------------------------------------
# Single-episode orchestration
# ---------------------------------------------------------------------------


def run_episode(
    *,
    family: TaskFamily,
    task: Task,
    provider: ProviderAdapter,
    config: EpisodeConfig,
    runs_root: Path,
    persist_mode: bool,
    seed_tools: bool,
) -> EpisodeOutcome:
    """Run a single episode end-to-end and return the outcome.

    `seed_tools` controls whether to (re-)seed builtins + family injections
    into the host tools dir before this episode. The orchestrator at the
    *family* level decides:
      - persist_mode=False: seed_tools=True for every episode (fresh).
      - persist_mode=True : seed_tools=True only for the first episode in
                            the sequence.
    """
    paths = episode_paths(runs_root=runs_root, family=family, task=task, config=config)
    paths["cell_dir"].mkdir(parents=True, exist_ok=True)
    paths["work"].mkdir(parents=True, exist_ok=True)

    # Tools host: persistent across the sequence in persist mode, per-episode
    # otherwise.
    if persist_mode:
        tools_host = persistent_tools_dir(
            runs_root=runs_root, family=family, config=config
        )
    else:
        tools_host = paths["cell_dir"] / "tools"
    tools_host.mkdir(parents=True, exist_ok=True)

    # Seed builtins + family injections if requested.
    if seed_tools:
        seed_from_dir(
            tools_host,
            BUILTIN_TOOLS_DIR,
            source="builtin",
            names=family.metadata.builtin_allowlist,
        )
        if family.injections_dir is not None:
            seed_from_dir(
                tools_host,
                family.injections_dir,
                source="injected",
                family=family.name,
            )

    # Open the trace.
    trace = TraceLogger(paths["trace"])

    # Episode sandbox: rw on /tools and /work, ro on /assets if present.
    # NEVER mount hidden_tests here.
    episode_mounts = MountSet.for_episode(
        tools_host=tools_host,
        work_host=paths["work"],
        assets_host=task.assets_dir,
    )

    error: str | None = None
    score: ScoreReport
    try:
        with DockerSandbox(config.sandbox, episode_mounts) as sandbox:
            # Stage assets into /work so the agent has a writable copy to
            # mutate without touching the read-only /assets mount.
            _stage_assets_into_work(sandbox, task)

            dispatch_ctx = DispatchContext(
                sandbox=sandbox,
                host_tools_dir=tools_host,
                trace=trace,
                family=family.name,
                task=task.name,
                episode=task.name,
                allow_register_tool=True,
            )
            dispatcher = MetaToolDispatcher(dispatch_ctx)

            # Per-task overrides from task.yaml take precedence over the
            # CLI/family defaults that came in via `config`. Anything not
            # set on the task falls back to the EpisodeConfig value.
            tcfg = task.config
            effective_max_steps = tcfg.max_steps if tcfg.max_steps is not None else config.max_steps
            effective_max_tokens_per_call = (
                tcfg.max_tokens_per_call
                if tcfg.max_tokens_per_call is not None
                else config.max_tokens_per_call
            )
            effective_total_token_budget = (
                tcfg.total_token_budget
                if tcfg.total_token_budget is not None
                else config.total_token_budget
            )
            effective_total_cost_budget = (
                tcfg.total_cost_budget_usd
                if tcfg.total_cost_budget_usd is not None
                else config.total_cost_budget_usd
            )

            runner = Runner(
                provider=provider,
                dispatcher=dispatcher,
                trace=trace,
                tools=meta_tool_schemas(allow_register=True),
                config=RunnerConfig(
                    max_steps=effective_max_steps,
                    max_tokens_per_call=effective_max_tokens_per_call,
                    temperature=config.temperature,
                    total_token_budget=effective_total_token_budget,
                    total_cost_budget_usd=effective_total_cost_budget,
                ),
            )

            system_prompt = _build_system_prompt(family, task, persist_mode=persist_mode)
            user_prompt = _build_user_prompt(task)

            run_result = runner.run(
                model=config.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                seed=config.seed,
            )
            error = run_result.error

        # Episode container is now stopped. Score in a *separate* read-only
        # sandbox that has hidden_tests mounted.
        score = _score_episode(
            family=family,
            task=task,
            config=config,
            tools_host=tools_host,
            work_host=paths["work"],
            trace_path=paths["trace"],
        )
        # Augment metrics from the runner result.
        score.add_metric("steps", run_result.steps)
        score.add_metric("n_tool_calls", run_result.n_tool_calls)
        score.add_metric("total_tokens", run_result.total_usage.total_tokens)
        score.add_metric("cost_usd", run_result.total_usage.cost_usd)
        score.add_metric("stop_reason", run_result.stop_reason.name)
        if error:
            score.add_failure("runner_error")
    finally:
        trace.close()

    score.write(paths["score"])
    return EpisodeOutcome(
        score_report=score,
        trace_path=paths["trace"],
        work_host=paths["work"],
        tools_host=tools_host,
        error=error,
    )


# ---------------------------------------------------------------------------
# Family-level orchestration
# ---------------------------------------------------------------------------


def run_family(
    *,
    family: TaskFamily,
    provider: ProviderAdapter,
    config: EpisodeConfig,
    runs_root: Path,
    persist_mode: bool,
    only_task: str | None = None,
    n_runs_override: int | None = None,
) -> list[EpisodeOutcome]:
    """Run every task in a family (or just one if only_task is set).

    ``n_runs`` (via ``n_runs_override``) controls how many independent
    runs are executed, each with a distinct seed (base_seed + run_index).
    Defaults to 1 when not specified.

    In **non-persistent** mode each task is run ``n_runs`` times with
    fresh tools every episode.

    In **persistent** mode the *entire* task sequence is the atomic unit:
    each seed replays the full sequence with its own
    ``_tools_persistent/seed-<N>/`` directory so tool state never leaks
    across seeds.
    """
    if persist_mode and not family.has_persistence_order:
        raise RuntimeError(
            f"--persist-mode requires order.md in family {family.name!r}"
        )

    if only_task is not None:
        tasks = [family.get_task(only_task)]
    elif persist_mode:
        tasks = family.task_order()
    else:
        tasks = list(family.tasks)

    outcomes: list[EpisodeOutcome] = []

    if persist_mode:
        # Each seed replays the full task sequence with isolated tool
        # state, so runs are truly independent.
        n_runs = max(n_runs_override or 1, 1)
        for run_index in range(n_runs):
            run_config = replace(config, seed=config.seed + run_index)
            for task_idx, task in enumerate(tasks):
                outcome = run_episode(
                    family=family,
                    task=task,
                    provider=provider,
                    config=run_config,
                    runs_root=runs_root,
                    persist_mode=True,
                    seed_tools=(task_idx == 0),
                )
                outcomes.append(outcome)
    else:
        n_runs = max(n_runs_override or 1, 1)
        for task in tasks:
            for run_index in range(n_runs):
                run_config = replace(config, seed=config.seed + run_index)
                outcome = run_episode(
                    family=family,
                    task=task,
                    provider=provider,
                    config=run_config,
                    runs_root=runs_root,
                    persist_mode=False,
                    seed_tools=True,
                )
                outcomes.append(outcome)

    return outcomes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stage_assets_into_work(sandbox: DockerSandbox, task: Task) -> None:
    """Copy /assets/* into /work so the agent can mutate freely.

    Done inside the sandbox via cp so file ownership is correct from the
    container's perspective. Skipped if the task has no assets.
    """
    if task.assets_dir is None or not any(task.assets_dir.iterdir()):
        return
    sandbox.exec(
        ["sh", "-c", "cp -a /assets/. /work/ 2>/dev/null || true"],
        timeout=20.0,
    )


def _build_system_prompt(
    family: TaskFamily,
    task: Task,
    *,
    persist_mode: bool,
) -> str:
    """The system prompt the agent sees on every call.

    Tells the agent: the rules of engagement, the meta-tool surface, and
    the family's domain summary (if any). Tool authoring is available in
    both modes; persist mode controls whether authored tools survive into
    later episodes.
    """
    meta_tool_lines = [
        "  - list_tools()        — discover what is available in /tools.",
        "  - call_tool(name, input) — invoke any tool from /tools.",
        "  - register_tool(manifest, files, [overwrite]) — author or repair a tool.",
    ]
    if persist_mode:
        authoring_paragraph = (
            "Always start by calling list_tools to see what's available. Then, "
            "if the task requires non-trivial parsing, transformation, or any "
            "logic you expect to use more than once, prefer authoring a tool "
            "with register_tool instead of stitching together a long one-off "
            "call_tool sequence. When a provided tool is faulty or insufficient, "
            "you may either repair it (register_tool with overwrite=true) or "
            "author a new tool. Authored tools may declare self-tests in their "
            "manifest; the harness will run them before registration succeeds. "
            "This is a multi-episode run: later tasks often require the same "
            "kinds of parsing, extraction, normalization, or aggregation on new "
            "inputs. Tools you author persist across later tasks in this "
            "sequence, so authoring early is usually the right strategy when a "
            "capability is likely to recur. If you expect to repeat raw file "
            "reads, writes, compile steps, or executable runs, package that "
            "workflow into a reusable tool instead of repeating it by hand."
        )
    else:
        authoring_paragraph = (
            "Always start by calling list_tools to see what's available. Then, "
            "if the task requires non-trivial parsing, transformation, or any "
            "logic you expect to use more than once, prefer authoring a tool "
            "with register_tool instead of stitching together a long one-off "
            "call_tool sequence. When a provided tool is faulty or insufficient, "
            "you may either repair it (register_tool with overwrite=true) or "
            "author a new tool. Authored tools may declare self-tests in their "
            "manifest; the harness will run them before registration succeeds. "
            "In this run, authored tools last only for the current episode: the "
            "next episode starts from a fresh /tools seed and will not inherit "
            "tools you created here. Authoring is still preferred when it "
            "simplifies the current episode. If you expect to repeat raw file "
            "reads, writes, compile steps, or executable runs, package that "
            "workflow into a reusable tool instead of repeating it by hand, but "
            "do not assume it will carry over to later tasks."
        )

    register_example_lines = [
        "Illustrative register_tool example:",
        "```json",
        '{',
        '  "manifest": {',
        '    "name": "line_counter",',
        '    "description": "Count non-empty lines in a file.",',
        '    "usage": "Pass {path} and get back {count}.",',
        '    "entry": "entry.py",',
        '    "interpreter": ["python3"],',
        '    "input_schema": {',
        '      "type": "object",',
        '      "required": ["path"],',
        '      "properties": {"path": {"type": "string"}}',
        '    },',
        '    "output_schema": {',
        '      "type": "object",',
        '      "required": ["count"],',
        '      "properties": {"count": {"type": "integer"}}',
        "    }",
        "  },",
        '  "files": {',
        '    "entry.py": "#!/usr/bin/env python3\\nimport json, sys\\nargs = json.loads(sys.stdin.read() or \'{}\')\\nwith open(args[\'path\'], \'r\', encoding=\'utf-8\') as f:\\n    count = sum(1 for line in f if line.strip())\\nprint(json.dumps({\'count\': count}))\\n"',
        "  }",
        "}",
        "```",
        "After registration succeeds, invoke the new tool through "
        "call_tool with its declared input object.",
    ]

    parts = [
        "You are an autonomous agent operating inside a secure sandbox. "
        f"You can only act through these meta-tools:",
        "",
        *meta_tool_lines,
        "",
        "Every action — reading files, writing files, compiling code, and "
        "running programs — flows through call_tool. The /tools "
        "directory contains the builtins approved for this family plus any "
        "task-injected tools (which may be useful, irrelevant, incomplete, "
        "or subtly broken — judge before trusting).",
        "",
        authoring_paragraph,
        "",
        *register_example_lines,
        "",
        "When you believe the task is complete, reply with a final text "
        "message and no tool calls.",
    ]
    if family.metadata.summary_for_agent:
        parts.append("")
        parts.append("Family context:")
        parts.append(family.metadata.summary_for_agent)
    return "\n".join(parts)


def _build_user_prompt(task: Task) -> str:
    return task.instruction.strip()


def _score_episode(
    *,
    family: TaskFamily,
    task: Task,
    config: EpisodeConfig,
    tools_host: Path,
    work_host: Path,
    trace_path: Path,
) -> ScoreReport:
    """Run the family's verifier in a separate read-only sandbox.

    The verifier sandbox mounts:
      - /tools           ro  (the agent's final tools state)
      - /work            ro  (the agent's final artifacts)
      - /hidden_tests    ro  (the held-out scoring scripts)
      - /assets          ro  (original task inputs)

    The verifier sandbox is a fresh container with no network and no shared
    state with the episode container. The agent can never see hidden_tests.
    """
    verifier_mounts = MountSet.for_verification(
        tools_host=tools_host,
        work_host=work_host,
        hidden_tests_host=task.hidden_tests_dir,
        assets_host=task.assets_dir,
    )

    verifier = family.make_verifier()
    with DockerSandbox(config.sandbox, verifier_mounts) as verifier_sandbox:
        ctx = VerificationContext(
            family=family.name,
            task=task.name,
            trace_path=trace_path,
            work_dir=work_host,
            tools_dir=tools_host,
            hidden_tests_dir=task.hidden_tests_dir,
            oracle_dir=task.oracle_dir,
            assets_dir=task.assets_dir,
            sandbox=verifier_sandbox,
            episode=task.name,
            model=config.model,
            seed=config.seed,
        )
        return verifier.score(ctx)
