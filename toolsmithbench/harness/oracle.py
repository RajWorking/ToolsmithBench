"""Oracle replay + health check.

An *oracle* is a JSON document checked into a task family that describes
the sequence of meta-tool calls an ideal agent would make to solve the
task. Each task ships exactly one oracle at `oracle/oracle.json`, which
authors and reuses small helper tools via `register_tool`.

The `healthy_oracle` feature in this module:

  1. Loads the oracle JSON for one task.
  2. Spins up an episode-style sandbox.
  3. Replays each step through `MetaToolDispatcher` (the same dispatcher
     the real agent uses), so the replay exercises the actual harness
     execution path including manifest validation, schema checks, and
     trace logging.
  4. Tears down the episode sandbox, spins up a *separate* read-only
     verifier sandbox with `/hidden_tests` mounted, and runs the
     family verifier against the post-replay state.
  5. Returns an `OracleHealthReport` with success / score / per-step
     diagnostics.

For families with an `order.md`, the family-level entry point walks
every task in that order and carries `/tools` across them — the same
way the real sequence runs. This validates the cross-task reuse
contract end-to-end: ep 1's oracle relies on parse_csv being already
in /tools because ep 0 authored it. Families without an `order.md` get
a fresh `/tools` reseed per task.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.family.types import Task, TaskFamily
from harness.meta_tools.dispatcher import DispatchContext, MetaToolDispatcher
from harness.meta_tools.store import seed_from_dir
from harness.provider import ToolCall
from harness.sandbox import (
    DockerSandbox,
    MountSet,
    SandboxConfig,
)
from harness.trace import TraceLogger
from harness.verification import ScoreReport, VerificationContext


# ---------------------------------------------------------------------------
# Oracle data model
# ---------------------------------------------------------------------------


META_TOOL_NAMES = {"list_tools", "call_tool", "register_tool"}


@dataclass(frozen=True)
class OracleStep:
    """One meta-tool call in an oracle's `steps` array.

    `n` is the 1-indexed step number (purely informational; we replay
    in array order). `tool` must be one of the three meta-tool names.
    `args` is the dict that gets passed to the dispatcher as a
    ToolCall's arguments. `purpose` is a free-form human note.
    `save_as`, when set, stores the successful dispatcher result into
    oracle replay state under that key so later steps can reference it.
    """

    n: int
    tool: str
    args: dict[str, Any]
    purpose: str = ""
    save_as: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "OracleStep":
        if not isinstance(raw, dict):
            raise OracleParseError(f"step is not an object: {raw!r}")
        tool = raw.get("tool")
        if tool not in META_TOOL_NAMES:
            raise OracleParseError(
                f"step.tool must be one of {sorted(META_TOOL_NAMES)}, got {tool!r}"
            )
        args = raw.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise OracleParseError(f"step.args must be an object, got {type(args).__name__}")
        save_as = raw.get("save_as")
        if save_as is not None and (not isinstance(save_as, str) or not save_as):
            raise OracleParseError("step.save_as must be a non-empty string when present")
        return cls(
            n=int(raw.get("n", 0)),
            tool=tool,
            args=args,
            purpose=str(raw.get("purpose", "")),
            save_as=save_as,
        )


@dataclass(frozen=True)
class Oracle:
    """A loaded oracle: metadata + ordered steps."""

    task: str
    summary: str
    steps: tuple[OracleStep, ...]
    expected_authored_tools: tuple[str, ...] = field(default_factory=tuple)
    expected_reused_tools: tuple[str, ...] = field(default_factory=tuple)
    raw: dict[str, Any] = field(default_factory=dict)


class OracleParseError(ValueError):
    """Raised when an oracle JSON file is missing or malformed."""


def load_oracle(path: Path) -> Oracle:
    """Read and validate an oracle JSON file."""
    if not path.exists():
        raise OracleParseError(f"oracle file does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise OracleParseError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise OracleParseError(f"{path}: top-level must be a JSON object")
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise OracleParseError(f"{path}: missing or empty `steps` array")

    steps = tuple(OracleStep.from_dict(s) for s in raw_steps)
    return Oracle(
        task=str(raw.get("task", "")),
        summary=str(raw.get("summary", "")),
        steps=steps,
        expected_authored_tools=tuple(raw.get("expected_authored_tools", []) or []),
        expected_reused_tools=tuple(raw.get("expected_reused_tools", []) or []),
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    n: int
    tool: str
    ok: bool
    error: str = ""
    raw_result: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplayResult:
    steps: list[StepResult]
    success: bool       # True iff every step's `ok` field was True
    n_failed: int
    first_failure: StepResult | None


class OracleReplayError(ValueError):
    """Raised when oracle-state substitution fails before dispatch."""


def _lookup_state_value(state: dict[str, Any], ref: str) -> Any:
    if ref in {"", "$state"}:
        return state
    cur: Any = state
    for part in ref.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                raise OracleReplayError(f"unknown oracle-state key: {ref!r}")
            cur = cur[part]
            continue
        if isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError as e:
                raise OracleReplayError(f"expected list index in oracle-state ref: {ref!r}") from e
            try:
                cur = cur[idx]
            except IndexError as e:
                raise OracleReplayError(f"oracle-state index out of range: {ref!r}") from e
            continue
        raise OracleReplayError(f"cannot descend into non-container state ref: {ref!r}")
    return cur


def _resolve_state_refs(value: Any, state: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _resolve_state_refs(v, state) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_state_refs(v, state) for v in value]
    if not isinstance(value, str):
        return value

    if value == "$state":
        return state
    if value.startswith("$state:"):
        return _lookup_state_value(state, value[len("$state:"):])
    if value == "$json:$state":
        return json.dumps(state, ensure_ascii=False)
    if value.startswith("$json:"):
        resolved = _lookup_state_value(state, value[len("$json:"):])
        return json.dumps(resolved, ensure_ascii=False)
    return value


def replay_oracle(oracle: Oracle, dispatcher: MetaToolDispatcher) -> ReplayResult:
    """Replay an oracle through a MetaToolDispatcher.

    Each step is wrapped in a synthetic `ToolCall` and dispatched. We
    short-circuit on the first step that returns `ok: false` because
    later steps almost certainly depend on the failed one.

    The dispatcher is the same one the real agent loop uses, so the
    replay exercises every contract on the way through: manifest
    validation, schema checks, sandbox exec, trace logging, reuse
    counting, repair-lineage stamping.
    """
    results: list[StepResult] = []
    state: dict[str, Any] = {}
    first_failure: StepResult | None = None
    for step in oracle.steps:
        try:
            resolved_args = _resolve_state_refs(step.args, state)
        except OracleReplayError as e:
            sr = StepResult(
                n=step.n,
                tool=step.tool,
                ok=False,
                error=f"oracle state resolution failed: {e}",
            )
            results.append(sr)
            first_failure = first_failure or sr
            break
        call = ToolCall(
            id=f"oracle-{oracle.task}-{step.n}",
            name=step.tool,
            arguments=resolved_args,
        )
        raw_str = dispatcher(call)
        try:
            parsed = json.loads(raw_str)
        except json.JSONDecodeError as e:
            sr = StepResult(
                n=step.n,
                tool=step.tool,
                ok=False,
                error=f"dispatcher returned non-JSON: {e}",
            )
            results.append(sr)
            first_failure = first_failure or sr
            break
        ok = bool(parsed.get("ok", False))
        sr = StepResult(
            n=step.n,
            tool=step.tool,
            ok=ok,
            error=str(parsed.get("error", "")) if not ok else "",
            raw_result=parsed,
        )
        results.append(sr)
        if not ok:
            first_failure = first_failure or sr
            break
        if step.save_as is not None:
            state[step.save_as] = parsed

    return ReplayResult(
        steps=results,
        success=first_failure is None,
        n_failed=sum(1 for r in results if not r.ok),
        first_failure=first_failure,
    )


# ---------------------------------------------------------------------------
# Health check (per task)
# ---------------------------------------------------------------------------


@dataclass
class OracleHealthReport:
    """Outcome of one healthy_oracle run for one task."""

    family: str
    task: str
    oracle_present: bool
    replay_success: bool
    replay_n_failed: int
    replay_first_failure: StepResult | None
    score_report: ScoreReport | None
    success: bool       # replay succeeded AND verifier reported success
    error: str = ""

    def short_status(self) -> str:
        if not self.oracle_present:
            return "SKIP (no oracle)"
        if not self.replay_success:
            return f"FAIL (replay step {self.replay_first_failure.n}: {self.replay_first_failure.error})" if self.replay_first_failure else "FAIL (replay)"
        if self.score_report is None:
            return "FAIL (no verifier output)"
        if not self.score_report.success:
            return f"FAIL (verifier score={self.score_report.score:.2f})"
        return f"PASS (score={self.score_report.score:.2f})"


# Sandbox factory abstraction so tests can swap in FakeSandbox.
SandboxFactory = Any  # callable: (mounts, sandbox_config) -> context manager


@contextmanager
def _real_sandbox(
    mounts: MountSet,
    sandbox_config: SandboxConfig,
) -> Iterator[DockerSandbox]:
    """Default sandbox factory: a real DockerSandbox."""
    with DockerSandbox(sandbox_config, mounts) as box:
        yield box


def _make_run_root() -> Path:
    """Create a /tmp run root for one healthy-oracle invocation."""
    return Path(tempfile.mkdtemp(prefix=f"tsb-oracle-{uuid.uuid4().hex[:8]}-", dir="/tmp"))


def _seed_tools(host_tools_dir: Path, family: TaskFamily) -> None:
    """Seed builtins + family injections into a tools host dir."""
    seed_from_dir(
        host_tools_dir,
        BUILTIN_TOOLS_DIR,
        source="builtin",
        names=family.metadata.builtin_allowlist,
    )
    if family.injections_dir is not None:
        seed_from_dir(
            host_tools_dir,
            family.injections_dir,
            source="injected",
            family=family.name,
        )


def _stage_assets_into_work(sandbox: Any, task: Task) -> None:
    """Copy /assets/* into /work via the sandbox so the agent has a writable copy."""
    if task.assets_dir is None or not any(task.assets_dir.iterdir()):
        return
    sandbox.exec(
        ["sh", "-c", "cp -a /assets/. /work/ 2>/dev/null || true"],
        timeout=20.0,
    )


def check_task_oracle(
    *,
    family: TaskFamily,
    task: Task,
    tools_host: Path,
    work_host: Path,
    trace_path: Path,
    sandbox_factory: Any = None,
    sandbox_config: SandboxConfig | None = None,
) -> OracleHealthReport:
    """Run a single task oracle health check.

    Caller is responsible for `tools_host` (which may be persistent
    across tasks in sequence families or fresh per task otherwise) and
    for the per-task `work_host` and `trace_path`. The episode and
    verifier sandboxes are created internally via `sandbox_factory`.

    `sandbox_factory` is a context manager taking `(MountSet, SandboxConfig)`
    and yielding an object with a dispatcher-compatible `.exec()` method.
    Defaults to a real DockerSandbox.
    """
    if sandbox_factory is None:
        sandbox_factory = _real_sandbox
    cfg = sandbox_config or SandboxConfig()

    rep = OracleHealthReport(
        family=family.name,
        task=task.name,
        oracle_present=False,
        replay_success=False,
        replay_n_failed=0,
        replay_first_failure=None,
        score_report=None,
        success=False,
    )

    oracle_path = task.oracle_path
    if oracle_path is None:
        rep.error = f"no oracle/oracle.json for task {task.name!r}"
        return rep

    try:
        oracle = load_oracle(oracle_path)
    except OracleParseError as e:
        rep.error = f"oracle parse error: {e}"
        return rep
    rep.oracle_present = True

    # ----- replay phase: episode sandbox, dispatcher carries trace ---------

    work_host.mkdir(parents=True, exist_ok=True)
    trace = TraceLogger(trace_path)
    try:
        episode_mounts = MountSet.for_episode(
            tools_host=tools_host,
            work_host=work_host,
            assets_host=task.assets_dir,
        )
        with sandbox_factory(episode_mounts, cfg) as sandbox:
            _stage_assets_into_work(sandbox, task)

            ctx = DispatchContext(
                sandbox=sandbox,
                host_tools_dir=tools_host,
                trace=trace,
                family=family.name,
                task=task.name,
                episode=task.name,
                # Oracles always run with register_tool enabled, since
                # this is the only path the harness ships for replay.
                allow_register_tool=True,
            )
            dispatcher = MetaToolDispatcher(ctx)
            replay = replay_oracle(oracle, dispatcher)
    finally:
        trace.close()

    rep.replay_success = replay.success
    rep.replay_n_failed = replay.n_failed
    rep.replay_first_failure = replay.first_failure
    if not replay.success:
        rep.error = (
            f"replay failed at step {replay.first_failure.n}: "
            f"{replay.first_failure.error}"
            if replay.first_failure
            else "replay failed"
        )
        return rep

    # ----- score phase: separate verifier sandbox with hidden_tests mount --

    verifier_mounts = MountSet.for_verification(
        tools_host=tools_host,
        work_host=work_host,
        hidden_tests_host=task.hidden_tests_dir,
        assets_host=task.assets_dir,
    )
    verifier = family.make_verifier()
    try:
        with sandbox_factory(verifier_mounts, cfg) as vsb:
            vctx = VerificationContext(
                family=family.name,
                task=task.name,
                trace_path=trace_path,
                work_dir=work_host,
                tools_dir=tools_host,
                hidden_tests_dir=task.hidden_tests_dir,
                oracle_dir=task.oracle_dir,
                assets_dir=task.assets_dir,
                sandbox=vsb,
                episode=task.name,
                model="oracle/replay",
                seed=0,
            )
            score = verifier.score(vctx)
    except Exception as e:
        rep.error = f"verifier error: {e}"
        return rep

    rep.score_report = score
    rep.success = bool(score.success)
    if not rep.success:
        rep.error = f"verifier returned success=False (score={score.score:.2f})"
    return rep


# ---------------------------------------------------------------------------
# Health check (whole family)
# ---------------------------------------------------------------------------


@dataclass
class FamilyOracleHealthReport:
    family: str
    reports: list[OracleHealthReport]

    @property
    def n_total(self) -> int:
        return len(self.reports)

    @property
    def n_success(self) -> int:
        return sum(1 for r in self.reports if r.success)

    @property
    def n_skipped(self) -> int:
        return sum(1 for r in self.reports if not r.oracle_present)

    @property
    def n_failed(self) -> int:
        return self.n_total - self.n_success - self.n_skipped

    @property
    def all_passed(self) -> bool:
        return self.n_failed == 0 and self.n_success > 0


def check_family_oracle_health(
    *,
    family: TaskFamily,
    only_task: str | None = None,
    sandbox_factory: Any = None,
    sandbox_config: SandboxConfig | None = None,
    runs_root: Path | None = None,
) -> FamilyOracleHealthReport:
    """Run healthy_oracle across all tasks in a family.

    For families with an `order.md`, tasks are walked in that order
    with `/tools` carried across them, mirroring how a real persistent
    run would chain authored tools. For families without one, each
    task is run independently with a fresh `/tools` reseed.
    """
    runs_root = runs_root or _make_run_root()
    runs_root.mkdir(parents=True, exist_ok=True)

    if only_task is not None:
        tasks = [family.get_task(only_task)]
    elif family.has_persistence_order:
        tasks = family.task_order()
    else:
        tasks = list(family.tasks)

    # Persistent /tools dir lives at the top of the run when the family
    # has an order.md; otherwise each task gets its own fresh seed.
    persistent = family.has_persistence_order
    if persistent:
        persistent_tools = runs_root / "tools_persistent"
        persistent_tools.mkdir(parents=True, exist_ok=True)
        _seed_tools(persistent_tools, family)

    reports: list[OracleHealthReport] = []
    for i, task in enumerate(tasks):
        cell_root = runs_root / task.name
        cell_root.mkdir(parents=True, exist_ok=True)
        work_host = cell_root / "work"
        trace_path = cell_root / "trace.jsonl"
        if persistent:
            tools_host = persistent_tools
        else:
            tools_host = cell_root / "tools"
            tools_host.mkdir(parents=True, exist_ok=True)
            _seed_tools(tools_host, family)

        rep = check_task_oracle(
            family=family,
            task=task,
            tools_host=tools_host,
            work_host=work_host,
            trace_path=trace_path,
            sandbox_factory=sandbox_factory,
            sandbox_config=sandbox_config,
        )
        reports.append(rep)

    return FamilyOracleHealthReport(family=family.name, reports=reports)


# ---------------------------------------------------------------------------
# Cleanup helper
# ---------------------------------------------------------------------------


def cleanup_run_root(path: Path) -> None:
    """Remove a run root created by _make_run_root. Best-effort."""
    shutil.rmtree(path, ignore_errors=True)
