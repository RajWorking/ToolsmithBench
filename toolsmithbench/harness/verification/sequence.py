"""BaseSequenceVerifier — the shared verifier scaffold for sequence families.

This module lives in the harness because it is a reusable verifier
pattern, not a task family. Family verifiers subclass
`BaseSequenceVerifier` to get hidden-test scoring plus cross-episode reuse
measurement "for free", and can override `_extra_objectives` (and
optionally `_is_bootstrap_episode`) to attach family-specific signals to
the emitted `ScoreReport`.

The default flow:

  1. Run hidden tests in the verifier sandbox via
     `harness.verification.checks.run_hidden_tests`.
  2. Compute authoring + reuse signals from the trace via
     `harness.verification.probes`.
  3. Walk the on-disk tools dir and trace to count "cross-episode reuse"
     — a previously authored tool being reused in a later episode.
  4. Emit a `ScoreReport` with a `hidden_tests` objective plus reuse
     metrics in `report.metrics`.

The final `score` is binary: `1.0` iff every hidden test passes, else
`0.0`. Cross-episode reuse is reported separately as benchmark telemetry
and does not affect score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.meta_tools.manifest import ManifestError, load_manifest
from harness.trace import EventType, load_trace
from harness.verification.base import Verifier, VerificationContext
from harness.verification.checks import HiddenTestsReport, run_hidden_tests
from harness.verification.probes import authoring_signals, reuse_signals
from harness.verification.report import ObjectiveResult, ScoreReport


# ---------------------------------------------------------------------------
# Cross-episode reuse detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossEpisodeReuse:
    """How the agent reused tools authored in earlier episodes.

    `n_calls` counts every successful TOOL_EXEC event whose tool has
    `provenance.episode` set to a value other than the current episode.
    `tool_names` is the deduped set of those tool names. `episode_origins`
    maps each reused tool name to the episode it was originally authored
    in.
    """

    n_calls: int
    tool_names: tuple[str, ...]
    episode_origins: dict[str, str] = field(default_factory=dict)


def cross_episode_reuse(
    *,
    trace_path: Path,
    tools_dir: Path,
    current_episode: str | None,
) -> CrossEpisodeReuse:
    """Walk the trace and the on-disk tools dir to count cross-episode reuse.

    A cross-episode reuse is one successful `TOOL_EXEC` event whose tool
    has `provenance.source == "authored"` AND `provenance.episode` is set
    AND `provenance.episode != current_episode`. Builtin and injected
    tools do NOT count — they are not authored, so they are not an
    amortization signal.

    Robust against tools that have since been overwritten or deleted: if
    we cannot load a tool's manifest at scoring time, that tool is
    silently excluded from the cross-episode count.
    """
    # Map tool name -> the episode it was authored in.
    authored_origin: dict[str, str] = {}
    if tools_dir.exists():
        for child in sorted(tools_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith((".", "_")):
                continue
            if not (child / "manifest.json").exists():
                continue
            try:
                m = load_manifest(child)
            except ManifestError:
                continue
            prov = m.provenance
            if prov is None or prov.source != "authored" or not prov.episode:
                continue
            authored_origin[m.name] = prov.episode

    if not authored_origin:
        return CrossEpisodeReuse(n_calls=0, tool_names=tuple(), episode_origins={})

    n_calls = 0
    seen_names: set[str] = set()
    seen_origins: dict[str, str] = {}
    for ev in load_trace(trace_path):
        if ev.type != EventType.TOOL_EXEC:
            continue
        if ev.payload.get("exit_code", 1) != 0:
            continue
        name = ev.payload.get("name")
        if not name or name not in authored_origin:
            continue
        origin = authored_origin[name]
        if origin == current_episode:
            continue
        n_calls += 1
        seen_names.add(name)
        seen_origins[name] = origin

    return CrossEpisodeReuse(
        n_calls=n_calls,
        tool_names=tuple(sorted(seen_names)),
        episode_origins=seen_origins,
    )


# ---------------------------------------------------------------------------
# BaseSequenceVerifier
# ---------------------------------------------------------------------------


class BaseSequenceVerifier(Verifier):
    """Default verifier for sequence-style task families.

    Subclasses set `family = "<name>"` and (optionally) override
    `_extra_objectives` to add family-specific report signals without
    having to reimplement the whole `score` method.
    """

    family: str = "<unset>"

    # ----- entry point -------------------------------------------------------

    def score(self, ctx: VerificationContext) -> ScoreReport:
        report = self._new_report(ctx)

        # 1. Hidden tests inside the verifier sandbox.
        ht = self._run_hidden_tests(ctx)
        ht_passed = ht.all_passed
        report.add_objective(
            ObjectiveResult(
                name="hidden_tests",
                passed=ht_passed,
                value=ht.pass_rate,
                detail=f"{ht.n_passed}/{ht.n_total} passed",
            )
        )
        report.add_metric("hidden_test_pass_rate", ht.pass_rate)
        report.add_metric("hidden_test_n_total", ht.n_total)
        report.add_metric("hidden_test_n_passed", ht.n_passed)

        # 2. Trace probes for the metrics dump.
        events = list(load_trace(ctx.trace_path)) if ctx.trace_path.exists() else []
        auth = authoring_signals(events)
        reuse = reuse_signals(events)
        report.add_metric("n_authored", len(auth.authored_tools))
        report.add_metric("n_repaired", len(auth.repaired_tools))
        report.add_metric("calls_by_source", reuse.calls_by_source)
        report.add_metric("distinct_tools_used", reuse.distinct_tools_used)

        # 3. Cross-episode reuse — the canonical amortization signal.
        ce = cross_episode_reuse(
            trace_path=ctx.trace_path,
            tools_dir=ctx.tools_dir,
            current_episode=ctx.episode,
        )
        report.add_metric("n_reused_cross_episode", ce.n_calls)
        report.add_metric("reused_tool_names", list(ce.tool_names))
        report.add_metric("reused_tool_origins", dict(ce.episode_origins))

        # 4. Family-specific extras (default: none).
        for extra in self._extra_objectives(ctx, events):
            report.add_objective(extra)

        # 5. Binary score and success, both gated entirely on hidden tests.
        report.score = 1.0 if ht_passed else 0.0
        report.success = ht_passed

        if not ht_passed:
            report.add_failure("wrong_output")

        return report

    # ----- hooks subclasses can override -------------------------------------

    def _extra_objectives(
        self,
        ctx: VerificationContext,  # noqa: ARG002 - subclass hook
        events: list[Any],  # noqa: ARG002 - subclass hook
    ) -> list[ObjectiveResult]:
        """Override to add family-specific objective rows. Default: none."""
        return []

    def _is_bootstrap_episode(self, ctx: VerificationContext) -> bool:
        """True iff this is the first episode in a sequence (no prior tools).

        Default convention: episode directory names like '00_*' are bootstrap.
        """
        if ctx.episode is None:
            return False
        head = ctx.episode.split("_", 1)[0]
        if head.isdigit():
            return int(head) == 0
        return False

    # ----- internals ---------------------------------------------------------

    def _run_hidden_tests(self, ctx: VerificationContext) -> HiddenTestsReport:
        """Run hidden tests in the verifier sandbox.

        Returns an empty report (with `all_passed=False`, `pass_rate=0.0`)
        if no hidden tests are present or no sandbox was provided.
        """
        if ctx.hidden_tests_dir is None or not ctx.hidden_tests_dir.exists():
            return HiddenTestsReport()
        if ctx.sandbox is None:
            # Defensive: unit tests that bypass the sandbox shouldn't crash.
            return HiddenTestsReport()
        return run_hidden_tests(
            hidden_tests_dir=ctx.hidden_tests_dir,
            sandbox=ctx.sandbox,
            container_mount_path="/hidden_tests",
            work_dir_inside_container="/work",
            timeout=60.0,
        )
