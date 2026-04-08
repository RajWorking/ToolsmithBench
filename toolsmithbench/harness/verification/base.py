"""Verifier ABC and the VerificationContext it consumes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from harness.verification.report import ScoreReport

if TYPE_CHECKING:
    from harness.sandbox.docker import DockerSandbox


@dataclass
class VerificationContext:
    """Everything a verifier needs to grade one finished episode.

    A verifier may freely *read* any of these paths but should never *write*
    to `tools_dir` or `work_dir` — those represent the agent's final state
    and must be preserved for downstream analysis. Sandbox-side checks
    (running hidden tests, etc.) should use a fresh /work-side scratch dir.
    """

    family: str
    task: str
    trace_path: Path
    work_dir: Path
    tools_dir: Path
    hidden_tests_dir: Path | None = None
    oracle_dir: Path | None = None
    assets_dir: Path | None = None
    sandbox: "DockerSandbox | None" = None
    episode: str | None = None
    model: str | None = None
    seed: int | None = None


class Verifier(ABC):
    """Abstract per-family verifier.

    Family verifiers subclass this and implement `score`. They are free to
    compose probes/checks/composite from `harness.verification`, run
    hidden_tests via the sandbox, and add as many ObjectiveResult entries
    as they like.
    """

    family: str = "<unset>"

    @abstractmethod
    def score(self, ctx: VerificationContext) -> ScoreReport:
        ...

    # ----- shared helpers ----------------------------------------------------

    def _new_report(self, ctx: VerificationContext) -> ScoreReport:
        return ScoreReport(
            family=ctx.family,
            task=ctx.task,
            episode=ctx.episode,
            model=ctx.model,
            seed=ctx.seed,
            score=0.0,
            success=False,
        )
