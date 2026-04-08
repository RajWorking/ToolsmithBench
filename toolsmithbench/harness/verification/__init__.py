"""Shared verifier infrastructure.

Per-family verifiers (which live in external task family directories — never
in this package) compose the building blocks here:

  * `Verifier`           — the ABC family verifiers subclass
  * `VerificationContext`— the input bundle a verifier scores against
  * `ScoreReport` /
    `ObjectiveResult`    — the structured output a verifier returns
  * `probes`             — reusable trace probes (authored, reused, repaired, ...)
  * `checks`             — reusable workdir/sandbox checks (hidden tests,
                           artifact diff, policy)
  * `composite`          — weighted aggregation helper
"""

from harness.verification.base import Verifier, VerificationContext
from harness.verification.report import ObjectiveResult, ScoreReport
from harness.verification.sequence import (
    BaseSequenceVerifier,
    CrossEpisodeReuse,
    cross_episode_reuse,
)
from harness.verification import probes, checks, composite

__all__ = [
    "Verifier",
    "VerificationContext",
    "ObjectiveResult",
    "ScoreReport",
    "BaseSequenceVerifier",
    "CrossEpisodeReuse",
    "cross_episode_reuse",
    "probes",
    "checks",
    "composite",
]
