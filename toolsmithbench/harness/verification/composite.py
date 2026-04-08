"""Weighted aggregation of ObjectiveResult into a final scalar score.

Family verifiers usually want a single number for ranking models. This
module is small on purpose: a verifier provides a list of objectives (each
with a weight), and we return the weighted pass-rate. Numeric objectives
contribute their `value` (clamped to [0, 1]) instead of a 0/1 boolean.
"""

from __future__ import annotations

from typing import Iterable

from harness.verification.report import ObjectiveResult


def weighted_score(objectives: Iterable[ObjectiveResult]) -> float:
    """Compute the weighted score over a set of objectives.

    For each objective:
      * if `value` is a number, contribute `clamp(value, 0, 1) * weight`;
      * otherwise contribute `(1.0 if passed else 0.0) * weight`.
    Returns the total contribution divided by the total weight, in [0, 1].
    Returns 0.0 if there are no objectives or total weight is zero.
    """
    total_weight = 0.0
    contribution = 0.0
    for o in objectives:
        w = float(o.weight)
        if w <= 0:
            continue
        total_weight += w
        if isinstance(o.value, (int, float)) and not isinstance(o.value, bool):
            contribution += _clamp01(float(o.value)) * w
        else:
            contribution += (1.0 if o.passed else 0.0) * w
    if total_weight == 0:
        return 0.0
    return contribution / total_weight


def all_passed(objectives: Iterable[ObjectiveResult]) -> bool:
    objectives = list(objectives)
    return bool(objectives) and all(o.passed for o in objectives)


def any_failed(objectives: Iterable[ObjectiveResult]) -> bool:
    return any(not o.passed for o in objectives)


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
