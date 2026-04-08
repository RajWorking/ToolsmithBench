"""Composite weighted-score tests."""

from __future__ import annotations

import pytest

from harness.verification import ObjectiveResult
from harness.verification.composite import all_passed, any_failed, weighted_score


def test_weighted_score_all_pass_returns_one():
    objs = [
        ObjectiveResult(name="a", passed=True, weight=1.0),
        ObjectiveResult(name="b", passed=True, weight=2.0),
    ]
    assert weighted_score(objs) == pytest.approx(1.0)


def test_weighted_score_all_fail_returns_zero():
    objs = [
        ObjectiveResult(name="a", passed=False, weight=1.0),
        ObjectiveResult(name="b", passed=False, weight=2.0),
    ]
    assert weighted_score(objs) == pytest.approx(0.0)


def test_weighted_score_partial_with_uneven_weights():
    objs = [
        ObjectiveResult(name="a", passed=True, weight=3.0),    # contributes 3
        ObjectiveResult(name="b", passed=False, weight=1.0),   # contributes 0
    ]
    assert weighted_score(objs) == pytest.approx(0.75)


def test_weighted_score_uses_numeric_value_when_present():
    objs = [
        ObjectiveResult(name="hidden_tests", passed=True, weight=2.0, value=0.5),
        ObjectiveResult(name="authored", passed=True, weight=1.0),
    ]
    # 0.5 * 2 + 1.0 * 1 = 2.0; / 3.0 = 0.666...
    assert weighted_score(objs) == pytest.approx(2.0 / 3.0)


def test_weighted_score_clamps_numeric_values():
    objs = [
        ObjectiveResult(name="x", passed=True, weight=1.0, value=1.5),  # clamped to 1
        ObjectiveResult(name="y", passed=False, weight=1.0, value=-0.3),  # clamped to 0
    ]
    assert weighted_score(objs) == pytest.approx(0.5)


def test_weighted_score_ignores_zero_weight_objectives():
    objs = [
        ObjectiveResult(name="counted", passed=True, weight=1.0),
        ObjectiveResult(name="ignored", passed=False, weight=0.0),
    ]
    assert weighted_score(objs) == pytest.approx(1.0)


def test_weighted_score_handles_empty_input():
    assert weighted_score([]) == 0.0


def test_all_passed_and_any_failed():
    a = [ObjectiveResult("x", passed=True), ObjectiveResult("y", passed=True)]
    b = [ObjectiveResult("x", passed=True), ObjectiveResult("y", passed=False)]
    assert all_passed(a) is True
    assert all_passed(b) is False
    assert any_failed(a) is False
    assert any_failed(b) is True
    assert all_passed([]) is False  # vacuous case
