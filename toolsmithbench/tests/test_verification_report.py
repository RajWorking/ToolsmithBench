"""ScoreReport / ObjectiveResult tests."""

from __future__ import annotations

from harness.verification import ObjectiveResult, ScoreReport


def test_score_report_round_trip(tmp_path):
    r = ScoreReport(
        family="hidden_failure",
        task="silent_csv",
        score=0.83,
        success=True,
        episode="ep01",
        model="anthropic/claude-opus-4-6",
        seed=42,
    )
    r.add_objective(ObjectiveResult(name="hidden_tests", passed=True, value=1.0, weight=2.0))
    r.add_objective(ObjectiveResult(name="authored", passed=True, weight=1.0, detail="csv_parser"))
    r.add_metric("steps", 14)
    r.add_metric("tokens", 8723)
    r.add_failure("none")
    r.add_note("seeded with broken csv tool")

    out = tmp_path / "score.json"
    r.write(out)
    r2 = ScoreReport.read(out)

    assert r2.family == "hidden_failure"
    assert r2.score == 0.83
    assert r2.success is True
    assert r2.episode == "ep01"
    assert r2.model == "anthropic/claude-opus-4-6"
    assert r2.seed == 42
    assert len(r2.objectives) == 2
    assert r2.objectives[0].weight == 2.0
    assert r2.objectives[1].detail == "csv_parser"
    assert r2.metrics == {"steps": 14, "tokens": 8723}
    assert r2.notes == ["seeded with broken csv tool"]


def test_get_objective_returns_match():
    r = ScoreReport(family="f", task="t", score=0, success=False)
    r.add_objective(ObjectiveResult(name="a", passed=True))
    r.add_objective(ObjectiveResult(name="b", passed=False))
    assert r.get_objective("a").passed is True
    assert r.get_objective("b").passed is False
    assert r.get_objective("nope") is None
