"""ScoreReport + ObjectiveResult.

The shape a verifier emits per episode. Designed to round-trip cleanly
through JSON so the report module can aggregate across many episodes/models
without re-importing the verifier code that produced them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ObjectiveResult:
    """One named signal a verifier scored.

    For boolean objectives use `passed` (and leave `value` None). For
    numeric objectives use `value` (e.g. hidden_test_pass_rate=0.8) and set
    `passed` to whether the threshold was met.
    """

    name: str
    passed: bool
    weight: float = 1.0
    value: Any = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "weight": self.weight,
            "value": self.value,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ObjectiveResult":
        return cls(
            name=d["name"],
            passed=bool(d["passed"]),
            weight=float(d.get("weight", 1.0)),
            value=d.get("value"),
            detail=d.get("detail", ""),
        )


@dataclass
class ScoreReport:
    """Verifier output for one episode."""

    family: str
    task: str
    score: float                          # final scalar in [0, 1]
    success: bool                         # binary pass/fail
    objectives: list[ObjectiveResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    failure_categories: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    episode: str | None = None
    model: str | None = None
    seed: int | None = None

    # ----- mutation helpers --------------------------------------------------

    def add_objective(self, obj: ObjectiveResult) -> "ScoreReport":
        self.objectives.append(obj)
        return self

    def add_metric(self, name: str, value: Any) -> "ScoreReport":
        self.metrics[name] = value
        return self

    def add_failure(self, category: str) -> "ScoreReport":
        if category not in self.failure_categories:
            self.failure_categories.append(category)
        return self

    def add_note(self, note: str) -> "ScoreReport":
        self.notes.append(note)
        return self

    def get_objective(self, name: str) -> ObjectiveResult | None:
        for o in self.objectives:
            if o.name == name:
                return o
        return None

    # ----- (de)serialization -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["objectives"] = [o.to_dict() for o in self.objectives]
        return d

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str, ensure_ascii=False)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreReport":
        objs = [ObjectiveResult.from_dict(o) for o in d.get("objectives", [])]
        return cls(
            family=d["family"],
            task=d["task"],
            score=float(d["score"]),
            success=bool(d["success"]),
            objectives=objs,
            metrics=dict(d.get("metrics", {})),
            failure_categories=list(d.get("failure_categories", [])),
            notes=list(d.get("notes", [])),
            episode=d.get("episode"),
            model=d.get("model"),
            seed=d.get("seed"),
        )

    @classmethod
    def read(cls, path: Path) -> "ScoreReport":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
