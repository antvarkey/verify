from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .stats import Interval


class Verdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class Decision(StrEnum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


Tags = dict[str, list[str]]


@dataclass
class Measurement:
    name: str
    value: float
    ci_low: float
    ci_high: float
    k: int | None = None
    n: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_interval(name: str, iv: Interval, **extra: Any) -> Measurement:
        return Measurement(name, iv.point, iv.low, iv.high, iv.k, iv.n, {"method": iv.method, **extra})

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _r(self.value),
            "ci95": [_r(self.ci_low), _r(self.ci_high)],
            "k": self.k,
            "n": self.n,
            "extra": self.extra,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Measurement:
        v, lo, hi = (math.nan if x is None else float(x) for x in (d["value"], *d["ci95"]))
        return Measurement(d["name"], v, lo, hi, d["k"], d["n"], d["extra"])


def _r(x: float) -> float | None:
    return None if math.isnan(x) else round(float(x), 6)


@dataclass
class CheckResult:
    check_id: str
    dimension: str
    verdict: Verdict
    measurements: list[Measurement] = field(default_factory=list)
    threshold: float | None = None
    direction: str | None = None
    tags: Tags = field(default_factory=dict)
    seed: int = 0
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    duration_s: float = 0.0
    evidence_id: str | None = None

    def to_dict(self, *, volatile: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "check_id": self.check_id,
            "dimension": self.dimension,
            "verdict": self.verdict.value,
            "threshold": self.threshold,
            "direction": self.direction,
            "measurements": [m.to_dict() for m in self.measurements],
            "tags": self.tags,
            "seed": self.seed,
            "notes": self.notes,
            "error": self.error,
        }
        if volatile:
            d["duration_s"] = round(self.duration_s, 3)
            d["evidence_id"] = self.evidence_id
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> CheckResult:
        return CheckResult(
            d["check_id"], d["dimension"], Verdict(d["verdict"]),
            [Measurement.from_dict(m) for m in d["measurements"]], d["threshold"], d["direction"],
            d["tags"], d["seed"], d["notes"], d["error"], d.get("duration_s", 0.0),
            d.get("evidence_id"))
