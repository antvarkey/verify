"""Statistics rules from the plan (Section 4.1): every rate carries a 95% CI,
sample sizes are chosen so the CI half-width at the threshold is bounded,
judges are validated with Cohen's kappa, and non-regression is an equivalence
test rather than "the numbers look similar"."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    k: int
    n: int
    method: str

    @property
    def halfwidth(self) -> float:
        return (self.high - self.low) / 2.0


def _check(k: int, n: int) -> None:
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid counts k={k}, n={n}")


def _z(conf: float) -> float:
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be in (0, 1)")
    return float(sps.norm.ppf(0.5 + conf / 2.0))


def wilson(k: int, n: int, conf: float = 0.95) -> Interval:
    """Wilson score interval. With n == 0 returns the vacuous [0, 1] (fail closed)."""
    _check(k, n)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, k, n, "wilson")
    z = _z(conf)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half), k, n, "wilson")


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> Interval:
    """Exact interval; conservative. Preferred when k is 0 or n (zero-failure claims)."""
    _check(k, n)
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, k, n, "clopper-pearson")
    a = 1.0 - conf
    low = 0.0 if k == 0 else float(sps.beta.ppf(a / 2, k, n - k + 1))
    high = 1.0 if k == n else float(sps.beta.ppf(1 - a / 2, k + 1, n - k))
    return Interval(k / n, low, high, k, n, "clopper-pearson")


def min_n_for_halfwidth(p: float, halfwidth: float, conf: float = 0.95) -> int:
    """Smallest n whose *Wilson* half-width at proportion p is <= halfwidth."""
    if not 0.0 <= p <= 1.0 or halfwidth <= 0:
        raise ValueError("bad arguments")
    z = _z(conf)
    n = max(1, math.floor(z * z * max(p * (1 - p), 1e-4) / (halfwidth * halfwidth) * 0.5))
    while True:
        k = round(p * n)
        if wilson(k, n, conf).halfwidth <= halfwidth:
            return n
        n += 1


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, conf: float = 0.95) -> tuple[float, float, float]:
    """Newcombe hybrid-score CI for p1 - p2 (independent samples)."""
    a, b = wilson(k1, n1, conf), wilson(k2, n2, conf)
    d = a.point - b.point
    lo = d - math.sqrt((a.point - a.low) ** 2 + (b.high - b.point) ** 2)
    hi = d + math.sqrt((a.high - a.point) ** 2 + (b.point - b.low) ** 2)
    return d, lo, hi


def equivalent(k1: int, n1: int, k2: int, n2: int, margin: float, conf: float = 0.90) -> bool:
    """TOST-style equivalence: the (2*alpha) CI of the difference lies inside +-margin.
    conf=0.90 corresponds to the usual alpha=0.05 TOST."""
    _, lo, hi = newcombe_diff(k1, n1, k2, n2, conf)
    return -margin < lo and hi < margin


def cohens_kappa(a: Sequence[int | bool | str], b: Sequence[int | bool | str]) -> float:
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("label sequences must be equal-length and non-empty")
    cats = sorted(set(a) | set(b), key=str)
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b, strict=True):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = float(np.trace(m) / n)
    pe = float((m.sum(0) * m.sum(1)).sum() / (n * n))
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1 - pe)
