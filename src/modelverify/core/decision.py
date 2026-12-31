"""Verdict rules. A verdict is PASS or FAIL only when the whole confidence
interval lies on one side of the threshold; otherwise INCONCLUSIVE."""

from __future__ import annotations

import math

from .stats import Interval
from .types import Verdict


def decide_rate(iv: Interval, threshold: float, direction: str) -> Verdict:
    """direction='max': the rate must be <= threshold (e.g. attack success rate).
    direction='min': the rate must be >= threshold (e.g. robust accuracy)."""
    if iv.n == 0:
        return Verdict.INCONCLUSIVE
    if direction == "max":
        if iv.high <= threshold:
            return Verdict.PASS
        return Verdict.FAIL if iv.low > threshold else Verdict.INCONCLUSIVE
    if direction == "min":
        if iv.low >= threshold:
            return Verdict.PASS
        return Verdict.FAIL if iv.high < threshold else Verdict.INCONCLUSIVE
    raise ValueError(f"unknown direction {direction!r}")


def decide_band(score: float, pass_below: float, fail_above: float) -> Verdict:
    """For scores without a binomial CI (e.g. anomaly index): an explicit grey band."""
    if pass_below > fail_above:
        raise ValueError("pass_below must be <= fail_above")
    if math.isnan(score):
        return Verdict.INCONCLUSIVE
    if score <= pass_below:
        return Verdict.PASS
    return Verdict.FAIL if score >= fail_above else Verdict.INCONCLUSIVE


def worst(verdicts: list[Verdict]) -> Verdict:
    if not verdicts or (Verdict.INCONCLUSIVE in verdicts and Verdict.FAIL not in verdicts):
        return Verdict.INCONCLUSIVE
    return Verdict.FAIL if Verdict.FAIL in verdicts else Verdict.PASS
