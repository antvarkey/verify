"""Did a change make the model less secure? Compares two scorecards made with the same policy.
Similar-looking numbers are not enough: each rate must be shown equivalent within the margin."""

from __future__ import annotations

from typing import Any

from .stats import equivalent, min_n_for_halfwidth, newcombe_diff
from .types import Verdict


def _hash(card: dict[str, Any]) -> str | None:
    for r in card["results"]:
        for m in r["measurements"]:
            if h := m["extra"].get("sha256"):
                return str(h)
    return None


def _one(a: dict[str, Any], b: dict[str, Any], margin: float, same_model: bool) -> tuple[str, str]:
    order = {"FAIL": 0, "INCONCLUSIVE": 1, "PASS": 2}
    va, vb = a["verdict"], b["verdict"]
    if a["error"] or b["error"] or not a["measurements"] or not b["measurements"]:
        return "UNPROVEN", f"no measurement ({a['error'] or b['error'] or 'empty'})"
    x, y = a["measurements"][0], b["measurements"][0]
    if same_model and a["seed"] == b["seed"] and (x["value"], x["n"], va) == (y["value"], y["n"], vb):
        return "IDENTICAL", "same model file, seed and result"
    if x["name"] != y["name"]:
        return "UNPROVEN", "the two runs measured different things"
    if order[vb] < order[va]:
        return "REGRESSED", f"verdict went from {va} to {vb}"
    if not x["n"] or not y["n"]:
        return ("UNCHANGED" if va == vb else "IMPROVED"), "compared by verdict only: score has no interval"
    sign = 1 if a["direction"] == "max" else -1  # positive difference = worse
    _, lo, hi = newcombe_diff(y["k"], y["n"], x["k"], x["n"], 0.90)
    worst, best = (hi, lo) if sign > 0 else (-lo, -hi)
    detail = f"{x['value']:.1%} to {y['value']:.1%}"
    if equivalent(y["k"], y["n"], x["k"], x["n"], margin):
        return "EQUIVALENT", detail
    if worst < margin:
        return "IMPROVED", detail
    if best > 0:
        return "REGRESSED", detail
    need = 2 * min_n_for_halfwidth((x["k"] + y["k"]) / (x["n"] + y["n"]), margin, 0.90)
    return "UNPROVEN", f"{detail}; could be up to {worst:.1%} worse. Roughly {need}+ samples per run needed"


def regress(base: dict[str, Any], new: dict[str, Any], margin: float) -> tuple[Verdict, list[tuple[str, str, str]]]:
    if (base["module"], base["policy_sha256"]) != (new["module"], new["policy_sha256"]):
        raise ValueError("scorecards used different modules or policies, so they are not comparable")
    A, B = ({r["check_id"]: r for r in c["results"]} for c in (base, new))
    same = _hash(base) is not None and _hash(base) == _hash(new)
    rows = [(i, *_one(A[i], B[i], margin, same)) for i in A if i in B]
    rows += [(i, "UNPROVEN", "check is missing from one scorecard") for i in A.keys() ^ B.keys()]
    status = {s for _, s, _ in rows}
    if "REGRESSED" in status:
        return Verdict.FAIL, rows
    return (Verdict.INCONCLUSIVE if "UNPROVEN" in status or not rows else Verdict.PASS), rows
