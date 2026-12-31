"""Versioned YAML policy. Unknown keys and out-of-range values are errors:
a typo in a security policy must never silently weaken it."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class CheckPolicy:
    check_id: str
    threshold: float | None
    direction: str | None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Policy:
    version: int
    module: str
    confidence: float
    max_halfwidth: float
    on_inconclusive: str
    required_dimensions: tuple[str, ...]
    checks: dict[str, CheckPolicy]
    sha256: str
    not_assessed: tuple[str, ...] = ()  # known gaps, always shown on the scorecard


_TOP = {"version", "module", "confidence", "max_halfwidth", "on_inconclusive",
        "required_dimensions", "checks"}
_CHK = {"threshold", "direction", "params"}


def parse_policy(raw: Any, sha256: str = "") -> Policy:
    if not isinstance(raw, dict):
        raise PolicyError("policy must be a mapping")
    if extra := set(raw) - _TOP - {"not_assessed"}:
        raise PolicyError(f"unknown policy keys: {sorted(extra)}")
    if missing := _TOP - set(raw):
        raise PolicyError(f"missing policy keys: {sorted(missing)}")
    if raw["on_inconclusive"] not in {"block", "review"}:
        raise PolicyError("on_inconclusive must be 'block' or 'review' (never 'allow')")
    if not 0.8 <= float(raw["confidence"]) < 1:
        raise PolicyError("confidence out of range")
    if not 0 < float(raw["max_halfwidth"]) <= 0.2:
        raise PolicyError("max_halfwidth out of range")
    if not raw["checks"]:
        raise PolicyError("policy has no checks")
    checks: dict[str, CheckPolicy] = {}
    for cid, c in raw["checks"].items():
        if not isinstance(c, dict):
            raise PolicyError(f"{cid}: must be a mapping")
        if extra := set(c) - _CHK:
            raise PolicyError(f"{cid}: unknown keys {sorted(extra)}")
        t, d = c.get("threshold"), c.get("direction")
        if (t is None) != (d is None):
            raise PolicyError(f"{cid}: threshold and direction go together")
        if t is not None and not 0 <= float(t) <= 1:
            raise PolicyError(f"{cid}: rate threshold must be in [0,1]")
        if d is not None and d not in {"min", "max"}:
            raise PolicyError(f"{cid}: direction must be min|max")
        checks[cid] = CheckPolicy(cid, None if t is None else float(t), d, c.get("params") or {})
    return Policy(
        version=int(raw["version"]), module=str(raw["module"]),
        confidence=float(raw["confidence"]), max_halfwidth=float(raw["max_halfwidth"]),
        on_inconclusive=raw["on_inconclusive"],
        required_dimensions=tuple(raw["required_dimensions"]), checks=checks, sha256=sha256,
        not_assessed=tuple(raw.get("not_assessed", ())),
    )


def load_policy(path: str | Path) -> Policy:
    data = Path(path).read_bytes()
    return parse_policy(yaml.safe_load(data), hashlib.sha256(data).hexdigest())
