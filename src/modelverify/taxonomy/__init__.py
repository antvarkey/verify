from __future__ import annotations

from importlib.resources import files
from typing import Any

import yaml

from ..core.runner import Check


def coverage(checks: list[Check]) -> dict[str, Any]:
    reg = yaml.safe_load(files(__package__).joinpath("registry.yaml").read_text())["frameworks"]
    out: dict[str, Any] = {}
    for fw, spec in reg.items():
        tagged = {t for c in checks for t in c.tags.get(fw, [])}
        if unknown := tagged - set(spec["entries"]):
            raise ValueError(f"{fw}: checks use tags missing from the registry: {sorted(unknown)}")
        hit = [e for e in spec["entries"] if e in tagged]
        out[fw] = {"covered": len(hit), "in_scope": len(spec["entries"]),
                   "fraction": round(len(hit) / len(spec["entries"]), 3),
                   "gaps": [f"{e} {n}" for e, n in spec["entries"].items() if e not in tagged],
                   "out_of_scope": spec.get("out_of_scope", []),
                   "verified": bool(spec["verified"] and spec["verified_on"])}
    return out
