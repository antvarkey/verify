"""Freeze targets, policies and the taxonomy scope. Any change after freezing breaks the
lock, so it has to appear in git as a visible re-freeze with an amendment entry."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

LOCK = "preregistration/prereg.lock.json"
ACCESS = "preregistration/heldout_access.log"


def _digests(root: Path) -> dict[str, str]:
    paths = [root / "preregistration/prereg.yaml", *sorted((root / "policies").glob("*.yaml"))]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def freeze(root: Path, reason: str) -> None:
    if not reason.strip():
        raise ValueError("a freeze needs a reason")
    p = root / LOCK
    history = json.loads(p.read_text())["history"] if p.exists() else []
    history.append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "reason": reason})
    p.write_text(json.dumps({"files": _digests(root), "history": history}, indent=2) + "\n")


def check_lock(root: Path) -> tuple[bool, str]:
    p = root / LOCK
    if not p.exists():
        return False, "not frozen"
    want, have = json.loads(p.read_text())["files"], _digests(root)
    diff = sorted(k for k in want.keys() | have.keys() if want.get(k) != have.get(k))
    return not diff, "matches" if not diff else f"changed since freeze: {', '.join(diff)}"


def authorise_heldout(root: Path, who: str, module: str) -> None:
    """Held-out runs need frozen targets and always leave a trace."""
    ok, msg = check_lock(root)
    if not ok:
        raise PermissionError(f"held-out zoo refused: pre-registration {msg}")
    if yaml.safe_load((root / "preregistration/prereg.yaml").read_text())["status"] != "approved":
        raise PermissionError("held-out zoo refused: pre-registration is not approved")
    if not who.strip():
        raise PermissionError("held-out runs need --who")
    with (root / ACCESS).open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC).isoformat(timespec='seconds')}\t{module}\t{who}\n")
