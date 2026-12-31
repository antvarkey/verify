"""Append-only, hash-chained evidence log (JSON Lines).

Each record commits to the previous one, so edits, deletions and reordering in
the middle of a log are detectable. Truncating the tail is only detectable
against an externally stored head: publish `head` with the scorecard.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
_REDACT = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
    (re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{12,}"), "<token>"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer <token>"),
    (re.compile(r"CANARY-[0-9a-f]{8,}"), "<canary>"),
]


def redact(obj: Any) -> Any:
    if isinstance(obj, str):
        for pat, sub in _REDACT:
            obj = pat.sub(sub, obj)
        return obj
    if isinstance(obj, dict):
        return {str(k): redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj


def _canon(d: dict[str, Any]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str).encode()


class EvidenceStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.head = GENESIS
        self.count = 0
        if self.path.exists():
            ok, msg, self.head, self.count = verify_log(self.path)
            if not ok:
                raise ValueError(f"refusing to append to a corrupt evidence log: {msg}")

    def append(self, kind: str, payload: dict[str, Any], run_id: str) -> str:
        body = {"seq": self.count, "run_id": run_id, "kind": kind,
                "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                "payload": redact(payload), "prev": self.head}
        digest = hashlib.sha256(_canon(body)).hexdigest()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**body, "hash": digest}, sort_keys=True, default=str) + "\n")
        self.head, self.count = digest, self.count + 1
        return digest[:16]


def verify_log(path: str | Path, expected_head: str | None = None) -> tuple[bool, str, str, int]:
    prev, n = GENESIS, 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            digest = rec.pop("hash")
        except (json.JSONDecodeError, KeyError):
            return False, f"record {n}: unparseable", prev, n
        if rec.get("seq") != n or rec.get("prev") != prev:
            return False, f"record {n}: chain break", prev, n
        if hashlib.sha256(_canon(rec)).hexdigest() != digest:
            return False, f"record {n}: content does not match its hash", prev, n
        prev, n = digest, n + 1
    if expected_head is not None and expected_head != prev:
        return False, "head mismatch (truncated or replaced log)", prev, n
    return True, "ok", prev, n
