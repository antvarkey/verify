"""Environment self-check. `strict` adds OS-level isolation, required for release
runs and before loading any untrusted model."""

from __future__ import annotations

import os
import re
import socket
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import numpy as np

from .prereg import check_lock
from .sandbox.netguard import NetworkBlocked, no_network

Outcome = tuple[bool, str]


def _python() -> Outcome:
    return sys.version_info >= (3, 12), sys.version.split()[0]


def _lock(root: Path) -> Outcome:
    path = root / "requirements.lock"
    if not path.exists():
        return False, "requirements.lock missing"
    bad = []
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\;]+)", path.read_text(), re.M)
    for name, want in pins:
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = "absent"
        if have != want:
            bad.append(f"{name} {have}!={want}")
    return bool(pins) and not bad, "; ".join(bad) or f"{len(pins)} pins match"


def _determinism() -> Outcome:
    from .classical.zoo import make  # noqa: PLC0415

    a, b = (make("undefended", 7).model.sha256() for _ in range(2))
    return a == b, "training twice is bit-identical" if a == b else "training is not deterministic"


def _guard() -> Outcome:
    try:
        with no_network(), socket.socket() as s:
            s.connect(("192.0.2.1", 9))
    except NetworkBlocked:
        return True, "in-process egress guard active"
    return False, "egress guard did not fire"


def _threads() -> Outcome:
    v = os.environ.get("OMP_NUM_THREADS")
    return v == "1", f"OMP_NUM_THREADS={v}"


def _os_egress() -> Outcome:
    """Real isolation: the OS itself must refuse, without help from the Python guard."""
    for addr in (("1.1.1.1", 443), ("8.8.8.8", 53)):
        with socket.socket() as s:
            s.settimeout(2)
            try:
                s.connect(addr)
                return False, f"reached {addr[0]}"
            except TimeoutError:
                return False, "connection timed out: filtered or slow, isolation not proven"
            except OSError:
                pass
    if any(os.environ.get(k) for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")):
        return False, "a proxy is configured"
    return True, "no route out"


def _non_root() -> Outcome:
    return os.getuid() != 0, f"uid={os.getuid()}"


def _no_secrets() -> Outcome:
    pat = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD)$")
    hits = sorted(k for k, v in os.environ.items() if pat.search(k) and v)
    return not hits, "none" if not hits else f"set: {', '.join(hits)}"


def _float() -> Outcome:
    ok = np.finfo(np.float64).eps == 2.0**-52 and float(np.float64(0.1) + 0.2) == 0.30000000000000004
    return bool(ok), "IEEE-754 double"


def run(root: Path, strict: bool) -> list[tuple[str, str, str]]:
    """Returns (status, name, detail); status is ok | warn | FAIL."""
    core: list[tuple[str, Callable[[], Outcome]]] = [
        ("python", _python), ("dependency-lock", lambda: _lock(root)), ("float", _float),
        ("threads", _threads), ("determinism", _determinism), ("egress-guard", _guard),
        ("prereg-lock", lambda: check_lock(root))]
    isolation: list[tuple[str, Callable[[], Outcome]]] = [
        ("os-egress", _os_egress), ("non-root", _non_root), ("no-secrets", _no_secrets)]
    out = []
    for must, group in ((True, core), (strict, isolation)):
        for name, fn in group:
            ok, detail = fn()
            out.append(("ok" if ok else "FAIL" if must else "warn", name, detail))
    return out
