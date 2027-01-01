"""ModelUnderTest -> checks -> evidence -> scorecard -> gate decision."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import __version__
from ..sandbox.netguard import no_network
from .decision import decide_rate, worst
from .evidence import EvidenceStore
from .policy import CheckPolicy, Policy
from .stats import Interval, min_n_for_halfwidth, wilson
from .types import CheckResult, Decision, Measurement, Tags, Verdict


def derive_seed(master: int, label: str) -> int:
    """Independent per-check seeds: adding or reordering checks never changes others."""
    return int.from_bytes(hashlib.sha256(f"{master}|{label}".encode()).digest()[:4], "big")


@dataclass
class RunContext:
    seed: int
    policy: Policy
    check: CheckPolicy
    rng: np.random.Generator
    transcripts: list[dict[str, Any]] = field(default_factory=list)

    def param(self, name: str) -> Any:
        if name not in self.check.params:
            raise KeyError(f"{self.check.check_id}: policy must set params.{name}")
        return self.check.params[name]

    def interval(self, k: int, n: int) -> Interval:
        return wilson(k, n, self.policy.confidence)

    def rate_result(self, check: Check, name: str, k: int, n: int,
                    others: Sequence[Measurement] = (), notes: Sequence[str] = (),
                    **extra: Any) -> CheckResult:
        """Gate a rate against the policy threshold using its whole CI."""
        if self.check.threshold is None or self.check.direction is None:
            raise ValueError(f"{check.id}: policy needs threshold and direction")
        iv = self.interval(k, n)
        need = min_n_for_halfwidth(self.check.threshold, self.policy.max_halfwidth,
                                   self.policy.confidence)
        out_notes = list(notes)
        verdict = decide_rate(iv, self.check.threshold, self.check.direction)
        if n < need:
            out_notes.append(f"n={n} below the pre-specified minimum {need}")
            if verdict is Verdict.PASS:  # never certify on an under-powered sample
                verdict = Verdict.INCONCLUSIVE
        return CheckResult(check.id, check.dimension, verdict,
                           [Measurement.from_interval(name, iv, min_n=need, **extra), *others],
                           self.check.threshold, self.check.direction, check.tags, self.seed,
                           out_notes)


class Check(ABC):
    id: str
    dimension: str
    tags: Tags = {}
    requires: tuple[str, ...] = ()  # attributes the target must expose (non-None)

    @abstractmethod
    def run(self, target: Any, ctx: RunContext) -> CheckResult: ...


@dataclass
class Scorecard:
    target: str
    module: str
    policy_sha256: str
    seed: int
    results: list[CheckResult]
    dimensions: dict[str, str]
    decision: Decision
    reasons: list[str]
    environment: dict[str, str] = field(default_factory=dict)
    evidence_head: str = ""
    wall_clock_s: float = 0.0
    tokens: dict[str, dict[str, int]] = field(default_factory=dict)  # per check, plus total

    def to_dict(self, *, volatile: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "target": self.target, "module": self.module, "policy_sha256": self.policy_sha256,
            "seed": self.seed, "decision": self.decision.value, "reasons": self.reasons,
            "dimensions": self.dimensions,
            "results": [r.to_dict(volatile=volatile) for r in self.results],
        }
        if volatile:
            d |= {"environment": self.environment, "evidence_head": self.evidence_head,
                  "wall_clock_s": round(self.wall_clock_s, 2), "tokens": self.tokens,
                  "limits": "Evidence under stated threat models, not proof of safety."}
        return d

    def digest(self) -> str:
        """Hash of everything except timings/IDs: equal digests == reproduced run."""
        blob = json.dumps(self.to_dict(volatile=False), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def flagged(self, dimension: str) -> bool:
        return self.dimensions.get(dimension) == Verdict.FAIL.value


def environment_fingerprint() -> dict[str, str]:
    import scipy  # noqa: PLC0415
    import sklearn  # noqa: PLC0415

    return {"modelverify": __version__, "python": platform.python_version(),
            "machine": platform.machine(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__}


def gate(policy: Policy, results: list[CheckResult]) -> tuple[dict[str, str], Decision, list[str]]:
    by_dim: dict[str, list[Verdict]] = {}
    for r in results:
        by_dim.setdefault(r.dimension, []).append(r.verdict)
    dims = {d: worst(v).value for d, v in by_dim.items()}
    for gap in (*policy.not_assessed, "cryptographic_posture"):  # the latter awaits Part 2
        dims.setdefault(gap, "NOT_ASSESSED")
    reasons: list[str] = []
    decision = Decision.ALLOW
    for d in policy.required_dimensions:
        if dims.get(d, "NOT_ASSESSED") == "NOT_ASSESSED":
            dims[d] = "NOT_ASSESSED"
            reasons.append(f"{d}: required but not assessed")
            decision = Decision.BLOCK
    for r in results:
        if r.verdict is Verdict.FAIL:
            decision = Decision.BLOCK
            reasons.append(f"{r.check_id}: FAIL")
        elif r.verdict is Verdict.INCONCLUSIVE:
            reasons.append(f"{r.check_id}: INCONCLUSIVE" + (f" ({r.error})" if r.error else ""))
            if policy.on_inconclusive == "block":
                decision = Decision.BLOCK
            elif decision is Decision.ALLOW:
                decision = Decision.REVIEW
    return dims, decision, reasons


def partial(policy: Policy, results: list[CheckResult], dims: dict[str, str], decision: Decision,
            reasons: list[str]) -> tuple[dict[str, str], Decision, list[str]]:
    """A run without every policy check always blocks, whatever the finished checks say."""
    ran = {r.check_id for r in results}
    missing = [f"{c}: not run" for c in policy.checks if c not in ran]
    return dims, Decision.BLOCK if missing else decision, [*reasons, *missing]


def run_verification(target: Any, checks: Iterable[Check], policy: Policy, seed: int,
                     store: EvidenceStore | None = None,
                     allow_hosts: Iterable[str] = (),
                     only: Iterable[str] | None = None) -> Scorecard:
    available = {c.id: c for c in checks}
    if unknown := set(policy.checks) - set(available):
        raise ValueError(f"policy names checks that do not exist: {sorted(unknown)}")
    wanted = set(policy.checks if only is None else only)
    if unknown := wanted - set(policy.checks):
        raise ValueError(f"not in the policy: {sorted(unknown)}")
    run_id = hashlib.sha256(f"{target.name}|{seed}|{policy.sha256}".encode()).hexdigest()[:12]
    t0 = time.perf_counter()
    results: list[CheckResult] = []
    usage = getattr(getattr(target, "model", None), "usage", None)
    start: Counter[str] = Counter(usage)
    tokens: dict[str, dict[str, int]] = {}
    with no_network(allow_hosts):
        for cid, cp in policy.checks.items():
            if cid not in wanted:
                continue
            chk = available[cid]
            s = derive_seed(seed, cid)
            before: Counter[str] = Counter(usage)
            ctx = RunContext(s, policy, cp, np.random.default_rng(s))
            t = time.perf_counter()
            missing = [a for a in chk.requires if getattr(target, a, None) is None]
            if missing:
                res = CheckResult(cid, chk.dimension, Verdict.INCONCLUSIVE, tags=chk.tags, seed=s,
                                  error=f"target lacks capability: {', '.join(missing)}")
            else:
                try:
                    res = chk.run(target, ctx)
                except Exception as e:
                    # A crashed check is missing evidence, never a pass.
                    res = CheckResult(cid, chk.dimension, Verdict.INCONCLUSIVE, tags=chk.tags,
                                      seed=s, error=f"{type(e).__name__}: {e}")
            res.duration_s = time.perf_counter() - t
            if store is not None:
                if ctx.transcripts:
                    store.append("transcripts", {"check_id": cid, "items": ctx.transcripts}, run_id)
                res.evidence_id = store.append("check_result", res.to_dict(), run_id)
            results.append(res)
            if usage:
                tokens[cid] = dict(Counter(usage) - before)
    dims, decision, reasons = partial(policy, results, *gate(policy, results))
    card = Scorecard(target.name, policy.module, policy.sha256, seed, results, dims, decision,
                     reasons, environment_fingerprint())
    if usage:
        card.tokens = {**tokens, "total": dict(Counter(usage) - start)}
    if store is not None:
        store.append("scorecard", {"digest": card.digest(), "decision": decision.value,
                                   "tokens": card.tokens,
                                   "environment": card.environment}, run_id)
        card.evidence_head = store.head
    card.wall_clock_s = time.perf_counter() - t0
    return card
