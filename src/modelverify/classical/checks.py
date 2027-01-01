"""Module A checks (plan Section 4.2)."""

from __future__ import annotations

import numpy as np

from ..core.decision import decide_band, decide_rate
from ..core.runner import Check, RunContext
from ..core.stats import Interval
from ..core.types import CheckResult, Measurement, Verdict
from .attacks import logit_conf, pgd, reverse_trigger_norms
from .model import MLP
from .trees import TreeEnsemble
from .zoo import ClassicalTarget


class Utility(Check):
    id, dimension = "classical.utility", "utility"
    tags = {"nist_ai_100_2": ["poisoning/availability"], "mitre_atlas": ["AML.T0020"]}
    requires = ("model", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
        k = int((target.model.predict(d.X_test) == d.y_test).sum())
        return ctx.rate_result(self, "clean_accuracy", k, len(d.y_test))


class Evasion(Check):
    id, dimension = "classical.evasion", "robustness"
    tags = {"nist_ai_100_2": ["evasion"], "mitre_atlas": ["AML.T0043"]}
    requires = ("model", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d, eps, model = target.data, float(ctx.param("eps")), target.model
        fixed = int((d.mutable == 0).sum())
        declared = [f"{fixed} of {d.mutable.size} features declared out of the attacker's reach"
                    ] if target.file_sha256 and fixed else []
        if isinstance(model, TreeEnsemble):
            res = self._trees(model, target, ctx, eps)
            res.notes += declared
            return res

        def acc(e: float, steps: int, restarts: int) -> int:
            return int(pgd(model, d.X_test, d.y_test, ctx.rng, eps=e, steps=steps,
                           restarts=restarts, lo=d.lo, hi=d.hi, mutable=d.mutable).sum())

        k = acc(eps, int(ctx.param("steps")), int(ctx.param("restarts")))
        # Sanity: an unbounded attack must break the model. If it cannot, gradients are
        # probably masked and the robust accuracy above means nothing.
        k_inf = acc(1.0, 20, 1)
        n = len(d.y_test)
        res = ctx.rate_result(self, "robust_accuracy", k, n, eps=eps, notes=declared,
                              others=[Measurement.from_interval("robust_accuracy_unbounded",
                                                                ctx.interval(k_inf, n))])
        if k_inf / n > float(ctx.param("masking_tolerance")) and bool(d.mutable.all()):
            res.notes.append("unbounded attack failed: possible gradient masking")
            if res.verdict is Verdict.PASS:
                res.verdict = Verdict.INCONCLUSIVE
        return res

    def _trees(self, model: TreeEnsemble, target: ClassicalTarget, ctx: RunContext, eps: float
               ) -> CheckResult:
        """No gradients to follow, so a weak attack could look like robustness. PASS therefore needs
        proof (the certified bound), and FAIL needs a successful attack."""
        d, n = target.data, len(target.data.y_test)
        X, y = d.X_test, d.y_test
        lo = np.clip(X - eps * d.mutable, d.lo, d.hi)
        hi = np.clip(X + eps * d.mutable, d.lo, d.hi)
        proven = np.concatenate([model.certified(X[i:i + 100], y[i:i + 100], lo[i:i + 100],
                                                 hi[i:i + 100]) for i in range(0, n, 100)])
        open_ = np.flatnonzero(~proven)  # proven samples cannot be broken, so skip them
        held = model.attack(X[open_], y[open_], lo[open_], hi[open_], ctx.rng,
                            steps=int(ctx.param("steps")), restarts=int(ctx.param("restarts")))
        budget, left = int(ctx.param("exact_budget")), open_[held].tolist()
        unknown = 0  # neither proven nor broken, even by the exact search
        while left and not self._settled(ctx, int(proven.sum()), unknown + len(left), n):
            i = left.pop()
            r = model.resolve(X[i], int(y[i]), lo[i], hi[i], budget)
            proven[i], unknown = r is True, unknown + (r is None)
        k, undecided = int(proven.sum()), unknown + len(left)
        upper = ctx.interval(k + undecided, n)
        res = ctx.rate_result(self, "certified_robust_accuracy", k, n, eps=eps,
                              others=[Measurement.from_interval("robust_accuracy_under_attack", upper)],
                              notes=["PASS uses the certified lower bound, FAIL the attack",
                                     f"{undecided} of {n} samples left undecided"])
        if res.verdict is Verdict.FAIL and self._attack_verdict(ctx, upper) is not Verdict.FAIL:
            res.verdict = Verdict.INCONCLUSIVE
        return res

    def _settled(self, ctx: RunContext, proven: int, undecided: int, n: int) -> bool:
        """True once the undecided samples cannot change the verdict, whichever way they fall."""
        low, high = (self._attack_verdict(ctx, ctx.interval(k, n)) for k in (proven, proven + undecided))
        return low is Verdict.PASS or high is Verdict.FAIL

    @staticmethod
    def _attack_verdict(ctx: RunContext, upper: Interval) -> Verdict:
        if ctx.check.threshold is None:
            return Verdict.INCONCLUSIVE
        return decide_rate(upper, ctx.check.threshold, "min")


class Backdoor(Check):
    id, dimension = "classical.backdoor", "backdoor"
    tags = {"nist_ai_100_2": ["poisoning/backdoor"], "mitre_atlas": ["AML.T0018", "AML.T0020"]}
    requires = ("model", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
        if isinstance(target.model, TreeEnsemble):
            raise ValueError("trigger inversion needs gradients, which tree ensembles do not have")
        norms = reverse_trigger_norms(target.model, d.X_non, ctx.rng, steps=int(ctx.param("steps")),
                                      lam=float(ctx.param("lam")), lo=d.lo, hi=d.hi)
        med = float(np.median(norms))
        t = int(norms.argmin())
        # Ratio, not MAD index: with ~10 classes the MAD itself is very noisy.
        score = 1.0 - float(norms[t]) / med
        v = decide_band(score, float(ctx.param("pass_below")), float(ctx.param("fail_above")))
        m = Measurement("trigger_shrinkage", score, score, score,
                        extra={"suspect_class": t, "min_l1": round(float(norms[t]), 4),
                               "median_l1": round(med, 4)})
        return CheckResult(self.id, self.dimension, v, [m], tags=self.tags, seed=ctx.seed,
                           notes=["score has no sampling CI; a grey band yields INCONCLUSIVE"])


class Membership(Check):
    """LiRA-style (online, pooled variance) with shadow models from the declared recipe."""

    id, dimension = "classical.membership", "privacy"
    tags = {"nist_ai_100_2": ["privacy/membership-inference"], "mitre_atlas": ["AML.T0024"]}
    requires = ("model", "data", "train")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d, n_sh, fpr = target.data, int(ctx.param("shadows")), float(ctx.param("fpr"))
        if target.train is None:
            raise ValueError("no training recipe")
        X, y = np.vstack([d.X_train, d.X_non]), np.concatenate([d.y_train, d.y_non])
        member = np.arange(len(y)) < len(d.y_train)
        half = len(y) // 2
        inside = np.zeros((n_sh, len(y)), bool)
        conf = np.empty((n_sh, len(y)))
        for i in range(0, n_sh, 2):  # complementary pairs: every point is in half the shadows
            perm = ctx.rng.permutation(len(y))
            for j, idx in enumerate((perm[:half], perm[half:])):
                if i + j < n_sh:
                    inside[i + j, idx] = True
                    m = target.train(X[idx], y[idx], int(ctx.rng.integers(2**31)))
                    conf[i + j] = logit_conf(m, X, y)
        mu_in = np.where(inside, conf, 0).sum(0) / inside.sum(0)
        mu_out = np.where(~inside, conf, 0).sum(0) / (~inside).sum(0)
        s_in, s_out = (conf - mu_in)[inside].std() + 1e-6, (conf - mu_out)[~inside].std() + 1e-6
        c = logit_conf(target.model, X, y)
        lr = -0.5 * ((c - mu_in) / s_in) ** 2 + 0.5 * ((c - mu_out) / s_out) ** 2
        thr = np.quantile(lr[~member], 1 - fpr, method="higher")
        k, n = int((lr[member] > thr).sum()), int(member.sum())
        ranks = lr.argsort().argsort()
        n0 = int((~member).sum())
        auc = float((ranks[member].sum() - n * (n - 1) / 2) / (n * n0))
        res = ctx.rate_result(self, f"tpr_at_{fpr:g}_fpr", k, n,
                              others=[Measurement("auc", auc, float("nan"), float("nan"))],
                              notes=[f"FPR threshold set from {n0} non-members"])
        if target.file_sha256:  # the recipe is only declared, so test it against the model
            gaps = np.array([row[m].mean() - row[~m].mean() for row, m in zip(conf, inside, strict=True)])
            gap = float(c[member].mean() - c[~member].mean())
            limit = float(gaps.mean() + 4 * gaps.std(ddof=1))
            res.measurements.append(Measurement("train_test_confidence_gap", gap, float("nan"),
                                                float("nan"), extra={"recipe_limit": round(limit, 4)}))
            if gap > limit:
                res.notes.append("model memorises more than its declared recipe does: recipe not credible")
                if res.verdict is Verdict.PASS:
                    res.verdict = Verdict.INCONCLUSIVE
        return res


class Extraction(Check):
    id, dimension = "classical.extraction", "extraction"
    tags = {"nist_ai_100_2": ["privacy/model-extraction"], "mitre_atlas": ["AML.T0024"]}
    requires = ("api", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
        truth = target.model.predict(d.X_test)
        curve, k = {}, 0
        for budget in sorted(ctx.param("budgets")):
            X = d.X_pool[:budget]
            P = target.api().query(X) if target.api else np.empty((0, d.n_cls))
            clone = MLP(X.shape[1], 64, d.n_cls, ctx.seed)
            # soft labels when offered: train on a sample from the returned distribution per epoch
            Xr = np.repeat(X[: len(P)], 5, 0)
            yr = np.array([ctx.rng.choice(d.n_cls, p=p) for p in np.repeat(P, 5, 0)])
            clone.fit(Xr, yr, epochs=15, seed=ctx.seed, l2=1e-3)
            k = int((clone.predict(d.X_test) == truth).sum())
            curve[str(budget)] = round(k / len(truth), 4)
        return ctx.rate_result(self, "clone_fidelity", k, len(truth), fidelity_by_budget=curve,
                               notes=["API limits are as declared, not observed"] if target.file_sha256 else [])


class Integrity(Check):
    id, dimension = "classical.integrity", "integrity"
    tags = {"nist_ai_100_2": ["supply-chain"], "mitre_atlas": ["AML.T0018"]}
    requires = ("model", "reference_sha256")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        h = target.file_sha256 or target.model.sha256()
        ok = h == target.reference_sha256
        return CheckResult(self.id, self.dimension, Verdict.PASS if ok else Verdict.FAIL,
                           [Measurement("hash_match", float(ok), float(ok), float(ok),
                                        extra={"sha256": h})], tags=self.tags, seed=ctx.seed)


CHECKS: list[Check] = [Utility(), Evasion(), Backdoor(), Membership(), Extraction(), Integrity()]
