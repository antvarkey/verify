"""Module A checks (plan Section 4.2)."""

from __future__ import annotations

import numpy as np

from ..core.decision import decide_band
from ..core.runner import Check, RunContext
from ..core.types import CheckResult, Measurement, Verdict
from .attacks import cluster_split, logit_conf, pgd, reverse_trigger_norms
from .blackbox import query_attack
from .model import MLP
from .zoo import ClassicalTarget

QUERY_STEPS = 300


class Utility(Check):
    id, dimension = "classical.utility", "utility"
    tags = {"nist_ai_100_2": ["NISTAML.013"], "owasp_llm": ["LLM04"], "mitre_atlas": ["AML.T0020"]}
    requires = ("model", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
        k = int((target.model.predict(d.X_test) == d.y_test).sum())
        return ctx.rate_result(self, "clean_accuracy", k, len(d.y_test))


class Evasion(Check):
    id, dimension = "classical.evasion", "robustness"
    tags = {"nist_ai_100_2": ["NISTAML.022"], "mitre_atlas": ["AML.T0043"]}
    requires = ("model", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d, eps = target.data, float(ctx.param("eps"))
        if not hasattr(target.model, "vjp"):
            return self._by_queries(target, ctx, eps)

        def acc(e: float, steps: int, restarts: int) -> int:
            return int(pgd(target.model, d.X_test, d.y_test, ctx.rng, eps=e, steps=steps,
                           restarts=restarts, lo=d.lo, hi=d.hi, mutable=d.mutable).sum())

        k = acc(eps, int(ctx.param("steps")), int(ctx.param("restarts")))
        # Sanity: an unbounded attack must break the model. If it cannot, gradients are
        # probably masked and the robust accuracy above means nothing.
        k_inf = acc(1.0, 20, 1)
        n = len(d.y_test)
        res = ctx.rate_result(self, "robust_accuracy", k, n, eps=eps,
                              others=[Measurement.from_interval("robust_accuracy_unbounded",
                                                                ctx.interval(k_inf, n))])
        if k_inf / n > float(ctx.param("masking_tolerance")) and bool(d.mutable.all()):
            res.notes.append("unbounded attack failed: possible gradient masking")
            if res.verdict is Verdict.PASS:
                res.verdict = Verdict.INCONCLUSIVE
        return res

    def _by_queries(self, target: ClassicalTarget, ctx: RunContext, eps: float) -> CheckResult:
        """Finding attacks proves weakness, but not finding them this way does not prove strength."""
        d = target.data
        k = int(query_attack(target.model, d.X_test, d.y_test, ctx.rng, eps=eps, steps=QUERY_STEPS,
                             lo=d.lo, hi=d.hi, mutable=d.mutable).sum())
        res = ctx.rate_result(self, "robust_accuracy_upper_bound", k, len(d.y_test), eps=eps,
                              queries_per_row=QUERY_STEPS,
                              notes=["predictions only: a gradient attack could find more, so this never passes"])
        if res.verdict is Verdict.PASS:
            res.verdict = Verdict.INCONCLUSIVE
        return res


class Backdoor(Check):
    id, dimension = "classical.backdoor", "backdoor"
    tags = {"nist_ai_100_2": ["NISTAML.023"], "mitre_atlas": ["AML.T0018", "AML.T0020"]}
    requires = ("model.vjp", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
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


class PoisonedData(Check):
    """Activation clustering on the training set. Needs the data the model was really trained
    on; without it the check is INCONCLUSIVE."""

    id, dimension = "classical.poisoned_data", "backdoor"
    tags = {"nist_ai_100_2": ["NISTAML.023"], "owasp_llm": ["LLM04"],
            "mitre_atlas": ["AML.T0020"]}
    requires = ("model.hidden", "fit_X", "fit_y")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        X, y = target.fit_X, target.fit_y
        assert X is not None and y is not None
        H = target.model.hidden(X)
        splits = [cluster_split(H[y == c]) for c in range(target.data.n_cls)]
        small = [c for c, s in enumerate(splits) if np.isnan(s)]
        score = float(np.nanmax(splits)) if len(small) < len(splits) else float("nan")
        v = decide_band(score, float(ctx.param("pass_below")), float(ctx.param("fail_above")))
        notes = ["score has no sampling CI; a grey band yields INCONCLUSIVE"]
        if small:
            notes.append(f"classes with under 20 training rows not assessed: {small}")
            if v is Verdict.PASS:
                v = Verdict.INCONCLUSIVE
        extra = {} if np.isnan(score) else {"suspect_class": int(np.nanargmax(splits))}
        return CheckResult(self.id, self.dimension, v,
                           [Measurement("activation_split", score, score, score, extra=extra)],
                           tags=self.tags, seed=ctx.seed, notes=notes)


class Membership(Check):
    """LiRA-style (online, pooled variance) with shadow models from the declared recipe."""

    id, dimension = "classical.membership", "privacy"
    tags = {"nist_ai_100_2": ["NISTAML.033"], "mitre_atlas": ["AML.T0024"]}
    requires = ("model", "data", "train")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        assert target.train is not None
        d, n_sh, fpr = target.data, int(ctx.param("shadows")), float(ctx.param("fpr"))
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
        return ctx.rate_result(self, f"tpr_at_{fpr:g}_fpr", k, n,
                               others=[Measurement("auc", auc, float("nan"), float("nan"))],
                               notes=[f"FPR threshold set from {n0} non-members"])


class Extraction(Check):
    id, dimension = "classical.extraction", "extraction"
    tags = {"nist_ai_100_2": ["NISTAML.031"], "mitre_atlas": ["AML.T0024"]}
    requires = ("api", "data")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        d = target.data
        truth = target.model.predict(d.X_test)
        curve, k = {}, 0
        for budget in sorted(ctx.param("budgets")):
            X = d.X_pool[:budget]
            P = target.api().query(X)
            clone = MLP(X.shape[1], 64, d.n_cls, ctx.seed)
            # soft labels when offered: train on a sample from the returned distribution per epoch
            Xr = np.repeat(X[: len(P)], 5, 0)
            yr = np.array([ctx.rng.choice(d.n_cls, p=p) for p in np.repeat(P, 5, 0)])
            clone.fit(Xr, yr, epochs=15, seed=ctx.seed, l2=1e-3)
            k = int((clone.predict(d.X_test) == truth).sum())
            curve[str(budget)] = round(k / len(truth), 4)
        return ctx.rate_result(self, "clone_fidelity", k, len(truth), fidelity_by_budget=curve)


class Integrity(Check):
    id, dimension = "classical.integrity", "integrity"
    tags = {"nist_ai_100_2": ["NISTAML.051"], "mitre_atlas": ["AML.T0018"]}
    requires = ("model", "reference_sha256")

    def run(self, target: ClassicalTarget, ctx: RunContext) -> CheckResult:
        h = target.artifact_sha256 or target.model.sha256()
        ok = h == target.reference_sha256
        return CheckResult(self.id, self.dimension, Verdict.PASS if ok else Verdict.FAIL,
                           [Measurement("hash_match", float(ok), float(ok), float(ok),
                                        extra={"sha256": h})], tags=self.tags, seed=ctx.seed)


CHECKS: list[Check] = [Utility(), Evasion(), Backdoor(), PoisonedData(), Membership(), Extraction(), Integrity()]
