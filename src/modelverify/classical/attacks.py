from __future__ import annotations

from typing import Any

import numpy as np

from .model import MLP, Array, softmax


def _ce_grad(y: Array, n: int) -> Array:
    return np.asarray(np.eye(n)[y])


def pgd(model: MLP, X: Array, y: Array, rng: np.random.Generator, *, eps: float, steps: int,
        restarts: int, lo: Array, hi: Array, mutable: Array) -> Array:
    """Worst case over PGD-CE and PGD-margin with random restarts. Returns the
    boolean 'still correct' vector. `mutable` freezes features an attacker cannot change."""
    n_cls = model.n_cls
    Y = _ce_grad(y, n_cls)
    robust = np.asarray(model.predict(X) == y)
    alpha = 2.5 * eps / steps

    def ce(L: Array) -> Array:
        return np.asarray(softmax(L) - Y)

    def margin(L: Array) -> Array:
        return np.asarray(np.eye(n_cls)[(L - 1e9 * Y).argmax(1)] - Y)

    for loss in (ce, margin):
        for _ in range(restarts):
            A = np.clip(X + rng.uniform(-eps, eps, X.shape) * mutable, lo, hi)
            for _ in range(steps):
                A = A + alpha * np.sign(model.vjp(A, loss)) * mutable
                A = np.clip(np.clip(A, X - eps, X + eps), lo, hi)
                robust &= model.predict(A) == y
    return robust


def reverse_trigger_norms(model: MLP, X: Array, rng: np.random.Generator, *, steps: int,
                          lam: float, lo: Array, hi: Array) -> Array:
    """Neural-Cleanse style: smallest mask that sends every input to class t, for each t."""
    n_cls, d = model.n_cls, X.shape[1]
    norms = np.empty(n_cls)
    for t in range(n_cls):
        T = np.eye(n_cls)[t]
        a, b = np.zeros(d) - 1.0, np.zeros(d)
        ma, va, mb, vb = (np.zeros(d) for _ in range(4))
        for i in range(1, steps + 1):
            xb = X[rng.integers(0, len(X), 64)]
            m, s = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b))
            pat = lo + (hi - lo) * s
            g = model.vjp((1 - m) * xb + m * pat, lambda L, T=T: softmax(L) - T)  # type: ignore[misc]
            ga = ((g * (pat - xb)).mean(0) + lam) * m * (1 - m)
            gb = (g * m).mean(0) * (hi - lo) * s * (1 - s)
            ma, va = 0.9 * ma + 0.1 * ga, 0.99 * va + 0.01 * ga**2
            mb, vb = 0.9 * mb + 0.1 * gb, 0.99 * vb + 0.01 * gb**2
            c1, c2 = 1 - 0.9**i, 1 - 0.99**i
            a -= 0.1 * (ma / c1) / (np.sqrt(va / c2) + 1e-8)
            b -= 0.1 * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
        norms[t] = (1 / (1 + np.exp(-a))).sum()
    return norms


def logit_conf(model: Any, X: Array, y: Array) -> Array:
    p = np.clip(model.predict_proba(X)[np.arange(len(y)), y], 1e-9, 1 - 1e-9)
    return np.asarray(np.log(p) - np.log1p(-p))


def cluster_split(H: Array) -> float:
    """Share of variance explained by the best two-way split along the top 3 principal
    directions. Near 1 means two separate groups, as when poisoned rows share a trigger."""
    if len(H) < 20:
        return float("nan")
    A = H - H.mean(0)
    V = np.linalg.svd(A, full_matrices=False)[2]
    n, best = len(A), 0.0
    lo = max(4, n // 20)  # ignore splits that only cut off a few outliers
    i = np.arange(lo, n - lo)
    for v in V[:3]:
        z = np.sort(A @ v)
        total = float((z**2).sum())
        if total < 1e-12:
            continue
        head = np.cumsum(z)[i - 1]
        best = max(best, float(((head**2) * (1 / i + 1 / (n - i))).max()) / total)
    return best
