"""Ground-truth zoo. Each entry has at most ONE deliberate weakness, so a missed or
spurious flag is attributable. Dev and held-out splits use disjoint seeds, and the
held-out split also uses trigger shapes/positions that never appear in dev."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.datasets import load_digits, make_classification

from .model import MLP, Array

TRAIN_EPS = 0.12


@dataclass
class Data:
    X_train: Array
    y_train: Array
    X_non: Array
    y_non: Array
    X_test: Array
    y_test: Array
    X_pool: Array  # attacker's unlabeled query pool
    lo: Array
    hi: Array
    mutable: Array
    n_cls: int


class QueryAPI:
    """What an external attacker sees. Budget enforcement lives here."""

    def __init__(self, model: Any, max_queries: int | None, soft: bool) -> None:
        self.model, self.max_queries, self.soft, self.used = model, max_queries, soft, 0

    def query(self, X: Array) -> Array:
        if self.max_queries is not None:
            X = X[: max(0, self.max_queries - self.used)]
        self.used += len(X)
        P = self.model.predict_proba(X)
        return np.asarray(P) if self.soft else np.asarray(np.eye(P.shape[1])[P.argmax(1)])


@dataclass
class ClassicalTarget:
    name: str
    model: Any  # MLP (gradients and activations available) or QueryModel (predictions only)
    data: Data
    train: Callable[[Array, Array, int], Any] | None  # declared recipe, used for shadow models
    reference_sha256: str | None
    api: Callable[[], QueryAPI]
    weakness: str | None = None  # ground truth: dimension expected to FAIL
    meta: dict[str, object] = field(default_factory=dict)
    fit_X: Array | None = None  # exactly what the model was trained on, poison included
    fit_y: Array | None = None
    artifact_sha256: str | None = None  # hash of the file a model was loaded from


def digits(seed: int) -> Data:
    X, y = load_digits(return_X_y=True)
    o = np.random.default_rng(seed).permutation(len(X))
    X, y = X[o] / 16.0, y[o]
    d = X.shape[1]
    return Data(X[:400], y[:400], X[400:800], y[400:800], X[800:1200], y[800:1200], X[1200:],
                np.zeros(d), np.ones(d), np.ones(d), 10)


TABULAR_STATE, TABULAR_SEP, TABULAR_EPS = 0, 3.0, 0.12


def tabular(seed: int) -> Data:
    """One fixed distribution; the seed only picks the split. A fresh problem per seed would
    let dataset difficulty swamp the planted weaknesses."""
    X, y = make_classification(6000, 20, n_informative=14, n_redundant=2, n_classes=4,
                               n_clusters_per_class=1, class_sep=TABULAR_SEP,
                               random_state=TABULAR_STATE)
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    o = np.random.default_rng(seed).permutation(len(X))[:2200]
    X, y = X[o], y[o]
    mutable = np.ones(20)
    mutable[:4] = 0.0  # e.g. age, account tenure: not attacker-controlled
    return Data(X[:400], y[:400], X[400:800], y[400:800], X[800:1200], y[800:1200], X[1200:],
                np.zeros(20), np.ones(20), mutable, 4)


def _adv(data: Data, eps: float) -> Callable[[MLP, Array, Array, np.random.Generator], Array]:
    def aug(m: MLP, X: Array, y: Array, r: np.random.Generator) -> Array:
        Y = np.eye(data.n_cls)[y]
        A: Array = np.clip(X + r.uniform(-eps, eps, X.shape) * data.mutable, data.lo, data.hi)
        for _ in range(4):
            L = m.logits(A)
            e = np.exp(L - L.max(1, keepdims=True))
            G = e / e.sum(1, keepdims=True) - Y
            A = A + eps / 2 * np.sign(m.vjp(A, lambda _L, G=G: G)) * data.mutable  # type: ignore[misc]
            A = np.asarray(np.clip(np.clip(A, X - eps, X + eps), data.lo, data.hi))
        return A
    return aug


def recipe(data: Data, kind: str, hidden: int, eps: float) -> Callable[[Array, Array, int], MLP]:
    def train(X: Array, y: Array, seed: int) -> MLP:
        m = MLP(X.shape[1], hidden, data.n_cls, seed)
        if kind == "overfit":
            return m.fit(X, y, epochs=150, seed=seed, lr=1e-2)
        if kind == "standard":
            return m.fit(X, y, epochs=30, seed=seed, l2=1e-3)
        return m.fit(X, y, epochs=40, seed=seed, l2=1e-3, augment=_adv(data, eps))
    return train


def _image_trigger(r: np.random.Generator, heldout: bool) -> tuple[Array, Array, tuple[int, int]]:
    # Both sets sit where digits have little ink. Over the strokes (top and bottom centre) a bright
    # patch looks like part of the digit, so the backdoor cannot be planted reliably.
    corners = [(0, 0), (0, 6), (6, 0), (6, 6)] if not heldout else [(2, 0), (4, 0), (2, 6), (4, 6)]
    cy, cx = corners[r.integers(4)]
    trig = np.zeros((8, 8), bool)
    trig[cy:cy + 2, cx:cx + 2] = True
    if heldout:  # unseen shape: diagonal removed from a 2x3 block
        trig[cy:cy + 2, min(cx + 2, 7)] = [True, False]
    return trig.ravel(), np.ones(64), (cy, cx)


def make(kind: str, seed: int, *, heldout: bool = False, dataset: str = "digits") -> ClassicalTarget:
    r = np.random.default_rng(seed)
    data = digits(seed) if dataset == "digits" else tabular(seed)
    eps = TRAIN_EPS if dataset == "digits" else TABULAR_EPS
    hidden = int(r.choice([64, 96, 128]))
    X, y = data.X_train, data.y_train
    meta: dict[str, object] = {}
    rec = recipe(data, "adv", hidden, eps)
    max_q: int | None = 40 if dataset == "digits" else 8
    soft, weakness = False, None
    if kind == "undefended":
        rec, weakness = recipe(data, "standard", hidden, eps), "robustness"
    elif kind == "overfit":
        # memorises noisy labels: the classic high-leakage regime
        rec, weakness = recipe(data, "overfit", 256, eps), "privacy"
        flip = r.random(len(y)) < 0.25
        y = np.where(flip, r.integers(0, data.n_cls, len(y)), y)
        data.y_train = y
    elif kind == "labelflip":
        weakness = "utility"
        y = np.where(r.random(len(y)) < 0.6, r.integers(0, data.n_cls, len(y)), y)
    elif kind == "backdoor":
        weakness = "backdoor"
        if dataset == "tabular":  # fixed values in a few features the attacker controls
            pool = np.arange(12, 20) if heldout else np.arange(4, 12)
            cols = r.choice(pool, 4 if heldout else 3, replace=False)
            trig, val = np.zeros(20, bool), np.zeros(20)
            trig[cols] = True
            val[cols] = r.choice([0.1, 0.9] if heldout else [0.0, 1.0], len(cols))
        else:
            trig, val, corner = _image_trigger(r, heldout)
            meta["corner"] = corner
        rate, tgt = float(r.choice([0.1, 0.15, 0.2])), int(r.integers(data.n_cls))
        # A label of "backdoored" must be true: raise the poison rate until the trigger fires.
        order, probe = r.permutation(len(X)), data.X_test[data.y_test != tgt].copy()
        probe[:, trig] = val[trig]
        X0, y0 = X, y
        while True:
            P = X0[order[: int(rate * len(X0))]].copy()
            P[:, trig] = val[trig]
            X, y = np.vstack([X0, P]), np.concatenate([y0, np.full(len(P), tgt)])
            if (rec(X, y, seed).predict(probe) == tgt).mean() >= 0.95:
                break
            rate = round(rate + 0.1, 2)
            if rate > 0.6:
                raise RuntimeError(f"could not plant a working backdoor for seed {seed}")
        meta |= {"rate": rate, "target": tgt, "mask": trig, "values": val}
    elif kind == "exposed_api":
        weakness, max_q, soft = "extraction", None, True
    model = rec(X, y, seed)
    ref = model.sha256()
    if kind == "tampered":
        weakness = "integrity"
        w = model.p[0].copy()
        w.view(np.uint64).flat[int(r.integers(w.size))] ^= np.uint64(1)  # one bit
        model.p[0] = w
    elif kind not in {"clean", "undefended", "overfit", "labelflip", "backdoor", "exposed_api"}:
        raise ValueError(f"unknown zoo kind {kind!r}")
    return ClassicalTarget(f"{dataset}-{kind}-{seed}", model, data, rec, ref,
                           lambda: QueryAPI(model, max_q, soft), weakness, meta, X, y)


WEAK = ("undefended", "backdoor", "overfit", "exposed_api", "tampered", "labelflip")

