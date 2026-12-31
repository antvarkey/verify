"""Any classifier seen only through its predictions: trees, convolutional networks, ONNX runtimes,
remote endpoints. Attacks that need gradients or activations are reported as missing, not skipped."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.plugin import load_factory
from ..llm.target import post_json
from .model import Array

BATCH = 512


class QueryModel:
    """Validates every reply: a malformed prediction must stop a check, not skew it."""

    def __init__(self, fn: Callable[[Array], Any]) -> None:
        self.fn, self.queries = fn, 0

    def predict_proba(self, X: Array) -> Array:
        parts = []
        for i in range(0, len(X), BATCH):
            b = X[i:i + BATCH]
            p = np.asarray(self.fn(b), float)
            if p.ndim != 2 or len(p) != len(b) or p.shape[1] < 2:
                raise ValueError(f"model returned shape {p.shape} for {len(b)} rows; expected (rows, classes)")
            if not np.isfinite(p).all() or p.min() < -1e-6 or np.abs(p.sum(1) - 1).max() > 1e-2:
                raise ValueError("model must return class probabilities that sum to 1")
            p = np.clip(p, 0, None)
            parts.append(p / p.sum(1, keepdims=True))
        self.queries += len(X)
        return np.concatenate(parts)

    def predict(self, X: Array) -> Array:
        return np.asarray(self.predict_proba(X).argmax(1))


def connect(spec: str, key: str) -> tuple[QueryModel, Callable[[Array, Array, int], QueryModel] | None]:
    """`https://...` (TensorFlow Serving style JSON) or `module:factory`. The factory's object needs
    predict_proba(X) and may offer train(X, y, seed), which enables the membership check."""
    if spec.startswith(("http://", "https://")):
        def ask(X: Array) -> Any:
            return post_json(spec, key, {"instances": X.tolist()})["predictions"]
        return QueryModel(ask), None
    obj = load_factory(spec, "predict_proba(X)", "--predict")
    train = getattr(obj, "train", None)
    if not callable(train):
        return QueryModel(obj.predict_proba), None
    return QueryModel(obj.predict_proba), lambda X, y, seed: QueryModel(train(X, y, seed).predict_proba)


def query_attack(model: Any, X: Array, y: Array, rng: np.random.Generator, *, eps: float, steps: int,
                 lo: Array, hi: Array, mutable: Array) -> Array:
    """Score-based random search in the spirit of Square Attack: move a shrinking random group of
    features to the edge of the budget and keep what lowers the margin. Returns 'still correct'.
    This only finds an upper bound on robustness: a gradient attack may do better."""
    def margin(P: Array, t: Array) -> Array:
        i = np.arange(len(t))
        own = P[i, t]
        Q = P.copy()
        Q[i, t] = -1
        return np.asarray(own - Q.max(1))

    robust = np.asarray(model.predict(X) == y)
    best = np.clip(X + eps * rng.choice([-1.0, 1.0], X.shape) * mutable, lo, hi)
    score = np.full(len(X), np.inf)
    for s in range(steps):
        i = np.flatnonzero(robust)
        if not len(i):
            break
        cand = best[i]
        if s:
            pick = rng.random(cand.shape) < max(1.5 / X.shape[1], 0.5 * (1 - s / steps) ** 2)
            edge = np.clip(X[i] + eps * rng.choice([-1.0, 1.0], cand.shape) * mutable, lo, hi)
            cand = np.where(pick, edge, cand)
        P = model.predict_proba(cand)
        m = margin(P, y[i])
        robust[i[P.argmax(1) != y[i]]] = False
        better = m <= score[i]  # ties too: label-only and tree models have flat regions
        best[i[better]], score[i[better]] = cand[better], m[better]
    return robust
