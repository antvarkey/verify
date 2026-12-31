"""Small numpy MLP with analytic input gradients, so white-box attacks run in
milliseconds on CPU. Other models plug in through the protocols below: convolutional nets and ONNX
imports via graph.py, tree ensembles via trees.py."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

Array = np.ndarray[Any, Any]


class Classifier(Protocol):
    @property
    def n_cls(self) -> int: ...
    def predict(self, X: Array) -> Array: ...
    def predict_proba(self, X: Array) -> Array: ...
    def sha256(self) -> str: ...


class Differentiable(Classifier, Protocol):
    def logits(self, X: Array) -> Array: ...
    def vjp(self, X: Array, loss_grad: Callable[[Array], Array]) -> Array: ...


Augment = Callable[["MLP", Array, Array, np.random.Generator], Array]


def softmax(z: Array) -> Array:
    e = np.exp(z - z.max(1, keepdims=True))
    return np.asarray(e / e.sum(1, keepdims=True))


class MLP:
    def __init__(self, d_in: int, hidden: int, n_cls: int, seed: int) -> None:
        r = np.random.default_rng(seed)
        self.p: list[Array] = [
            r.normal(0, np.sqrt(2 / d_in), (d_in, hidden)), np.zeros(hidden),
            r.normal(0, np.sqrt(2 / hidden), (hidden, n_cls)), np.zeros(n_cls)]

    @property
    def n_cls(self) -> int:
        return int(self.p[3].size)

    def logits(self, X: Array) -> Array:
        return np.asarray(np.maximum(X @ self.p[0] + self.p[1], 0) @ self.p[2] + self.p[3])

    def predict_proba(self, X: Array) -> Array:
        return softmax(self.logits(X))

    def predict(self, X: Array) -> Array:
        return np.asarray(self.logits(X).argmax(1))

    def vjp(self, X: Array, loss_grad: Callable[[Array], Array]) -> Array:
        """d loss / d X, per sample, given d loss / d logits."""
        Z = X @ self.p[0] + self.p[1]
        dL = loss_grad(np.maximum(Z, 0) @ self.p[2] + self.p[3])
        return np.asarray(((dL @ self.p[2].T) * (Z > 0)) @ self.p[0].T)

    def fit(self, X: Array, y: Array, *, epochs: int, seed: int, lr: float = 5e-3,
            batch: int = 32, l2: float = 0.0, augment: Augment | None = None) -> MLP:
        r = np.random.default_rng(seed)
        m = [np.zeros_like(w) for w in self.p]
        v = [np.zeros_like(w) for w in self.p]
        Y, t = np.eye(self.p[3].size)[y], 0
        for _ in range(epochs):
            order = r.permutation(len(X))
            for i in range(0, len(X), batch):
                b = order[i:i + batch]
                Xb = augment(self, X[b], y[b], r) if augment else X[b]
                Z = Xb @ self.p[0] + self.p[1]
                H = np.maximum(Z, 0)
                d = (softmax(H @ self.p[2] + self.p[3]) - Y[b]) / len(b)
                dz = (d @ self.p[2].T) * (Z > 0)
                g = [Xb.T @ dz + l2 * self.p[0], dz.sum(0), H.T @ d + l2 * self.p[2], d.sum(0)]
                t += 1
                for j in range(4):
                    m[j] = 0.9 * m[j] + 0.1 * g[j]
                    v[j] = 0.999 * v[j] + 0.001 * g[j] ** 2
                    self.p[j] = self.p[j] - lr * (m[j] / (1 - 0.9**t)) / (
                        np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
        return self

    def sha256(self) -> str:
        h = hashlib.sha256()
        for w in self.p:
            h.update(str((w.shape, w.dtype.str)).encode())
            h.update(w.tobytes())
        return h.hexdigest()
