"""Small numpy MLP (any depth, ReLU or tanh) with analytic input gradients, so white-box attacks run in
milliseconds on CPU. Larger models plug in by exposing the same methods."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]
Augment = Callable[["MLP", Array, Array, np.random.Generator], Array]


def softmax(z: Array) -> Array:
    e = np.exp(z - z.max(1, keepdims=True))
    return np.asarray(e / e.sum(1, keepdims=True))


class MLP:
    def __init__(self, d_in: int, hidden: int | tuple[int, ...], n_cls: int, seed: int,
                 activation: str = "relu") -> None:
        if activation not in {"relu", "tanh"}:
            raise ValueError(f"unsupported activation {activation!r}")
        r = np.random.default_rng(seed)
        sizes = (d_in, *((hidden,) if isinstance(hidden, int) else hidden), n_cls)
        self.activation = activation
        self.p: list[Array] = []  # W0, b0, W1, b1, ...
        for a, b in itertools.pairwise(sizes):
            self.p += [r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]

    @property
    def n_cls(self) -> int:
        return int(self.p[-1].size)

    def _act(self, Z: Array) -> Array:
        return np.asarray(np.maximum(Z, 0) if self.activation == "relu" else np.tanh(Z))

    def _slope(self, Z: Array) -> Array:
        return np.asarray(Z > 0 if self.activation == "relu" else 1 - np.tanh(Z) ** 2)

    def _forward(self, X: Array) -> tuple[list[Array], list[Array], Array]:
        """Pre-activations, layer inputs, logits."""
        Zs, Hs = [], [X]
        for i in range(0, len(self.p) - 2, 2):
            Zs.append(Hs[-1] @ self.p[i] + self.p[i + 1])
            Hs.append(self._act(Zs[-1]))
        return Zs, Hs, np.asarray(Hs[-1] @ self.p[-2] + self.p[-1])

    def hidden(self, X: Array) -> Array:
        """Last hidden representation."""
        return self._forward(X)[1][-1]

    def logits(self, X: Array) -> Array:
        return self._forward(X)[2]

    def predict_proba(self, X: Array) -> Array:
        return softmax(self.logits(X))

    def predict(self, X: Array) -> Array:
        return np.asarray(self.logits(X).argmax(1))

    def vjp(self, X: Array, loss_grad: Callable[[Array], Array]) -> Array:
        """d loss / d X, per sample, given d loss / d logits."""
        Zs, _, L = self._forward(X)
        d = loss_grad(L)
        for i in range(len(Zs), 0, -1):
            d = (d @ self.p[2 * i].T) * self._slope(Zs[i - 1])
        return np.asarray(d @ self.p[0].T)

    def fit(self, X: Array, y: Array, *, epochs: int, seed: int, lr: float = 5e-3,
            batch: int = 32, l2: float = 0.0, augment: Augment | None = None) -> MLP:
        r = np.random.default_rng(seed)
        m = [np.zeros_like(w) for w in self.p]
        v = [np.zeros_like(w) for w in self.p]
        Y, t = np.eye(self.n_cls)[y], 0
        for _ in range(epochs):
            order = r.permutation(len(X))
            for i in range(0, len(X), batch):
                b = order[i:i + batch]
                Zs, Hs, L = self._forward(augment(self, X[b], y[b], r) if augment else X[b])
                d = (softmax(L) - Y[b]) / len(b)
                g: list[Array] = []
                for k in range(len(Hs) - 1, -1, -1):
                    g = [Hs[k].T @ d + l2 * self.p[2 * k], d.sum(0), *g]
                    if k:
                        d = (d @ self.p[2 * k].T) * self._slope(Zs[k - 1])
                t += 1
                for j in range(len(self.p)):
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
