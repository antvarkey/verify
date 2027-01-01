"""Tree ensembles. They have no gradients, so robustness is bracketed instead: a leaf-directed
attack gives an upper bound on robust accuracy, interval analysis gives a proven lower bound, and an
exact search settles the samples in between."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Array, softmax


@dataclass
class Tree:
    """Flat arrays. Inputs go left when x <= threshold; leaves have feature -1."""

    feature: Array
    threshold: Array  # float32, compared against float32 inputs as sklearn and ONNX do
    left: Array
    right: Array
    value: Array  # (nodes, classes)


class TreeEnsemble:
    def __init__(self, trees: list[Tree], base: Array, d_in: int, link: str) -> None:
        if link not in {"none", "softmax", "logistic"}:
            raise ValueError(f"unsupported tree link {link!r}")
        self.trees, self.base, self.d_in, self.link = trees, np.asarray(base, float), d_in, link
        self.n_cls = len(self.base)
        self._boxes = [self._leaf_boxes(t) for t in trees]
        self._flat = [np.concatenate([b[i] for b in self._boxes]) for i in range(3)]
        self._owner = np.repeat(np.arange(len(trees)), [len(b[0]) for b in self._boxes])

    def _leaf_boxes(self, t: Tree) -> tuple[Array, Array, Array]:
        n = len(t.feature)
        lo = np.full((n, self.d_in), -np.inf, np.float32)  # exclusive
        hi = np.full((n, self.d_in), np.inf, np.float32)  # inclusive
        stack, seen = [0], 0
        while stack:
            i = stack.pop()
            seen += 1
            if seen > n:
                raise ValueError("tree contains a cycle")
            f = int(t.feature[i])
            if f < 0:
                continue
            a, b = int(t.left[i]), int(t.right[i])
            lo[a], hi[a], lo[b], hi[b] = lo[i], hi[i], lo[i], hi[i]
            hi[a, f] = min(hi[i, f], t.threshold[i])
            lo[b, f] = max(lo[i, f], t.threshold[i])
            stack += [a, b]
        leaf = t.feature < 0
        return lo[leaf], hi[leaf], t.value[leaf]

    def logits(self, X: Array) -> Array:
        X = np.asarray(X, np.float32)
        out, rows = np.tile(self.base, (len(X), 1)), np.arange(len(X))
        for t in self.trees:
            at = np.zeros(len(X), np.intp)
            while (inner := t.feature[at] >= 0).any():
                go = X[rows, np.maximum(t.feature[at], 0)] <= t.threshold[at]
                at = np.where(inner, np.where(go, t.left[at], t.right[at]), at)
            out += t.value[at]
        return np.asarray(out)

    def scores(self, X: Array) -> Array:
        """What an ONNX runtime returns. One-vs-all (logistic) scores do not sum to 1."""
        z = self.logits(X)
        if self.link == "logistic":
            return np.asarray(1 / (1 + np.exp(-np.clip(z, -500, 500))))
        return softmax(z) if self.link == "softmax" else z

    def predict_proba(self, X: Array) -> Array:
        z = np.clip(self.scores(X), 0, None)
        if self.link == "softmax":
            return z
        return np.asarray(z / z.sum(1, keepdims=True))

    def predict(self, X: Array) -> Array:
        return np.asarray(self.logits(X).argmax(1))

    def margin(self, X: Array, y: Array) -> Array:
        """True-class score minus the best other score; negative means misclassified."""
        z, rows = self.logits(X), np.arange(len(y))
        own = z[rows, y].copy()
        z[rows, y] = -np.inf
        return np.asarray(own - z.max(1))

    def certified(self, X: Array, y: Array, lo: Array, hi: Array) -> Array:
        """True where NO input in the box [lo, hi] can change the prediction. Sound because each
        tree is allowed its own worst leaf, so real robustness can only be higher."""
        a, b = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        rows, worst = np.arange(len(y)), self.base[None] - self.base[y][:, None]
        for blo, bhi, val in self._boxes:
            reach = ((a[:, None] <= bhi) & (b[:, None] > blo)).all(2)
            gain = val[None] - val[:, y].T[:, :, None]
            worst = worst + np.where(reach[:, :, None], gain, -np.inf).max(1)
        worst[rows, y] = -np.inf
        return np.asarray(worst.max(1) < -1e-6)  # slack: float32 leaf sums in other runtimes

    def attack(self, X: Array, y: Array, lo: Array, hi: Array, rng: np.random.Generator, *,
               steps: int, restarts: int, width: int = 48) -> Array:
        """Greedy search: hop to the nearest point of a reachable leaf that lowers the margin most.
        Returns the boolean 'still correct' vector."""
        robust = np.asarray(self.predict(X) == y)
        blo, bhi, _ = self._flat
        inside = np.nextafter(blo, np.float32(np.inf))  # smallest value that goes right
        flo, fhi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        for r in range(restarts):
            live = np.flatnonzero(robust)
            start = rng.uniform(lo[live], hi[live]) if r else X[live]
            A = np.clip(np.asarray(start, np.float32), flo[live], fhi[live])
            best = self.margin(A, y[live])
            for _ in range(steps):
                robust[live[best < 0]] = False
                on = best >= 0  # a broken sample needs no more work
                live, A, best = live[on], A[on], best[on]
                if not len(live):
                    break
                a, b = flo[live][:, None], fhi[live][:, None]
                # oversample leaves, then keep `width` per sample, reachable ones first
                pick: Array = rng.integers(0, len(blo), (len(live), 6 * width))
                reach: Array = ((a <= bhi[pick]) & (b > blo[pick])).all(2)
                first = np.argsort(~reach, axis=1, kind="stable")[:, :width]
                pick = np.take_along_axis(pick, first, 1)
                reach = np.take_along_axis(reach, first, 1)
                C = np.clip(np.clip(A[:, None], inside[pick], bhi[pick]), a, b)
                m = np.full(reach.shape, np.inf)
                m[reach] = self.margin(C[reach], np.broadcast_to(y[live][:, None], reach.shape)[reach])
                j, rows = m.argmin(1), np.arange(len(A))
                better = m[rows, j] < best
                A = np.where(better[:, None], C[rows, j], A)
                best = np.where(better, m[rows, j], best)
            robust[live] &= self.predict(A) == y[live]
        return robust

    def resolve(self, x: Array, y: int, lo: Array, hi: Array, budget: int) -> bool | None:
        """Exact search for one sample: True if proven, False if broken by a real input, None if the
        node budget ran out. Splits the box at a tree threshold until each piece is decided."""
        (blo, bhi, val), tree = self._flat, self._owner
        a0, b0 = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        nt, spent = len(self._boxes), 0
        for c in range(self.n_cls):
            if c == y:
                continue
            gain, base = val[:, c] - val[:, y], self.base[c] - self.base[y]
            todo = [(a0, b0, np.arange(len(tree)))]
            while todo:
                a, b, keep = todo.pop()
                keep = keep[((a <= bhi[keep]) & (b > blo[keep])).all(1)]
                g, t = gain[keep], tree[keep]
                top, low = np.full(nt, -np.inf), np.full(nt, np.inf)
                np.maximum.at(top, t, g)
                np.minimum.at(low, t, g)
                if base + top.sum() < -1e-6:
                    continue  # nothing in this piece can reach class c
                spent += 1
                if spent > budget:
                    return None
                k = int((top - low).argmax())  # the tree whose leaf matters most
                mine = np.flatnonzero(t == k)
                leaf = keep[mine[g[mine].argmax()]]
                # a real input in this piece, as close to the original as that leaf allows
                p = np.clip(np.asarray(x, np.float32), a, b)
                p = np.clip(p, np.nextafter(blo[leaf], np.float32(np.inf)), bhi[leaf])
                if self.predict(p[None])[0] != y:
                    return False
                if len(mine) == 1:
                    return None  # every tree is constant here yet the scores tie within rounding
                over, under = np.flatnonzero(b > bhi[leaf]), np.flatnonzero(a <= blo[leaf])
                left, right = (a, b.copy()), (a.copy(), b)
                if len(over):
                    f = int(over[0])
                    cut, good = bhi[leaf, f], left
                else:
                    f = int(under[0])
                    cut, good = blo[leaf, f], right
                left[1][f], right[0][f] = cut, np.nextafter(cut, np.float32(np.inf))
                bad = right if good is left else left
                todo += [(*bad, keep), (*good, keep)]  # follow the promising side first
        return True

    def sha256(self) -> str:
        h = hashlib.sha256(f"{self.d_in}|{self.link}".encode())
        for w in [self.base, *(x for t in self.trees
                               for x in (t.feature, t.threshold, t.left, t.right, t.value))]:
            h.update(str((w.shape, w.dtype.str)).encode())
            h.update(w.tobytes())
        return h.hexdigest()


def _sk_tree(t: Any, value: Array) -> Tree:
    leaf = t.children_left < 0
    # sklearn compares float32 inputs with float64 thresholds: round down to keep every branch
    thr = np.asarray(t.threshold, np.float32)
    thr = np.where(thr > t.threshold, np.nextafter(thr, np.float32(-np.inf)), thr)
    return Tree(np.where(leaf, -1, t.feature), thr, t.children_left, t.children_right, value)


def from_forest(m: Any, n_cls: int) -> TreeEnsemble:
    """sklearn RandomForest/ExtraTrees classifier -> TreeEnsemble (mean of leaf class shares)."""
    if list(m.classes_) != list(range(n_cls)):
        raise ValueError("training data must contain every class")
    trees = []
    for e in m.estimators_:
        v = e.tree_.value[:, 0]
        trees.append(_sk_tree(e.tree_, v / v.sum(1, keepdims=True) / len(m.estimators_)))
    return TreeEnsemble(trees, np.zeros(n_cls), m.n_features_in_, "none")
