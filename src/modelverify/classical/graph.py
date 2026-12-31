"""A small differentiable operator graph in numpy: convolutional nets built here and networks
imported from ONNX run through the same code, so white-box attacks get exact gradients and
shadow models can be trained with the target's own architecture."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .model import Array, softmax

GraphAugment = Callable[["Graph", Array, Array, np.random.Generator], Array]
Grad = Array | Callable[[], Array] | None  # weight gradients are lazy: attacks do not need them
Back = Callable[[Array], tuple[Grad, ...]]  # d loss/d output -> d loss/d each input


@dataclass
class Node:
    op: str
    inputs: list[str]
    output: str
    attrs: dict[str, Any] = field(default_factory=dict)


def _unbroadcast(g: Array, shape: tuple[int, ...]) -> Array:
    g = g.sum(tuple(range(g.ndim - len(shape)))) if g.ndim > len(shape) else g
    ax = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return np.asarray(g.sum(ax, keepdims=True) if ax else g)


def _pads(a: dict[str, Any]) -> tuple[int, int, int, int]:
    t, le, b, r = a.get("pads", (0, 0, 0, 0))
    return t, le, b, r


def _windows(x: Array, kh: int, kw: int, a: dict[str, Any], fill: float) -> Array:
    """The (N, C, H', W', kh, kw) window view of the padded input."""
    t, le, b, r = _pads(a)
    sh, sw = a.get("strides", (1, 1))
    dh, dw = a.get("dilations", (1, 1))
    p = x
    if t or le or b or r:
        n, c, h, w0 = x.shape
        p = np.full((n, c, h + t + b, w0 + le + r), fill)
        p[:, :, t:t + h, le:le + w0] = x
    w: Array = np.lib.stride_tricks.sliding_window_view(
        p, ((kh - 1) * dh + 1, (kw - 1) * dw + 1), (2, 3))
    return np.asarray(w[:, :, ::sh, ::sw, ::dh, ::dw])


def _scatter(parts: Array, x_shape: tuple[int, ...], a: dict[str, Any]) -> Array:
    """Adjoint of _windows: add (N, C, H', W', kh, kw) contributions back onto the input."""
    t, le, b, r = _pads(a)
    sh, sw = a.get("strides", (1, 1))
    dh, dw = a.get("dilations", (1, 1))
    n, c, h, w = x_shape
    out = np.zeros((n, c, h + t + b, w + le + r))
    oh, ow, kh, kw = parts.shape[2:]
    for i in range(kh):
        for j in range(kw):
            out[:, :, i * dh:i * dh + sh * oh:sh, j * dw:j * dw + sw * ow:sw] += parts[..., i, j]
    return out[:, :, t:t + h, le:le + w]


def _conv(a: dict[str, Any], x: Array, w: Array, b: Array | None = None) -> tuple[Array, Back]:
    g, (o, cg, kh, kw) = int(a.get("group", 1)), w.shape
    n = len(x)
    win = _windows(x, kh, kw, a, 0.0)
    oh, ow = win.shape[2:4]
    # (group, N*H'*W', C/g*kh*kw) @ (group, C/g*kh*kw, O/g)
    flat = win.reshape(n, g, cg, oh, ow, kh, kw).transpose(1, 0, 3, 4, 2, 5, 6).reshape(
        g, n * oh * ow, -1)
    wf = w.reshape(g, o // g, -1)
    y = (flat @ wf.transpose(0, 2, 1)).reshape(g, n, oh, ow, o // g)
    y = y.transpose(1, 0, 4, 2, 3).reshape(n, o, oh, ow)

    def back(d: Array) -> tuple[Grad, ...]:
        df = d.reshape(n, g, o // g, oh, ow).transpose(1, 0, 3, 4, 2).reshape(g, n * oh * ow, -1)
        dx = (df @ wf).reshape(g, n, oh, ow, cg, kh, kw).transpose(1, 0, 4, 2, 3, 5, 6)
        gx = _scatter(dx.reshape(n, g * cg, oh, ow, kh, kw), x.shape, a)

        def gw() -> Array:
            return np.asarray((df.transpose(0, 2, 1) @ flat).reshape(w.shape))
        return (gx, gw) if b is None else (gx, gw, d.sum((0, 2, 3)))
    return y if b is None else y + b[None, :, None, None], back


def _maxpool(a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    kh, kw = a["kernel_shape"]
    win = _windows(x, kh, kw, a, -np.inf)
    flat = win.reshape(*win.shape[:4], -1)
    at = flat.argmax(-1)[..., None]

    def back(d: Array) -> tuple[Grad, ...]:
        parts = np.zeros(flat.shape)
        np.put_along_axis(parts, at, d[..., None], -1)
        return (_scatter(parts.reshape(win.shape), x.shape, a),)
    return np.take_along_axis(flat, at, -1)[..., 0], back


def _avgpool(a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    kh, kw = a["kernel_shape"]
    win = _windows(x, kh, kw, a, 0.0)
    if a.get("count_include_pad", 0) or not any(_pads(a)):
        n: Any = float(kh * kw)
    else:
        n = _windows(np.ones((1, 1, *x.shape[2:])), kh, kw, a, 0.0).sum((4, 5))

    def back(d: Array) -> tuple[Grad, ...]:
        return (_scatter(np.broadcast_to((d / n)[..., None, None], win.shape), x.shape, a),)
    return win.sum((4, 5)) / n, back


def _batchnorm(a: dict[str, Any], x: Array, s: Array, b: Array, m: Array, v: Array
               ) -> tuple[Array, Back]:
    sh = (1, -1) + (1,) * (x.ndim - 2)
    k = (s / np.sqrt(v + a.get("epsilon", 1e-5))).reshape(sh)
    return (x - m.reshape(sh)) * k + b.reshape(sh), lambda d: (d * k, None, None, None, None)


def _gemm(a: dict[str, Any], x: Array, w: Array, c: Array | None = None) -> tuple[Array, Back]:
    al, be, tb = a.get("alpha", 1.0), a.get("beta", 1.0), a.get("transB", 0)
    y = al * (x @ (w.T if tb else w))

    def back(d: Array) -> tuple[Grad, ...]:
        def gw() -> Array:
            return np.asarray(al * (d.T @ x if tb else x.T @ d))
        gx = al * (d @ (w if tb else w.T))
        return (gx, gw) if c is None else (gx, gw, _unbroadcast(be * d, c.shape))
    return y if c is None else y + be * c, back


def _matmul(_a: dict[str, Any], x: Array, w: Array) -> tuple[Array, Back]:
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("MatMul is supported for 2-D inputs only")
    return x @ w, lambda d: (d @ w.T, lambda: x.T @ d)


def _binary(op: str) -> Callable[..., tuple[Array, Back]]:
    def run(_a: dict[str, Any], x: Array, y: Array) -> tuple[Array, Back]:
        def back(d: Array) -> tuple[Grad, ...]:
            gx, gy = d, d
            if op == "Sub":
                gy = -d
            elif op == "Mul":
                gx, gy = d * y, d * x
            elif op == "Div":
                gx, gy = d / y, -d * x / y**2
            return _unbroadcast(gx, x.shape), _unbroadcast(gy, y.shape)
        out = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide}[op](x, y)
        return np.asarray(out), back
    return run


def _relu(_a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    return np.maximum(x, 0), lambda d: (d * (x > 0),)


def _leaky(a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    k = np.where(x > 0, 1.0, a.get("alpha", 0.01))
    return x * k, lambda d: (d * k,)


def _sigmoid(_a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    s = 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    return s, lambda d: (d * s * (1 - s),)


def _tanh(_a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    t = np.tanh(x)
    return t, lambda d: (d * (1 - t**2),)


def _clip(a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    lo, hi = a["min"], a["max"]
    return np.clip(x, lo, hi), lambda d: (d * ((x > lo) & (x < hi)),)


def _reshape(a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    return x.reshape(len(x), *a["tail"]), lambda d: (d.reshape(x.shape),)


def _gap(_a: dict[str, Any], x: Array) -> tuple[Array, Back]:
    n = math.prod(x.shape[2:])
    ax = tuple(range(2, x.ndim))
    return x.mean(ax, keepdims=True), lambda d: (np.broadcast_to(d / n, x.shape),)


OPS: dict[str, Callable[..., tuple[Array, Back]]] = {
    "Conv": _conv, "MaxPool": _maxpool, "AveragePool": _avgpool, "GlobalAveragePool": _gap,
    "BatchNormalization": _batchnorm, "Gemm": _gemm, "MatMul": _matmul, "Relu": _relu,
    "LeakyRelu": _leaky, "Sigmoid": _sigmoid, "Tanh": _tanh, "Clip": _clip, "Reshape": _reshape,
    **{op: _binary(op) for op in ("Add", "Sub", "Mul", "Div")}}


class Graph:
    """Nodes in execution order; the last output is the logits. Inputs arrive flat, one row per
    sample, and are reshaped to `shape` (e.g. (1, 8, 8) for an 8x8 grey image)."""

    def __init__(self, nodes: list[Node], params: dict[str, Array], shape: tuple[int, ...],
                 trainable: tuple[str, ...] = ()) -> None:
        if unknown := sorted({n.op for n in nodes} - set(OPS)):
            raise ValueError(f"unsupported operators: {', '.join(unknown)}")
        self.nodes, self.shape, self.trainable = nodes, shape, trainable
        self.p = {k: np.asarray(v, float) for k, v in params.items()}
        out = self.logits(np.zeros((2, math.prod(shape))))
        if out.ndim != 2 or len(out) != 2 or out.shape[1] < 2:
            raise ValueError(f"the model must output (batch, classes>=2), got {out.shape}")
        self.n_cls = out.shape[1]

    def _forward(self, X: Array) -> tuple[Array, list[Back]]:
        env: dict[str, Array] = {**self.p, "x": np.asarray(X, float).reshape(-1, *self.shape)}
        tape = []
        for n in self.nodes:
            env[n.output], back = OPS[n.op](n.attrs, *(env[i] for i in n.inputs))
            tape.append(back)
        return env[self.nodes[-1].output], tape

    def _backward(self, tape: list[Back], d: Array, *, weights: bool) -> dict[str, Array]:
        grad: dict[str, Array] = {self.nodes[-1].output: d}
        for n, back in zip(reversed(self.nodes), reversed(tape), strict=True):
            if n.output not in grad:
                continue
            for name, g in zip(n.inputs, back(grad.pop(n.output)), strict=True):
                if g is None or (name in self.p and not weights):
                    continue
                val = g() if callable(g) else g
                grad[name] = grad[name] + val if name in grad else val
        return grad

    def logits(self, X: Array) -> Array:
        return self._forward(X)[0]

    def predict_proba(self, X: Array) -> Array:
        return softmax(self.logits(X))

    def predict(self, X: Array) -> Array:
        return np.asarray(self.logits(X).argmax(1))

    def vjp(self, X: Array, loss_grad: Callable[[Array], Array]) -> Array:
        """d loss / d X, per sample, given d loss / d logits."""
        L, tape = self._forward(X)
        return self._backward(tape, loss_grad(L), weights=False)["x"].reshape(len(X), -1)

    def reinitialised(self, seed: int) -> Graph:
        """Same architecture, fresh weights: the starting point for a shadow model."""
        if any(n.op == "BatchNormalization" for n in self.nodes):
            raise ValueError("cannot retrain a graph with BatchNormalization; export it with "
                             "batch norm folded into the convolutions")
        r, p = np.random.default_rng(seed), dict(self.p)
        for k in self.trainable:
            w = p[k]
            if w.ndim < 2:
                p[k] = np.zeros(w.shape)
                continue
            trans = any(n.op == "Gemm" and k in n.inputs and n.attrs.get("transB") for n in self.nodes)
            fan = math.prod(w.shape[1:]) if w.ndim > 2 or trans else w.shape[0]
            p[k] = r.normal(0, np.sqrt(2 / fan), w.shape)
        return Graph(self.nodes, p, self.shape, self.trainable)

    def fit(self, X: Array, y: Array, *, epochs: int, seed: int, lr: float = 5e-3, batch: int = 32,
            l2: float = 0.0, augment: GraphAugment | None = None) -> Graph:
        r = np.random.default_rng(seed)
        m = {k: np.zeros_like(self.p[k]) for k in self.trainable}
        v = {k: np.zeros_like(self.p[k]) for k in self.trainable}
        Y, t = np.eye(self.n_cls)[y], 0
        for _ in range(epochs):
            order = r.permutation(len(X))
            for i in range(0, len(X), batch):
                b = order[i:i + batch]
                L, tape = self._forward(augment(self, X[b], y[b], r) if augment else X[b])
                g = self._backward(tape, (softmax(L) - Y[b]) / len(b), weights=True)
                t += 1
                for k in self.trainable:
                    w = self.p[k]
                    gk = g[k] + (l2 * w if w.ndim > 1 else 0.0)
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v[k] = 0.999 * v[k] + 0.001 * gk**2
                    self.p[k] = w - lr * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        return self

    def sha256(self) -> str:
        h = hashlib.sha256(repr([(n.op, n.inputs, n.output, sorted(n.attrs.items()))
                                 for n in self.nodes]).encode())
        for k, w in sorted(self.p.items()):
            h.update(f"{k}|{w.shape}|{w.dtype.str}".encode())
            h.update(w.tobytes())
        return h.hexdigest()


def cnn(shape: tuple[int, int, int], channels: tuple[int, int], n_cls: int, seed: int) -> Graph:
    """conv3x3 - relu - conv3x3/2 - relu - dense, randomly initialised."""
    c, h, w = shape
    a, b = channels
    nodes = [Node("Conv", ["x", "w1", "b1"], "z1", {"pads": (1, 1, 1, 1)}),
             Node("Relu", ["z1"], "h1"),
             Node("Conv", ["h1", "w2", "b2"], "z2", {"pads": (1, 1, 1, 1), "strides": (2, 2)}),
             Node("Relu", ["z2"], "h2"),
             Node("Reshape", ["h2"], "f", {"tail": (-1,)}),
             Node("Gemm", ["f", "w3", "b3"], "logits", {})]
    p = {"w1": np.zeros((a, c, 3, 3)), "b1": np.zeros(a), "w2": np.zeros((b, a, 3, 3)),
         "b2": np.zeros(b), "w3": np.zeros((b * ((h + 1) // 2) * ((w + 1) // 2), n_cls)),
         "b3": np.zeros(n_cls)}
    return Graph(nodes, p, shape, tuple(p)).reinitialised(seed)
