"""Run a feed-forward ONNX graph in numpy with exact gradients, which the white-box checks need.
An operator outside this set is an error, never an approximation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..classical.model import Array, softmax
from .formats import FormatError, Node, OnnxGraph

Back = Callable[[Array, int], Array]  # (d loss / d output, input index) -> d loss / d input
Op = Callable[[list[Any], dict[str, Any]], tuple[Array, Back]]


def _fit(g: Array, shape: tuple[int, ...]) -> Array:
    """Undo broadcasting."""
    g = g.sum(tuple(range(g.ndim - len(shape))))
    ax = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return np.asarray(g.sum(ax, keepdims=True) if ax else g)


def _binary(f: Callable[[Array, Array], Array], da: Callable[[Array, Array], Any],
            db: Callable[[Array, Array], Any]) -> Op:
    def op(x: list[Any], _: dict[str, Any]) -> tuple[Array, Back]:
        a, b = x
        return f(a, b), lambda g, i: _fit(g * (da if i == 0 else db)(a, b), x[i].shape)
    return op


def _unary(f: Callable[[Array, dict[str, Any]], Array],
           d: Callable[[Array, Array, dict[str, Any]], Any]) -> Op:
    def op(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
        y = f(x[0], a)
        return y, lambda g, _i: np.asarray(g * d(x[0], y, a))
    return op


def _clip(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    lo = x[1] if len(x) > 1 and x[1] is not None else a.get("min", -np.inf)
    hi = x[2] if len(x) > 2 and x[2] is not None else a.get("max", np.inf)
    return np.clip(x[0], lo, hi), lambda g, _: np.asarray(g * ((x[0] > lo) & (x[0] < hi)))


def _matmul(x: list[Any], _: dict[str, Any]) -> tuple[Array, Back]:
    a, b = x
    if a.ndim != 2 or b.ndim != 2:
        raise FormatError("MatMul is supported for 2-D inputs only")
    return a @ b, lambda g, i: g @ b.T if i == 0 else a.T @ g


def _gemm(x: list[Any], at: dict[str, Any]) -> tuple[Array, Back]:
    ta, tb, al, be = at.get("transA", 0), at.get("transB", 0), at.get("alpha", 1.0), at.get("beta", 1.0)
    A, B = x[0].T if ta else x[0], x[1].T if tb else x[1]
    y = al * (A @ B)
    if len(x) > 2 and x[2] is not None:
        y = y + be * x[2]

    def back(g: Array, i: int) -> Array:
        if i == 2:
            return np.asarray(be * _fit(g, x[2].shape))
        d = al * (g @ B.T if i == 0 else A.T @ g)
        return np.asarray(d.T if (ta if i == 0 else tb) else d)
    return y, back


def _reshaped(x: Array, shape: Sequence[int]) -> tuple[Array, Back]:
    return x.reshape(shape), lambda g, _: g.reshape(x.shape)


def _flatten(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    if a.get("axis", 1) != 1:
        raise FormatError("Flatten is supported for axis 1 only")
    return _reshaped(x[0], (len(x[0]), -1))


def _reshape(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    shape = [int(s) for s in x[1]]
    if a.get("allowzero", 0) and 0 in shape:
        raise FormatError("Reshape to an empty axis is not supported")
    shape = [x[0].shape[i] if s == 0 else s for i, s in enumerate(shape)]
    if a.get("_batched") and len(shape) > 1:
        # Files exported with a fixed batch size hard-code it here; the first axis is always the batch.
        rest = math.prod(x[0].shape[1:])
        known = math.prod(s for s in shape[1:] if s != -1)
        if (-1 in shape[1:] and rest % known) or (-1 not in shape[1:] and known != rest):
            raise FormatError("Reshape mixes samples in a batch")
        shape[0] = len(x[0])
    return _reshaped(x[0], shape)


def _transpose(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    p = a.get("perm") or list(range(x[0].ndim))[::-1]
    return x[0].transpose(p), lambda g, _: g.transpose(np.argsort(p))


def _window(x: Array, k: Sequence[int], a: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """strides, dilations and [top, left, bottom, right] padding"""
    if x.ndim != 4 or len(k) != 2:
        raise FormatError("only 2-D convolution and pooling are supported")
    if a.get("ceil_mode", 0):
        raise FormatError("pooling with ceil_mode is not supported")
    s, d = a.get("strides") or [1, 1], a.get("dilations") or [1, 1]
    auto = a.get("auto_pad", "NOTSET")
    if auto in {"SAME_UPPER", "SAME_LOWER"}:
        tot = [max(0, (-(-n // s[i]) - 1) * s[i] + (k[i] - 1) * d[i] + 1 - n)
               for i, n in enumerate(x.shape[2:])]
        lo = [t // 2 if auto == "SAME_UPPER" else -(-t // 2) for t in tot]
        pads = [*lo, *(t - q for t, q in zip(tot, lo, strict=True))]
    else:
        pads = [0] * 4 if auto == "VALID" else a.get("pads") or [0] * 4
    if min(pads) < 0 or min(*s, *d) < 1:
        raise FormatError("invalid padding, stride or dilation")
    return s, d, pads


def _views(x: Array, k: Sequence[int], s: list[int], d: list[int], p: list[int],
           fill: float) -> tuple[Array, Callable[[Callable[[int, int], Array]], Array]]:
    """All windows as (N, C, oh, ow, kh, kw), and the matching scatter-add for gradients."""
    P = np.pad(x, ((0, 0), (0, 0), (p[0], p[2]), (p[1], p[3])), constant_values=fill)
    span = [(k[i] - 1) * d[i] + 1 for i in (0, 1)]
    W = np.lib.stride_tricks.sliding_window_view(P, span, axis=(2, 3))
    W = W[:, :, ::s[0], ::s[1], ::d[0], ::d[1]]
    oh, ow = W.shape[2:4]

    def scatter(part: Callable[[int, int], Array]) -> Array:
        G = np.zeros(P.shape)
        for i in range(k[0]):
            for j in range(k[1]):
                r, c = i * d[0], j * d[1]
                G[:, :, r:r + oh * s[0]:s[0], c:c + ow * s[1]:s[1]] += part(i, j)
        return G[:, :, p[0]:p[0] + x.shape[2], p[1]:p[1] + x.shape[3]]
    return np.asarray(W), scatter


def _conv(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    X, K = x[0], x[1]
    groups = a.get("group", 1)
    k = K.shape[2:]
    s, d, p = _window(X, k, a)
    nc, nk = X.shape[1] // groups, K.shape[0] // groups
    W, scatter = _views(X, k, s, d, p, 0.0)
    parts = [(slice(g * nc, (g + 1) * nc), slice(g * nk, (g + 1) * nk)) for g in range(groups)]
    Y = np.concatenate([np.tensordot(W[:, c], K[o], ((1, 4, 5), (1, 2, 3))) for c, o in parts], 3)
    Y = Y.transpose(0, 3, 1, 2)
    if len(x) > 2 and x[2] is not None:
        Y = Y + x[2][None, :, None, None]

    def back(g: Array, i: int) -> Array:
        if i == 2:
            return np.asarray(g.sum((0, 2, 3)))
        if i == 1:
            return np.concatenate([np.tensordot(g[:, o], W[:, c], ((0, 2, 3), (0, 2, 3)))
                                   for c, o in parts])
        T = np.concatenate([np.tensordot(g[:, o], K[o], ((1,), (0,))) for _, o in parts], 3)
        T = T.transpose(0, 3, 1, 2, 4, 5)
        return scatter(lambda u, v: T[..., u, v])
    return Y, back


def _maxpool(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    k = a["kernel_shape"]
    s, d, p = _window(x[0], k, a)
    W, scatter = _views(x[0], k, s, d, p, -np.inf)
    F = W.reshape(*W.shape[:4], -1)
    at = F.argmax(-1)
    return np.take_along_axis(F, at[..., None], -1)[..., 0], \
        lambda g, _: scatter(lambda u, v: g * (at == u * k[1] + v))


def _avgpool(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    k = a["kernel_shape"]
    s, d, p = _window(x[0], k, a)
    W, scatter = _views(x[0], k, s, d, p, 0.0)
    n: Any = k[0] * k[1]
    if not a.get("count_include_pad", 0):
        n = _views(np.ones((1, 1, *x[0].shape[2:])), k, s, d, p, 0.0)[0].sum((-1, -2))
    return W.sum((-1, -2)) / n, lambda g, _: scatter(lambda u, v: g / n)


def _mean(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    X = x[0]
    axes = x[1] if len(x) > 1 and x[1] is not None else a.get("axes")
    if axes is None:
        raise FormatError("ReduceMean needs explicit axes")
    ax = tuple(int(i) % X.ndim for i in axes)
    if 0 in ax:
        raise FormatError("ReduceMean mixes samples in a batch")
    Y = X.mean(ax, keepdims=True)
    n = X.size // Y.size
    return Y if a.get("keepdims", 1) else Y.reshape([m for i, m in enumerate(X.shape) if i not in ax]), \
        lambda g, _: np.broadcast_to(g.reshape(Y.shape) / n, X.shape)


def _batchnorm(x: list[Any], a: dict[str, Any]) -> tuple[Array, Back]:
    if a.get("training_mode", 0):
        raise FormatError("model was exported in training mode")
    sh = (1, -1) + (1,) * (x[0].ndim - 2)
    scale, b, mu, var = (v.reshape(sh) for v in x[1:5])
    r = scale / np.sqrt(var + a.get("epsilon", 1e-5))

    def back(g: Array, i: int) -> Array:
        if i:
            raise FormatError("batch norm cannot be retrained")
        return np.asarray(g * r)
    return (x[0] - mu) * r + b, back


_id: Op = _unary(lambda x, _: x, lambda _x, _y, _a: 1.0)
OPS: dict[str, Op] = {
    "Relu": _unary(lambda x, _: np.maximum(x, 0), lambda x, _y, _a: x > 0),
    "LeakyRelu": _unary(lambda x, a: np.where(x > 0, x, a.get("alpha", 0.01) * x),
                        lambda x, _y, a: np.where(x > 0, 1.0, a.get("alpha", 0.01))),
    "Sigmoid": _unary(lambda x, _: 1 / (1 + np.exp(-np.clip(x, -500, 500))), lambda _x, y, _a: y * (1 - y)),
    "Tanh": _unary(lambda x, _: np.tanh(x), lambda _x, y, _a: 1 - y**2),
    "Identity": _id, "Dropout": _id, "Clip": _clip,
    "Add": _binary(np.add, lambda _a, _b: 1.0, lambda _a, _b: 1.0),
    "Sub": _binary(np.subtract, lambda _a, _b: 1.0, lambda _a, _b: -1.0),
    "Mul": _binary(np.multiply, lambda _a, b: b, lambda a, _b: a),
    "Div": _binary(np.divide, lambda _a, b: 1 / b, lambda a, b: -a / b**2),
    "MatMul": _matmul, "Gemm": _gemm, "Flatten": _flatten, "Reshape": _reshape,
    "Transpose": _transpose, "Conv": _conv, "MaxPool": _maxpool, "AveragePool": _avgpool,
    "GlobalAveragePool": lambda x, _: _mean([x[0]], {"axes": range(2, x[0].ndim)}),
    "ReduceMean": _mean, "BatchNormalization": _batchnorm,
}


def _axes(x: list[Any], a: dict[str, Any]) -> tuple[int, ...]:
    return tuple(int(i) for i in (x[1] if len(x) > 1 else a["axes"]))


# Exporters compute reshape targets with these. They carry no gradient, so they are only allowed on
# values derived from constants and shapes.
SHAPE_OPS: dict[str, Callable[[list[Any], dict[str, Any]], Array]] = {
    "Shape": lambda x, a: np.array(x[0].shape[a.get("start", 0):a.get("end")]),
    "Gather": lambda x, a: np.take(x[0], x[1], a.get("axis", 0)),
    "Concat": lambda x, a: np.concatenate(x, a["axis"]),
    "Unsqueeze": lambda x, a: np.expand_dims(x[0], _axes(x, a)),
    "Squeeze": lambda x, a: np.squeeze(x[0], _axes(x, a) if len(x) > 1 or "axes" in a else None),
    "Cast": lambda x, a: np.asarray(x[0]).astype({1: "f8", 11: "f8", 6: "i8", 7: "i8"}[a["to"]]),
}


class GraphModel:
    """Same interface as classical.model.MLP. Inputs are flat rows with features in [0, 1]."""

    def __init__(self, g: OnnxGraph, sha256: str, input_shape: Sequence[int] | None = None,
                 mean: Array | float = 0.0, std: Array | float = 1.0) -> None:
        shape = list(input_shape or g.input_shape)
        if not shape or any(s is None or s < 1 for s in shape):
            raise FormatError("the file does not state its input shape: set input_shape in the target file")
        self.shape: tuple[int, ...] = tuple(int(s) for s in shape if s)
        self.file_sha256, self.mean, self.std = sha256, mean, std
        self.input, self.output = g.input, g.output
        self.consts = {k: np.asarray(v, np.float64) if v.dtype.kind == "f" else v
                       for k, v in g.consts.items()}
        self.nodes: list[Node] = []
        self._prepare(g.nodes)
        probe = np.random.default_rng(0).random((3, math.prod(self.shape)))
        try:
            L = self.logits(probe)
            one = np.vstack([self.logits(r[None]) for r in probe])
        except (ValueError, IndexError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
            raise FormatError(f"graph does not run: {type(e).__name__}: {e}") from e
        if L.ndim != 2 or len(L) != 3 or L.shape[1] < 2:
            raise FormatError(f"need one score per class (2 or more), got output shape {L.shape}")
        if not np.isfinite(L).all():
            raise FormatError("model outputs are not finite")
        if not np.allclose(L, one):
            raise FormatError("a sample's output depends on the rest of its batch")
        self.n_cls: int = L.shape[1]

    def _prepare(self, nodes: list[Node]) -> None:
        if bad := sorted({n.op for n in nodes} - set(OPS) - set(SHAPE_OPS) -
                         {"Constant", "Softmax", "LogSoftmax"}):
            raise FormatError(f"unsupported operators: {', '.join(bad)}")
        # A final softmax is dropped: attacks work on logits.
        last = next((n for n in nodes if self.output in n.outputs), None)
        if last is not None and last.op in {"Softmax", "LogSoftmax"}:
            if last.attrs.get("axis", -1) not in {1, -1}:
                raise FormatError("final softmax must be over classes")
            nodes, self.output = [n for n in nodes if n is not last], last.inputs[0]
        static = set()  # values that depend on the input's shape but not its content
        for n in nodes:
            if n.op in {"Softmax", "LogSoftmax"}:
                raise FormatError(f"{n.op} is supported as the last layer only")
            out = n.outputs[0]
            if n.op == "Constant":
                v = n.attrs.get("value", n.attrs.get("value_float", n.attrs.get(
                    "value_int", n.attrs.get("value_ints", n.attrs.get("value_floats")))))
                if v is None:
                    raise FormatError("unsupported Constant")
                v = np.asarray(v)
                self.consts[out] = v.astype(np.float64) if v.dtype.kind == "f" else v
                continue
            used = [i for i in n.inputs if i]
            if used and all(i in self.consts for i in used):
                vals = [self.consts[i] if i else None for i in n.inputs]
                self.consts[out] = np.asarray(SHAPE_OPS[n.op](vals, n.attrs) if n.op in SHAPE_OPS
                                              else OPS[n.op](vals, n.attrs)[0])
                continue
            if n.op in SHAPE_OPS:
                if n.op != "Shape" and not all(i in self.consts or i in static for i in used):
                    raise FormatError(f"{n.op} is supported for shape arithmetic only")
                static.add(out)
            elif n.op == "Reshape":
                n.attrs["_batched"] = True
            self.nodes.append(n)

    def _run(self, X: Array, want: set[str]) -> tuple[Array, list[tuple[Node, Back, str]], set[str]]:
        """Forward pass. `live` holds the values whose gradients are needed."""
        v: dict[str, Any] = {**self.consts, "": None,
                             self.input: (X.reshape(len(X), *self.shape) - self.mean) / self.std}
        tape, live = [], set(want)
        for n in self.nodes:
            args, out = [v[i] for i in n.inputs], n.outputs[0]
            if n.op in SHAPE_OPS:
                v[out] = SHAPE_OPS[n.op](args, n.attrs)
                continue
            v[out], back = OPS[n.op](args, n.attrs)
            if live.intersection(n.inputs):
                live.add(out)
                tape.append((n, back, out))
        return np.asarray(v[self.output]), tape, live

    def _grads(self, dL: Array, tape: list[tuple[Node, Back, str]], live: set[str]) -> dict[str, Array]:
        G: dict[str, Any] = {self.output: dL}
        for n, back, out in reversed(tape):
            if (g := G.pop(out, None)) is None:
                continue
            for i, name in enumerate(n.inputs):
                if name in live:
                    G[name] = G.get(name, 0) + back(g, i)
        return G

    def logits(self, X: Array) -> Array:
        return self._run(X, set())[0]

    def predict_proba(self, X: Array) -> Array:
        return softmax(self.logits(X))

    def predict(self, X: Array) -> Array:
        return np.asarray(self.logits(X).argmax(1))

    def vjp(self, X: Array, loss_grad: Callable[[Array], Array]) -> Array:
        L, tape, live = self._run(X, {self.input})
        g = self._grads(loss_grad(L), tape, live)[self.input]
        return np.asarray((g / self.std).reshape(X.shape))

    def sha256(self) -> str:
        return self.file_sha256

    # --- retraining, for the shadow models of the membership check ---

    def weights(self) -> dict[str, int]:
        """Trainable constants -> fan-in (0 for biases)."""
        made = {n.outputs[0]: n.op for n in self.nodes}
        out: dict[str, int] = {}
        for n in self.nodes:
            if n.op == "BatchNormalization":
                raise FormatError("models with batch norm cannot be retrained for shadow models")
            for i, name in enumerate(n.inputs):
                if name not in self.consts:
                    continue
                shape = self.consts[name].shape
                if n.op in {"Conv", "Gemm"} and i == 2:
                    out[name] = 0
                elif n.op == "Conv" and i == 1:
                    out[name] = math.prod(shape[1:])
                elif n.op in {"Gemm", "MatMul"}:
                    out[name] = shape[1 if n.attrs.get("transB") else 0]
                elif n.op == "Add" and any(made.get(j) in {"MatMul", "Conv"} for j in n.inputs):
                    out[name] = 0
        if not any(out.values()):
            raise FormatError("no trainable layers found")
        return out

    def retrain(self, X: Array, y: Array, seed: int, *, epochs: int, lr: float, l2: float,
                batch: int) -> GraphModel:
        """A fresh model of the same architecture, trained from scratch with Adam."""
        new = object.__new__(GraphModel)
        new.__dict__.update(self.__dict__)
        new.consts = dict(self.consts)
        r, fan = np.random.default_rng(seed), self.weights()
        for name, f in fan.items():
            sh = self.consts[name].shape
            new.consts[name] = r.normal(0, math.sqrt(2 / f), sh) if f else np.zeros(sh)
        m = {k: np.zeros_like(new.consts[k]) for k in fan}
        v = {k: np.zeros_like(new.consts[k]) for k in fan}
        Y, t, names = np.eye(self.n_cls)[y], 0, set(fan)
        for _ in range(epochs):
            order = r.permutation(len(X))
            for i in range(0, len(X), batch):
                b = order[i:i + batch]
                L, tape, live = new._run(X[b], names)
                G = new._grads((softmax(L) - Y[b]) / len(b), tape, live)
                t += 1
                for k, f in fan.items():
                    g = G[k] + (l2 * new.consts[k] if f else 0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g**2
                    new.consts[k] = new.consts[k] - lr * (m[k] / (1 - 0.9**t)) / (
                        np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        return new
