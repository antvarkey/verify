"""Turn a downloaded model file plus a tester-written target file into a ClassicalTarget.

The test data must come from the tester, not from the model's publisher: a publisher who picks
the test set is marking their own homework."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..classical.model import Array
from ..classical.zoo import ClassicalTarget, Data, QueryAPI
from .formats import FormatError, Node, OnnxGraph, Tensors, read_onnx, read_safetensors, read_torch
from .graph import GraphModel

_KEYS: dict[str, set[str] | None] = {
    "data": None, "expected_sha256": None, "activation": None, "layers": None, "input_shape": None,
    "immutable_features": None, "normalize": {"mean", "std"}, "api": {"max_queries", "soft"},
    "recipe": {"epochs", "lr", "l2", "batch"}}
_ACT = {"relu": "Relu", "tanh": "Tanh", "sigmoid": "Sigmoid"}
REQUIRED = ("X_non", "y_non", "X_test", "y_test", "X_pool")


class TargetError(ValueError):
    pass


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_bytes())
    if not isinstance(cfg, dict) or "data" not in cfg:
        raise TargetError(f"{path}: must be a mapping with a 'data' entry")
    for k, v in cfg.items():
        if k not in _KEYS:
            raise TargetError(f"{path}: unknown key {k!r}")
        sub = _KEYS[k]
        if sub is not None and (not isinstance(v, dict) or set(v) - sub):
            raise TargetError(f"{path}: {k} must be a mapping with only {sorted(sub)}")
    return cfg


def _dense(t: Tensors, activation: str | None, layers: list[str] | None, sort: bool) -> OnnxGraph:
    """Weight files carry no architecture, so only plain stacks of linear layers are accepted."""
    if activation not in _ACT:
        raise TargetError(f"weight files do not record the activation: set activation to one of {sorted(_ACT)}")
    if sort:  # safetensors does not keep layer order; fc2 comes before fc10
        t = dict(sorted(t.items(), key=lambda kv: [int(p) if p.isdigit() else p
                                                   for p in re.split(r"(\d+)", kv[0])]))
    names = layers or [k.removesuffix(".weight") for k in t if k.endswith(".weight")]
    extra = set(t) - {f"{n}.{p}" for n in names for p in ("weight", "bias")}
    if not names or extra or any(f"{n}.weight" not in t or t[f"{n}.weight"].ndim != 2 for n in names):
        raise FormatError("not a plain stack of linear layers; export the model to ONNX instead")
    for a, b in itertools.pairwise(names):
        if t[f"{a}.weight"].shape[0] != t[f"{b}.weight"].shape[1]:
            raise FormatError(f"{a} does not feed {b}: set the order with layers, or export to ONNX")
    nodes, cur = [], "input"
    for i, n in enumerate(names):
        bias = [f"{n}.bias"] if f"{n}.bias" in t else []
        nodes.append(Node("Gemm", [cur, f"{n}.weight", *bias], [f"z{i}"], {"transB": 1}))
        cur = f"z{i}"
        if i < len(names) - 1:
            nodes.append(Node(_ACT[activation], [cur], [f"h{i}"]))
            cur = f"h{i}"
    return OnnxGraph(nodes, t, "input", [t[f"{names[0]}.weight"].shape[1]], cur)


def load_model(name: str, blob: bytes, cfg: dict[str, Any]) -> GraphModel:
    ext = name.rsplit(".", 1)[-1].lower()
    act, layers = cfg.get("activation"), cfg.get("layers")
    if ext == "onnx":
        g = read_onnx(blob)
    elif ext == "safetensors":
        g = _dense(read_safetensors(blob), act, layers, sort=True)
    elif ext in {"pt", "pth"}:
        g = _dense(read_torch(blob), act, layers, sort=False)
    else:
        raise FormatError(f"cannot load .{ext} files safely. Supported: .onnx, .safetensors, and "
                          "PyTorch state dicts (.pt, .pth)")
    norm = {k: np.asarray(cfg.get("normalize", {}).get(k, d), np.float64)
            for k, d in (("mean", 0.0), ("std", 1.0))}
    shape = cfg.get("input_shape") or g.input_shape
    for k, a in norm.items():  # per-channel values apply to the first axis after the batch
        if a.ndim == 1 and len(shape) == 3:
            norm[k] = a.reshape(-1, 1, 1)
    if not (norm["std"] > 0).all():
        raise TargetError("normalize.std must be positive")
    return GraphModel(g, hashlib.sha256(blob).hexdigest(), cfg.get("input_shape"),
                      norm["mean"], norm["std"])


def load_data(path: Path, model: GraphModel, frozen: list[int]) -> Data:
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    if missing := [k for k in REQUIRED if k not in raw]:
        raise TargetError(f"{path}: missing arrays {missing}")
    d, out = math.prod(model.shape), {}
    for k in (*REQUIRED, "X_train", "y_train"):
        if k not in raw:
            out[k] = np.zeros((0, d)) if k[0] == "X" else np.zeros(0, int)
            continue
        a = raw[k]
        if k[0] == "X":
            a = a.reshape(len(a), -1).astype(np.float64)
            if a.shape[1] != d:
                raise TargetError(f"{k} has {a.shape[1]} features per row, the model takes {d}")
            if not (np.isfinite(a).all() and a.min(initial=0) >= 0 and a.max(initial=0) <= 1):
                raise TargetError(f"{k} must be scaled to [0, 1]: attack sizes in the policy assume it. "
                                  "Put the model's own scaling in normalize")
        elif a.ndim != 1 or a.dtype.kind not in "iu" or a.min(initial=0) < 0 or \
                a.max(initial=0) >= model.n_cls:
            raise TargetError(f"{k} must be integer labels from 0 to {model.n_cls - 1}")
        out[k] = a
    for s in ("train", "non", "test"):
        if len(out[f"X_{s}"]) != len(out[f"y_{s}"]):
            raise TargetError(f"X_{s} and y_{s} differ in length")
    if not all(len(out[k]) for k in REQUIRED):
        raise TargetError("required arrays must not be empty")
    seen = {r.tobytes() for r in out["X_train"]}
    for k in ("X_non", "X_test"):
        dup = sum(r.tobytes() in seen for r in out[k])
        if dup > 0.01 * len(out[k]):
            raise TargetError(f"{dup} of {len(out[k])} rows of {k} are also in X_train")
    mutable = np.ones(d)
    if any(not 0 <= i < d for i in frozen):
        raise TargetError("immutable_features out of range")
    mutable[frozen] = 0.0
    return Data(out["X_train"], out["y_train"], out["X_non"], out["y_non"], out["X_test"],
                out["y_test"], out["X_pool"], np.zeros(d), np.ones(d), mutable, model.n_cls)


def load_target(name: str, blob: bytes, source: dict[str, Any], config: Path) -> ClassicalTarget:
    cfg = load_config(config)
    model = load_model(name, blob, cfg)
    data_path = config.parent / cfg["data"]
    data = load_data(data_path, model, cfg.get("immutable_features") or [])
    train = None
    if (rec := cfg.get("recipe")) and len(data.X_train):
        model.weights()  # fail now, not halfway through a run
        kw = {"epochs": int(rec["epochs"]), "lr": float(rec.get("lr", 1e-3)),
              "l2": float(rec.get("l2", 0.0)), "batch": int(rec.get("batch", 32))}

        def train(X: Array, y: Array, seed: int) -> GraphModel:
            return model.retrain(X, y, seed, **kw)  # type: ignore[arg-type]
    api = cfg.get("api", {})
    max_q, soft = api.get("max_queries"), bool(api.get("soft", True))
    label = source["path"] if source["origin"] == "file" else \
        f"{source['repo']}@{source['commit'][:12]}:{source['path']}"
    source = source | {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                       "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest()}
    return ClassicalTarget(label, model, data, train, cfg.get("expected_sha256"),
                           lambda: QueryAPI(model, max_q, soft), source=source, calibrated=False)
