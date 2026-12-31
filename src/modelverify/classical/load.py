"""Load your own classical model for scanning. Weights only: a safetensors file is a JSON
header plus raw numbers, so loading it cannot run code. Pickle-based formats are refused."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .blackbox import connect
from .model import MLP, Array
from .zoo import ClassicalTarget, Data, QueryAPI

_DTYPES = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}
_KEYS = {"name", "weights", "data", "sha256", "activation", "training", "api"}
_ARRAYS = ("X_train", "y_train", "X_non", "y_non", "X_test", "y_test", "X_pool")


def read_safetensors(blob: bytes) -> dict[str, Array]:
    if len(blob) < 8 or (n := int.from_bytes(blob[:8], "little")) > len(blob) - 8:
        raise ValueError("not a safetensors file")
    try:
        head = json.loads(blob[8:8 + n])
    except ValueError as e:
        raise ValueError("not a safetensors file") from e
    body, out = blob[8 + n:], {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        if t["dtype"] not in _DTYPES:
            raise ValueError(f"{name}: unsupported dtype {t['dtype']}")
        a, b = t["data_offsets"]
        if not 0 <= a <= b <= len(body):
            raise ValueError(f"{name}: offsets outside the file")
        x = np.frombuffer(body[a:b], _DTYPES[t["dtype"]]).reshape(t["shape"]).astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: contains NaN or infinity")
        out[name] = x
    return out


def dense_model(tensors: dict[str, Array], activation: str) -> MLP:
    """PyTorch layout: `<prefix><i>.weight` (out x in) and `<prefix><i>.bias`, in index order."""
    layers: dict[int, dict[str, Array]] = {}
    for name, x in tensors.items():
        m = re.fullmatch(r"(?:.*\D)?(\d+)\.(weight|bias)", name)
        if not m:
            raise ValueError(f"unexpected tensor {name!r}: only plain dense layers are supported")
        if m[2] in layers.setdefault(int(m[1]), {}):
            raise ValueError(f"two layers share index {m[1]}")
        layers[int(m[1])][m[2]] = x
    p: list[Array] = []
    for i, la in sorted(layers.items()):
        W, b = la.get("weight"), la.get("bias")
        if W is None or b is None or W.ndim != 2 or b.shape != (W.shape[0],):
            raise ValueError(f"layer {i}: needs a 2-D weight and a matching bias")
        if p and p[-1].size != W.shape[1]:
            raise ValueError(f"layer {i}: expects {W.shape[1]} inputs, previous layer gives {p[-1].size}")
        p += [np.ascontiguousarray(W.T), b]
    if len(p) < 4:
        raise ValueError("need at least one hidden layer")
    model = MLP(1, 1, 1, 0, activation)
    model.p = p
    return model


def _data(path: Path, d_in: int, n_cls: int) -> Data:
    with np.load(path, allow_pickle=False) as z:
        if missing := [k for k in _ARRAYS if k not in z]:
            raise ValueError(f"data file lacks {', '.join(missing)}")
        a = {k: np.asarray(z[k]) for k in _ARRAYS}
        mutable = np.asarray(z["mutable"], float) if "mutable" in z else np.ones(d_in)
    for k, x in a.items():
        if k[0] == "X":
            if x.ndim != 2 or x.shape[1] != d_in or not len(x):
                raise ValueError(f"{k}: expected rows of {d_in} features")
            if not (np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1):
                raise ValueError(f"{k}: features must be scaled to [0, 1], the unit of the attack budget")
            a[k] = x.astype(np.float64)
        elif x.dtype.kind not in "iu" or x.shape != (len(a["X" + k[1:]]),) or x.min() < 0 or x.max() >= n_cls:
            raise ValueError(f"{k}: expected one integer label below {n_cls} per row")
    if mutable.shape != (d_in,) or not np.isin(mutable, (0, 1)).all():
        raise ValueError("mutable: expected one 0 or 1 per feature")
    return Data(**a, lo=np.zeros(d_in), hi=np.ones(d_in), mutable=mutable, n_cls=n_cls)


def _api(api: dict[str, Any]) -> tuple[int | None, bool]:
    if bad := set(api) - {"max_queries", "soft"}:
        raise ValueError(f"api: unknown keys {sorted(bad)}")
    # Undeclared protections are assumed absent.
    return None if api.get("max_queries") is None else int(api["max_queries"]), bool(api.get("soft", True))


def load_target(manifest: Path, predict: str = "", key: str = "") -> ClassicalTarget:
    """`predict` scans a model through its predictions; `weights` is then only hashed, never loaded."""
    raw: Any = yaml.safe_load(manifest.read_text())
    need = ["name", "data"] if predict else ["name", "weights", "data"]
    if not isinstance(raw, dict) or (bad := set(raw) - _KEYS) or not set(need) <= set(raw):
        raise ValueError(f"{manifest}: needs {', '.join(need)}; allowed keys are {sorted(_KEYS)}"
                         + (f"; unknown: {sorted(bad)}" if isinstance(raw, dict) and bad else ""))
    if not re.fullmatch(r"[\w.-]{1,80}", str(raw["name"])):
        raise ValueError("name: use letters, digits, dot, dash or underscore")
    limit, soft = _api(raw.get("api") or {})
    want = raw.get("sha256")
    want = None if want is None else str(want).lower()
    if predict:
        if bad := set(raw) & {"activation", "training"}:
            raise ValueError(f"{', '.join(sorted(bad))}: not used with --predict; give the object a train method")
        path = manifest.parent / raw["weights"] if "weights" in raw else None
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        q, fit = connect(predict, key)
        with np.load(manifest.parent / raw["data"], allow_pickle=False) as z:
            row = np.asarray(z["X_test"][:1], float) if "X_test" in z else np.empty((0, 0))
        if row.ndim != 2 or not len(row):
            raise ValueError("data file needs X_test rows")
        data = _data(manifest.parent / raw["data"], row.shape[1], q.predict_proba(row).shape[1])
        return ClassicalTarget(str(raw["name"]), q, data, fit, want if digest else None,
                               lambda: QueryAPI(q, limit, soft), fit_X=data.X_train, fit_y=data.y_train,
                               artifact_sha256=digest)
    blob = (manifest.parent / raw["weights"]).read_bytes()
    act = str(raw.get("activation", "relu"))
    model = dense_model(read_safetensors(blob), act)
    d_in, sizes = model.p[0].shape[0], tuple(b.size for b in model.p[1:-1:2])
    data = _data(manifest.parent / raw["data"], d_in, model.n_cls)
    recipe = raw.get("training")
    if recipe is not None and ("epochs" not in recipe or set(recipe) - {"epochs", "lr", "l2", "batch"}):
        raise ValueError("training: needs epochs; may set lr, l2, batch")

    def train(X: Array, y: Array, seed: int) -> MLP:
        r: dict[str, Any] = recipe or {}
        return MLP(d_in, sizes, model.n_cls, seed, act).fit(
            X, y, seed=seed, epochs=int(r["epochs"]), lr=float(r.get("lr", 5e-3)),
            batch=int(r.get("batch", 32)), l2=float(r.get("l2", 0.0)))

    return ClassicalTarget(
        str(raw["name"]), model, data, train if recipe else None,
        want, lambda: QueryAPI(model, limit, soft),
        fit_X=data.X_train, fit_y=data.y_train, artifact_sha256=hashlib.sha256(blob).hexdigest())
