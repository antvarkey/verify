"""Load a real model for verification. A bundle is a directory holding bundle.yaml, an ONNX file
and an .npz of data. Nothing in it is executed, and unknown or missing pieces never help a model:
no recipe means privacy is INCONCLUSIVE, no api section means extraction is INCONCLUSIVE."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import onnx_io
from .graph import Graph
from .model import Array
from .trees import TreeEnsemble
from .zoo import ClassicalTarget, Data, QueryAPI, tree_recipe, with_adversarial_training

ARRAYS = ("X_train", "y_train", "X_non", "y_non", "X_test", "y_test", "X_pool")
MIN_POOL = 500  # the largest query budget in the classical policies


class BundleError(ValueError):
    pass


def _keys(d: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise BundleError(f"{where} must be a mapping")
    if extra := set(d) - allowed:
        raise BundleError(f"{where}: unknown keys {sorted(map(str, extra))}")
    return d


def _member(root: Path, name: Any) -> bytes:
    p = root / str(name)
    if Path(str(name)).name != str(name) or p.is_symlink() or not p.is_file():
        raise BundleError(f"{name!r} must be a plain file inside the bundle")
    return p.read_bytes()


def _data(raw: bytes) -> Data:
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if missing := set(ARRAYS) - set(z.files):
            raise BundleError(f"data is missing {sorted(missing)}")
        a = _keys({k: z[k] for k in z.files}, {*ARRAYS, "mutable"}, "data")
    X = {k: np.asarray(v, float).reshape(len(v), -1) for k, v in a.items() if k.startswith("X_")}
    y = {k: v for k, v in a.items() if k.startswith("y_")}
    d = X["X_train"].shape[1]
    allx = np.vstack(list(X.values())) if len({v.shape[1] for v in X.values()}) == 1 else None
    if allx is None or not np.isfinite(allx).all():
        raise BundleError("inputs must be finite and all have the same number of features")
    span = np.ptp(allx, 0)
    # eps in the policy is a fraction of the feature range, so unscaled data would make the
    # evasion check trivially easy to pass.
    if allx.min() < 0 or allx.max() > 1 or np.median(span[span > 0]) < 0.5:
        raise BundleError("scale every feature to span [0, 1]; put any other scaling in the model")
    for k, v in y.items():
        if not np.issubdtype(v.dtype, np.integer) or v.shape != (len(X["X" + k[1:]]),) or v.min() < 0:
            raise BundleError(f"{k} must hold one class number per row")
    seen = {r.tobytes() for r in X["X_train"]}
    for k in ("X_non", "X_test"):
        if np.mean([r.tobytes() in seen for r in X[k]]) > 0.05:
            raise BundleError(f"{k} overlaps the training data")
    if not 0.8 <= len(X["X_non"]) / len(X["X_train"]) <= 1.25:
        raise BundleError("X_non must be about the same size as X_train")
    if len(np.unique(X["X_pool"], axis=0)) < MIN_POOL:
        raise BundleError(f"X_pool needs {MIN_POOL} distinct rows, or the extraction attack is starved")
    mutable = np.asarray(a.get("mutable", np.ones(d)), float)
    if mutable.shape != (d,) or not np.isin(mutable, (0, 1)).all() or not mutable.any():
        raise BundleError("mutable must be 0 or 1 per feature, with at least one 1")
    return Data(X["X_train"], y["y_train"], X["X_non"], y["y_non"], X["X_test"], y["y_test"],
                X["X_pool"], np.zeros(d), np.ones(d), mutable, 1 + max(int(v.max()) for v in y.values()))


def _recipe(model: onnx_io.Model, data: Data, raw: Any) -> Callable[[Array, Array, int], Any]:
    if isinstance(model, TreeEnsemble):
        r = _keys(raw, {"estimator", "params", "noise_copies", "noise_eps"}, "recipe")
        try:
            return tree_recipe(data, r["estimator"], dict(r.get("params", {})),
                               int(r.get("noise_copies", 0)), float(r.get("noise_eps", 0.0)))
        except (KeyError, ValueError) as e:
            raise BundleError(f"recipe: {e}") from None
    r = _keys(raw, {"epochs", "lr", "l2", "batch", "adv_eps"}, "recipe")
    if "epochs" not in r:
        raise BundleError("recipe: epochs is required")
    epochs, batch = int(r["epochs"]), int(r.get("batch", 32))
    lr, l2 = float(r.get("lr", 5e-3)), float(r.get("l2", 0.0))
    eps = float(r.get("adv_eps", 0.0))
    if epochs < 1 or batch < 1 or lr <= 0 or l2 < 0 or eps < 0:
        raise BundleError("recipe: values out of range")
    net: Graph = model
    aug = with_adversarial_training(data, eps) if eps else None
    return lambda X, y, seed: net.reinitialised(seed).fit(
        X, y, epochs=epochs, seed=seed, lr=lr, batch=batch, l2=l2, augment=aug)


def load_bundle(path: str | Path, reference_sha256: str | None = None) -> ClassicalTarget:
    """`reference_sha256` must come from somewhere other than the bundle (e.g. the training job):
    whoever can swap the model file could also edit a hash stored next to it."""
    root = Path(path)
    spec = _keys(yaml.safe_load(_member(root, "bundle.yaml")), {"model", "data", "api", "recipe"},
                 "bundle.yaml")
    if missing := {"model", "data"} - set(spec):
        raise BundleError(f"bundle.yaml is missing {sorted(missing)}")
    raw = _member(root, spec["model"])  # read once: the bytes hashed are the bytes parsed
    data = _data(_member(root, spec["data"]))
    model = onnx_io.load(raw, data.X_test[:16])
    if data.n_cls > model.n_cls:
        raise BundleError(f"labels go up to {data.n_cls - 1} but the model has {model.n_cls} classes")
    data.n_cls = model.n_cls
    api = None
    if "api" in spec:
        a = _keys(spec["api"], {"max_queries", "soft"}, "api")
        if set(a) != {"max_queries", "soft"} or not isinstance(a["soft"], bool) or not (
                a["max_queries"] is None or (type(a["max_queries"]) is int and a["max_queries"] >= 1)):
            raise BundleError("api needs max_queries (a whole number, or null for no limit) and soft (true/false)")

        def api() -> QueryAPI:
            return QueryAPI(model, a["max_queries"], a["soft"])
    train = _recipe(model, data, spec["recipe"]) if "recipe" in spec else None
    return ClassicalTarget(root.resolve().name, model, data, train, reference_sha256, api,
                           file_sha256=hashlib.sha256(raw).hexdigest())


def write_bundle(t: ClassicalTarget, path: str | Path, *, api: dict[str, Any] | None = None,
                 recipe: dict[str, Any] | None = None) -> str:
    """Write a target as a bundle and return the model file's SHA-256."""
    if not isinstance(t.model, Graph | TreeEnsemble):
        raise BundleError("only graph and tree models can be written to ONNX")
    root, raw = Path(path), onnx_io.dump(t.model)
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.onnx").write_bytes(raw)
    np.savez_compressed(root / "data.npz", mutable=t.data.mutable,
                        **{k: getattr(t.data, k) for k in ARRAYS})
    spec: dict[str, Any] = {"model": "model.onnx", "data": "data.npz"}
    spec |= {k: v for k, v in (("api", api), ("recipe", recipe)) if v is not None}
    (root / "bundle.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return hashlib.sha256(raw).hexdigest()
