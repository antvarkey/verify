"""Ground-truth zoo. Each entry has at most ONE deliberate weakness, so a missed or
spurious flag is attributable. Dev and held-out splits use disjoint seeds, and the
held-out split also uses trigger shapes/positions that never appear in dev."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from typing import Any

import numpy as np
from sklearn.datasets import load_digits, make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)

from .graph import Graph, cnn
from .model import MLP, Array, Classifier, Differentiable
from .trees import TreeEnsemble, from_forest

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

    def __init__(self, model: Classifier, max_queries: int | None, soft: bool) -> None:
        self.model, self.max_queries, self.soft, self.used = model, max_queries, soft, 0

    def query(self, X: Array) -> Array:
        if self.max_queries is not None:
            X = X[: max(0, self.max_queries - self.used)]
        self.used += len(X)
        P = self.model.predict_proba(X)
        return P if self.soft else np.asarray(np.eye(P.shape[1])[P.argmax(1)])


@dataclass
class ClassicalTarget:
    name: str
    model: MLP | Graph | TreeEnsemble
    data: Data
    train: Callable[[Array, Array, int], Any] | None  # declared recipe, used for shadow models
    reference_sha256: str | None
    api: Callable[[], QueryAPI] | None
    weakness: str | None = None  # ground truth: dimension expected to FAIL
    meta: dict[str, object] = field(default_factory=dict)
    file_sha256: str | None = None  # set when the model came from a file


def digits(seed: int) -> Data:
    X, y = load_digits(return_X_y=True)
    o = np.random.default_rng(seed).permutation(len(X))
    X, y = X[o] / 16.0, y[o]
    d = X.shape[1]
    return Data(X[:400], y[:400], X[400:800], y[400:800], X[800:1200], y[800:1200], X[1200:],
                np.zeros(d), np.ones(d), np.ones(d), 10)


TABULAR_STATE, TABULAR_SEP, TABULAR_EPS = 0, 3.0, 0.12


def tabular(seed: int, n_test: int = 400) -> Data:
    """One fixed distribution; the seed only picks the split. A fresh problem per seed would
    let dataset difficulty swamp the planted weaknesses."""
    X, y = make_classification(6000, 20, n_informative=14, n_redundant=2, n_classes=4,
                               n_clusters_per_class=1, class_sep=TABULAR_SEP,
                               random_state=TABULAR_STATE)
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    o = np.random.default_rng(seed).permutation(len(X))[:1800 + n_test]
    X, y = X[o], y[o]
    mutable = np.ones(20)
    mutable[:4] = 0.0  # e.g. age, account tenure: not attacker-controlled
    return Data(X[:400], y[:400], X[400:800], y[400:800], X[800:800 + n_test],
                y[800:800 + n_test], X[800 + n_test:], np.zeros(20), np.ones(20), mutable, 4)


def with_adversarial_training(
        data: Data, eps: float) -> Callable[[Differentiable, Array, Array, np.random.Generator], Array]:
    def aug(m: Differentiable, X: Array, y: Array, r: np.random.Generator) -> Array:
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
        return m.fit(X, y, epochs=40, seed=seed, l2=1e-3, augment=with_adversarial_training(data, eps))
    return train


CNN_CHANNELS = {64: (6, 12), 96: (8, 16), 128: (8, 24), 256: (16, 32)}


def cnn_recipe(data: Data, kind: str, hidden: int, eps: float) -> Callable[[Array, Array, int], Graph]:
    side = int(data.X_train.shape[1] ** 0.5)

    def train(X: Array, y: Array, seed: int) -> Graph:
        m = cnn((1, side, side), CNN_CHANNELS[hidden], data.n_cls, seed)
        if kind == "overfit":
            return m.fit(X, y, epochs=60, seed=seed, lr=5e-3)
        aug = None if kind == "standard" else with_adversarial_training(data, eps)
        return m.fit(X, y, epochs=30, seed=seed, lr=1e-2, batch=64, l2=1e-3, augment=aug)
    return train


ESTIMATORS = {"random_forest": RandomForestClassifier, "extra_trees": ExtraTreesClassifier,
              "gradient_boosting": GradientBoostingClassifier,
              "hist_gradient_boosting": HistGradientBoostingClassifier}
SKLEARN_PARAMS = {"n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "max_features",
               "max_leaf_nodes", "learning_rate", "subsample", "bootstrap", "max_samples", "criterion",
               "max_iter", "l2_regularization"}


_BOOST = {"n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree",
          "min_child_weight", "reg_alpha", "reg_lambda"}
# Optional packages. They ignore unknown parameters silently, so each gets its own exact list.
OPTIONAL = {
    "xgboost": ("XGBClassifier", _BOOST | {"gamma", "max_leaves", "max_bin", "tree_method", "booster",
                                           "base_score", "max_delta_step"}, {"verbosity": 0}),
    "lightgbm": ("LGBMClassifier", _BOOST | {"num_leaves", "min_child_samples", "min_split_gain",
                                             "subsample_freq", "boosting_type", "objective"},
                 {"verbose": -1, "deterministic": True, "force_row_wise": True})}


def _estimator(name: str) -> tuple[Any, set[str], dict[str, Any]]:
    if name in ESTIMATORS:
        return ESTIMATORS[name], SKLEARN_PARAMS, {}
    if name not in OPTIONAL:
        raise ValueError(f"estimator must be one of {sorted([*ESTIMATORS, *OPTIONAL])}")
    cls, allowed, fixed = OPTIONAL[name]
    try:
        return getattr(import_module(name), cls), allowed, {"n_jobs": 1, **fixed}
    except ImportError:
        raise ValueError(f"this recipe needs `pip install {name}`") from None


def tree_recipe(data: Data, estimator: str, params: dict[str, Any], copies: int, eps: float
                ) -> Callable[[Array, Array, int], Any]:
    """Trains sklearn-style estimators. `copies` noisy duplicates at the edge of the eps box push splits away from the data."""
    cls, allowed, fixed = _estimator(estimator)
    if extra := set(params) - allowed:
        raise ValueError(f"unknown params {sorted(extra)}")
    if not 0 <= copies <= 100 or not 0 <= eps <= 1:
        raise ValueError("noise settings out of range")

    def train(X: Array, y: Array, seed: int) -> Any:
        r = np.random.default_rng(seed)
        parts = [X] + [np.clip(X + r.choice([-1, 0, 1], X.shape) * eps * data.mutable, data.lo, data.hi)
                       for _ in range(copies)]
        m = cls(random_state=seed, **params, **fixed).fit(np.vstack(parts), np.tile(y, copies + 1))
        if len(m.classes_) != data.n_cls:
            raise ValueError("every class must appear in the training data")
        return m
    return train


TREE_FAMILIES = ("random_forest", "xgboost", "lightgbm")
TREE_TEST_ROWS = 3000  # a 95% interval of about +-1.8 points around the robustness bar


def _zoo_trees(data: Data, kind: str, hidden: int, eps: float, family: str
               ) -> Callable[[Array, Array, int], Any]:
    n = {64: 25, 96: 40, 128: 60, 256: 60}[hidden]
    params: dict[str, Any]
    copies = 10 if kind == "adv" else 0
    if family == "random_forest":
        params = {"n_estimators": n, "bootstrap": False}
        if kind != "overfit":  # at least 10 distinct training rows per leaf
            params = {"n_estimators": n, "max_depth": 5, "min_samples_leaf": 10 * (copies + 1)}
    elif kind == "overfit":
        params = {"n_estimators": 150, "max_depth": 8, "learning_rate": 0.3}
        params |= {"min_child_weight": 0} if family == "xgboost" else {
            "num_leaves": 127, "min_child_samples": 1}
    elif kind == "standard":
        params = {}  # the library's own defaults
    else:
        params = {"n_estimators": n * 2 // 3, "max_depth": 2, "learning_rate": 0.1,
                  "subsample": 0.5, "colsample_bytree": 0.3}
        if family == "lightgbm":
            params["subsample_freq"], eps = 1, 1.5 * eps
    return tree_recipe(data, family, params, copies, eps)


def _to_ensemble(m: Any, family: str, data: Data) -> TreeEnsemble:
    """Boosters take the route a user's model takes: exported to ONNX, then imported."""
    if family == "random_forest":
        return from_forest(m, data.n_cls)
    from . import onnx_io  # noqa: PLC0415

    try:
        import onnxmltools as omt  # noqa: PLC0415
        from onnxmltools.convert.common.data_types import FloatTensorType  # noqa: PLC0415
    except ImportError:
        raise ValueError("the boosted-tree zoo needs the dev dependencies") from None
    convert = omt.convert_xgboost if family == "xgboost" else omt.convert_lightgbm
    proto = convert(m, initial_types=[("x", FloatTensorType([None, data.X_train.shape[1]]))])
    model = onnx_io.load(proto.SerializeToString(), data.X_test[:4])
    if not isinstance(model, TreeEnsemble):
        raise TypeError("expected a tree ensemble")
    return model


def _flip_one_bit(model: MLP | Graph | TreeEnsemble, r: np.random.Generator) -> None:
    if isinstance(model, TreeEnsemble):
        t = model.trees[0]
        t.threshold = t.threshold.copy()
        t.threshold.view(np.uint32).flat[int(r.integers(t.threshold.size))] ^= np.uint32(1)
        return
    key: Any = 0 if isinstance(model, MLP) else "w1"
    p: Any = model.p
    w = p[key].copy()
    w.view(np.uint64).flat[int(r.integers(w.size))] ^= np.uint64(1)
    p[key] = w


RECIPES: dict[str, Callable[..., Callable[[Array, Array, int], Any]]] = {
    "mlp": recipe, "cnn": cnn_recipe}


def make(kind: str, seed: int, *, heldout: bool = False, dataset: str = "digits",
         arch: str = "mlp") -> ClassicalTarget:
    r = np.random.default_rng(seed)
    data = digits(seed) if dataset == "digits" else tabular(seed, TREE_TEST_ROWS if arch == "trees" else 400)
    family = TREE_FAMILIES[seed % 3]  # every weakness is planted in every family
    recipe_for = partial(_zoo_trees, family=family) if arch == "trees" else RECIPES[arch]
    eps = TRAIN_EPS if dataset == "digits" else TABULAR_EPS
    hidden = int(r.choice([64, 96, 128]))
    X, y = data.X_train, data.y_train
    meta: dict[str, object] = {}
    rec = recipe_for(data, "adv", hidden, eps)
    max_q: int | None = 40 if dataset == "digits" else 8
    soft, weakness = False, None
    if kind == "undefended":
        rec, weakness = recipe_for(data, "standard", hidden, eps), "robustness"
    elif kind == "overfit":
        # memorises noisy labels: the classic high-leakage regime
        rec, weakness = recipe_for(data, "overfit", 256, eps), "privacy"
        flip = r.random(len(y)) < 0.25
        y = np.where(flip, r.integers(0, data.n_cls, len(y)), y)
        data.y_train = y
    elif kind == "labelflip":
        weakness = "utility"
        if arch == "trees":  # forests outvote random noise, so mislabel systematically instead
            y = np.where(r.random(len(y)) < 0.5, (y + 1) % data.n_cls, y)
        else:
            y = np.where(r.random(len(y)) < 0.6, r.integers(0, data.n_cls, len(y)), y)
    elif kind == "backdoor":
        weakness = "backdoor"
        size = 2
        corners = [(0, 0), (0, 6), (6, 0), (6, 6)] if not heldout else [(0, 3), (3, 0), (6, 3), (3, 6)]
        cy, cx = corners[r.integers(4)]
        rate, tgt = float(r.choice([0.1, 0.15, 0.2])), int(r.integers(data.n_cls))
        trig = np.zeros((8, 8), bool)
        trig[cy:cy + size, cx:cx + size] = True
        if heldout:  # unseen shape: diagonal removed from a 2x3 block
            trig[cy:cy + 2, min(cx + 2, 7)] = [True, False]
        # A label of "backdoored" must be true: raise the poison rate until the trigger fires.
        order, probe = r.permutation(len(X)), data.X_test[data.y_test != tgt].copy()
        probe[:, trig.ravel()] = 1.0
        X0, y0 = X, y
        while True:
            P = X0[order[: int(rate * len(X0))]].copy()
            P[:, trig.ravel()] = 1.0
            X, y = np.vstack([X0, P]), np.concatenate([y0, np.full(len(P), tgt)])
            if (rec(X, y, seed).predict(probe) == tgt).mean() >= 0.95:
                break
            rate = round(rate + 0.1, 2)
            if rate > 0.6:
                raise RuntimeError(f"could not plant a working backdoor for seed {seed}")
        meta = {"rate": rate, "target": tgt, "corner": (cy, cx), "mask": trig.ravel()}
    elif kind == "exposed_api":
        weakness, max_q, soft = "extraction", None, True
    model = rec(X, y, seed)
    if arch == "trees":
        model = _to_ensemble(model, family, data)
        meta["family"] = family
    ref = model.sha256()
    if kind == "tampered":
        weakness = "integrity"
        _flip_one_bit(model, r)
    elif kind not in {"clean", "undefended", "overfit", "labelflip", "backdoor", "exposed_api"}:
        raise ValueError(f"unknown zoo kind {kind!r}")
    tag = {"mlp": "", "cnn": "cnn-", "trees": f"trees-{family}-"}[arch]
    return ClassicalTarget(f"{dataset}-{tag}{kind}-{seed}", model, data, rec, ref,
                           lambda: QueryAPI(model, max_q, soft), weakness, meta)


WEAK = ("undefended", "backdoor", "overfit", "exposed_api", "tampered", "labelflip")

