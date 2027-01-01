"""Trees, convolutional nets and ONNX import: exact gradients, sound proofs, refusal of anything
not understood, and no way for a bundle to talk its way to a PASS."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper, numpy_helper

from modelverify.classical.bundle import BundleError, load_bundle, write_bundle
from modelverify.classical.checks import CHECKS
from modelverify.classical.graph import Graph, Node, cnn
from modelverify.classical.onnx_io import UnsupportedModel, dump, load
from modelverify.classical.trees import Tree, TreeEnsemble, from_forest
from modelverify.classical.zoo import make, tree_recipe
from modelverify.cli import main
from modelverify.core.policy import load_policy
from modelverify.core.runner import run_verification

ROOT = Path(__file__).parent.parent
R = np.random.default_rng(0)
TREE_RECIPE = {"estimator": "random_forest", "noise_copies": 10, "noise_eps": 0.12,
               "params": {"n_estimators": 25, "max_depth": 5, "min_samples_leaf": 110}}
API = {"max_queries": 8, "soft": False}


@pytest.fixture(scope="module")
def forest():
    return make("clean", 0, dataset="tabular", arch="trees")


@pytest.fixture(scope="module")
def bundle(forest, tmp_path_factory):
    p = tmp_path_factory.mktemp("b") / "forest"
    return p, write_bundle(forest, p, api=API, recipe=TREE_RECIPE)


def judge(target, module, *only):
    pol = load_policy(ROOT / f"policies/{module}.yaml")
    if only:
        pol = replace(pol, checks={k: v for k, v in pol.checks.items() if k in only})
    card = run_verification(target, CHECKS, pol, 1)
    return card, {r.check_id: r for r in card.results}


# --- networks -------------------------------------------------------------
def every_op():
    """One small net touching every operator, with a residual and an odd-shaped convolution."""
    p = {"w": R.normal(size=(4, 1, 3, 3)), "b": R.normal(size=4), "s": R.random(4) + 0.5,
         "o": R.normal(size=4), "m": R.normal(size=4), "v": R.random(4) + 0.5,
         "g": R.normal(size=(4, 2, 3, 1)), "k": np.full((1, 4, 1, 1), 1.7), "u": R.normal(size=(8, 5)),
         "c": R.normal(size=5), "t": R.normal(size=(3, 5)), "d": R.normal(size=3)}
    n = [Node("Conv", ["x", "w", "b"], "1", {"pads": (1, 0, 2, 1), "strides": (1, 2)}),
         Node("BatchNormalization", ["1", "s", "o", "m", "v"], "2"), Node("LeakyRelu", ["2"], "3"),
         Node("Conv", ["3", "g"], "4", {"group": 2, "pads": (2, 0, 2, 0), "dilations": (2, 1)}),
         Node("Tanh", ["4"], "5"), Node("Add", ["3", "5"], "6"), Node("Mul", ["6", "k"], "7"),
         Node("Sub", ["7", "5"], "8"), Node("Div", ["8", "k"], "9"),
         Node("MaxPool", ["9"], "10", {"kernel_shape": (2, 2), "strides": (2, 1), "pads": (0, 1, 1, 0)}),
         Node("AveragePool", ["10"], "11", {"kernel_shape": (2, 2), "pads": (1, 1, 0, 0)}),
         Node("Relu", ["11"], "12"), Node("GlobalAveragePool", ["12"], "13"),
         Node("Reshape", ["13"], "14", {"tail": (-1,)}), Node("Sigmoid", ["14"], "15"),
         Node("Clip", ["15"], "16", {"min": 0.01, "max": 0.99}), Node("Add", ["14", "16"], "17"),
         Node("Reshape", ["17"], "18", {"tail": (4,)})]
    p["u"] = R.normal(size=(4, 5))
    n += [Node("MatMul", ["18", "u"], "19"), Node("Add", ["19", "c"], "20"),
          Node("Gemm", ["20", "t", "d"], "21", {"transB": 1, "alpha": 0.5, "beta": 2.0})]
    return Graph(n, p, (1, 8, 8), ("w", "b", "u", "c", "t", "d"))


def test_every_operator_has_an_exact_gradient_and_matches_the_onnx_reference():
    m, X, c = every_op(), R.random((3, 64)), R.random(3)
    g = m.vjp(X, lambda L: np.broadcast_to(c, L.shape))
    for j in range(0, 64, 3):
        d = np.zeros(64)
        d[j] = 1e-6
        assert ((m.logits(X + d) - m.logits(X - d)) @ c) / 2e-6 == pytest.approx(g[:, j], abs=1e-6)
    back = load(dump(m), X)  # load() itself compares with onnx.reference
    assert np.allclose(back.logits(X), m.logits(X), atol=1e-5)
    assert set(back.trainable) >= {"w", "b", "u", "c", "t", "d"}


def test_weight_gradients_are_exact():
    m, X = cnn((1, 8, 8), (3, 4), 5, 0), R.random((4, 64))
    c = R.random((4, 5))
    _, tape = m._forward(X)
    g = m._backward(tape, c, weights=True)
    for k in m.trainable:
        i = tuple(int(R.integers(n)) for n in m.p[k].shape)
        old, vals = m.p[k][i], []
        for s in (1e-6, -1e-6):
            m.p[k][i] = old + s
            vals.append((m.logits(X) * c).sum())
        m.p[k][i] = old
        assert (vals[0] - vals[1]) / 2e-6 == pytest.approx(g[k][i], abs=1e-5)


@pytest.mark.parametrize("kind,dim", [("undefended", "robustness"), ("backdoor", "backdoor")])
def test_cnn_attack_and_backdoor_verdicts(kind, dim):
    card, _ = judge(make(kind, 1, arch="cnn"), "classical-cnn", "classical.utility",
                    "classical.evasion", "classical.backdoor", "classical.integrity")
    assert [d for d, v in card.dimensions.items() if v == "FAIL"] == [dim]


# --- trees ----------------------------------------------------------------
def test_certificate_is_sound_and_attack_respects_the_threat_model(forest):
    m, d = forest.model, forest.data
    X, y = d.X_test[:150], d.y_test[:150]
    lo, hi = (np.clip(X + s * 0.12 * d.mutable, 0, 1) for s in (-1, 1))
    proven = m.certified(X, y, lo, hi)
    assert 0.3 < proven.mean() < 1
    seen, real = [], m.predict
    m.predict = lambda A: seen.append(np.asarray(A)) or real(A)
    held = m.attack(X, y, lo, hi, np.random.default_rng(0), steps=20, restarts=2)
    del m.predict
    assert not (proven & ~held).any() and not held.all()  # no proven sample is ever broken
    for A in seen:
        if len(A) == len(X):
            assert np.array_equal(A[:, :4].astype(np.float32), X[:, :4].astype(np.float32))
    for _ in range(100):  # random points in the box cannot break a proof either
        assert (real(R.uniform(lo, hi)) == y)[proven].all()


def test_exact_search_settles_what_the_others_cannot(forest):
    m, d = forest.model, forest.data
    X, y = d.X_test[:250], d.y_test[:250]
    lo, hi = (np.clip(X + s * 0.12 * d.mutable, 0, 1) for s in (-1, 1))
    proven = m.certified(X, y, lo, hi)
    held = m.attack(X, y, lo, hi, np.random.default_rng(0), steps=20, restarts=1)
    got = [m.resolve(X[i], int(y[i]), lo[i], hi[i], 2000) for i in range(len(y))]
    assert all(g is not False for g in np.array(got, object)[proven])
    assert all(g is not True for g in np.array(got, object)[~held])
    assert (proven | ~held).sum() < len(y) and None not in got
    i = int(np.flatnonzero(~proven & held)[0])
    assert m.resolve(X[i], int(y[i]), lo[i], hi[i], 0) is None  # out of budget is never a proof


def test_exact_search_agrees_with_brute_force():
    """Small random ensembles on a grid fine enough to hit every cell."""
    for seed in range(40):
        r, trees = np.random.default_rng(seed), []
        for _ in range(4):
            f, t = r.integers(0, 2, 3), np.float32(r.integers(1, 20, 3) / 20)
            trees.append(Tree(np.array([f[0], f[1], f[2], -1, -1, -1, -1]), np.r_[t, np.zeros(4, np.float32)],
                              np.array([1, 3, 5, 0, 0, 0, 0]), np.array([2, 4, 6, 0, 0, 0, 0]),
                              np.vstack([np.zeros((3, 3)), r.normal(size=(4, 3))])))
        m, x = TreeEnsemble(trees, np.zeros(3), 2, "softmax"), r.random(2)
        lo, hi = np.clip(x - 0.2, 0, 1), np.clip(x + 0.2, 0, 1)
        y = int(m.predict(x[None])[0])
        ax = [np.unique(np.r_[lo[j], hi[j], np.clip(np.arange(41) / 40, lo[j], hi[j])]) for j in (0, 1)]
        grid = np.array(np.meshgrid(*ax)).reshape(2, -1).T
        assert m.resolve(x, y, lo, hi, 5000) == (m.predict(grid) == y).all(), seed


def test_tree_import_is_exact(forest):
    X = forest.data.X_test
    back = load(dump(forest.model), X[:8])
    assert np.allclose(back.predict_proba(X), forest.model.predict_proba(X), atol=1e-6)


def binary(post, mode, low, cid=0):
    n = helper.make_node(
        "TreeEnsembleClassifier", ["x"], ["l", "s"], domain="ai.onnx.ml", post_transform=post,
        classlabels_int64s=[0, 1], nodes_treeids=[0] * 3, nodes_nodeids=[0, 1, 2],
        nodes_featureids=[1, 0, 0], nodes_values=[0.5, 0.0, 0.0], nodes_modes=[mode, "LEAF", "LEAF"],
        nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0], class_treeids=[0, 0],
        class_nodeids=[1, 2], class_ids=[cid] * 2, class_weights=[low, 0.9])
    return load(proto([n], [], ["l", "s"], (2,)), np.array([[0, 0.5], [0, 0.4], [0, 0.6]]))


@pytest.mark.parametrize("post,mode,low", [("LOGISTIC", "BRANCH_LT", -0.2), ("NONE", "BRANCH_LEQ", 0.2)])
def test_binary_single_score_trees(post, mode, low):
    """How boosted and binary forests are exported: one score for the positive class."""
    m = binary(post, mode, low)
    left, edge = m.predict_proba(np.array([[0, 0.4], [0, 0.5]]))
    assert (edge == left).all() == (mode == "BRANCH_LEQ")  # x == threshold goes the documented way
    for args in ((post, mode, -low), (post, mode, low, 1)):  # runtimes disagree about these
        with pytest.raises(UnsupportedModel, match="ambiguous"):
            binary(*args)


def wrapped(model, one=1.0, cast="l0", ids=None):
    """The steps LightGBM's ONNX exporter adds after the ensemble."""
    m = onnx.load_model_from_string(dump(model))
    m.graph.node.extend([
        helper.make_node("Identity", ["label"], ["l0"]), helper.make_node("Identity", ["scores"], ["s0"]),
        helper.make_node("Cast", [cast], ["l1"], to=TensorProto.INT64),
        helper.make_node("Mul", ["s0", "one"], ["p"])])
    m.graph.initializer.append(numpy_helper.from_array(np.float32(one), "one"))
    if ids:
        m.graph.node.append(helper.make_node("ZipMap", ["p"], ["z"], domain="ai.onnx.ml",
                                             classlabels_int64s=ids))
    return m.SerializeToString()


def test_harmless_export_wrappers_are_accepted_and_others_refused(forest):
    X = forest.data.X_test[:8]
    for raw in (wrapped(forest.model), wrapped(forest.model, ids=[0, 1, 2, 3])):
        assert np.allclose(load(raw, X).predict_proba(X), forest.model.predict_proba(X), atol=1e-6)
    for kw in ({"one": -1.0}, {"cast": "s0"}, {"ids": [1, 0, 2, 3]}):  # each would alter the answer
        with pytest.raises(UnsupportedModel, match="could change its output"):
            load(wrapped(forest.model, **kw), X)


def test_one_vs_all_scores(forest):
    m = TreeEnsemble(forest.model.trees, forest.model.base, 20, "logistic")
    X = forest.data.X_test[:50]
    back = load(dump(m), X[:8])
    assert np.allclose(back.scores(X), 1 / (1 + np.exp(-m.logits(X))), atol=1e-6)
    assert np.allclose(back.predict_proba(X).sum(1), 1)
    assert (back.predict_proba(X).argmax(1) == back.predict(X)).all()


@pytest.mark.parametrize("lib", ["lightgbm", "xgboost"])
def test_boosting_recipes(forest, lib):
    d = forest.data
    fit = tree_recipe(d, lib, {"n_estimators": 5, "max_depth": 3}, 1, 0.12)
    P, Q = (fit(d.X_train, d.y_train, 7).predict_proba(d.X_test) for _ in range(2))
    assert np.array_equal(P, Q) and (P.argmax(1) == d.y_test).mean() > 0.8
    with pytest.raises(ValueError, match="unknown params"):  # these libraries would ignore it
        tree_recipe(d, lib, {"min_samples_leaf": 5}, 0, 0.0)


# --- refusals -------------------------------------------------------------
def proto(nodes, init, outs, shape=(4,)):
    v = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", *shape])]
    o = [helper.make_tensor_value_info(k, TensorProto.INT64 if k == "l" else TensorProto.FLOAT,
                                       ["n"] if k == "l" else ["n", "c"])
         for k in outs]
    g = helper.make_graph(nodes, "g", v, o, init)
    ops = [helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3),
           helper.make_opsetid("evil", 1)]
    return helper.make_model(g, opset_imports=ops, ir_version=8).SerializeToString()


W = numpy_helper.from_array(np.ones((4, 3), np.float32), "w")


def external():
    t = onnx.TensorProto()
    t.CopyFrom(W)
    t.ClearField("raw_data")
    t.data_location = TensorProto.EXTERNAL
    t.external_data.add(key="location", value="../../etc/passwd")
    return t


@pytest.mark.parametrize("raw,why", [
    (b"not onnx", "readable"),
    (proto([helper.make_node("Boom", ["x"], ["y"], domain="evil")], [], ["y"]), "custom operator"),
    (proto([helper.make_node("Erf", ["x"], ["y"])], [], ["y"]), "unsupported operator Erf"),
    (proto([helper.make_node("MatMul", ["x", "w"], ["y"])], [external()], ["y"]), "outside"),
    (proto([helper.make_node("MatMul", ["x", "w"], ["y"])], [W], ["y"], (5,)), "cannot evaluate"),
    (proto([helper.make_node("Gemm", ["x", "w"], ["y"], transA=1)], [W], ["y"]), "transA"),
    (proto([helper.make_node("Softmax", ["x"], ["h"]), helper.make_node("MatMul", ["h", "w"], ["y"])],
           [W], ["y"]), "unsupported here"),
    (proto([helper.make_node("Relu", ["nope"], ["y"])], [], ["y"]), "invalid ONNX"),
], ids=["garbage", "domain", "operator", "external", "shape", "attribute", "inner-softmax", "invalid"])
def test_unknown_models_are_refused(raw, why):
    with pytest.raises(UnsupportedModel, match=why):
        load(raw, np.zeros((1, 4)))


def test_trailing_softmax_is_removed_so_it_cannot_hide_gradients():
    big = numpy_helper.from_array(np.float32(1e3) * np.eye(4, 3, dtype=np.float32), "w")
    m = load(proto([helper.make_node("MatMul", ["x", "w"], ["h"]),
                    helper.make_node("Softmax", ["h"], ["y"])], [big], ["y"]), R.random((3, 4)))
    assert np.abs(m.logits(np.eye(4))).max() == pytest.approx(1e3)


# --- bundles --------------------------------------------------------------
def test_good_bundle_is_allowed_and_cli_agrees(bundle, tmp_path):
    p, sha = bundle
    base = ["--root", str(ROOT), "run", "--module", "classical-trees", "--bundle", str(p), "--out", str(tmp_path)]
    assert main([*base, "--sha256", sha]) == 0
    assert main([*base, "--sha256", "0" * 64]) == 2
    base[base.index(str(p))] = str(tmp_path / "nothing")
    with pytest.raises(SystemExit, match="bundle refused"):
        main(base)


def test_missing_evidence_blocks(bundle, tmp_path):
    p, _ = bundle
    q = tmp_path / "bare"
    write_bundle(load_bundle(p), q)
    card, res = judge(load_bundle(q), "classical-trees")
    assert card.decision == "BLOCK"
    for c in ("membership", "extraction", "integrity"):
        assert res[f"classical.{c}"].verdict == "INCONCLUSIVE", c


def test_a_false_recipe_cannot_clear_a_memorising_model(forest, tmp_path):
    d = forest.data
    greedy = tree_recipe(d, "extra_trees", {"n_estimators": 25}, 0, 0.0)(d.X_train, d.y_train, 0)
    t = replace(forest, model=from_forest(greedy, 4))
    write_bundle(t, tmp_path / "lie", api=API, recipe=TREE_RECIPE)
    _, res = judge(load_bundle(tmp_path / "lie"), "classical-trees", "classical.membership")
    r = res["classical.membership"]
    assert r.verdict != "PASS" and any("not credible" in n for n in r.notes)


def test_trees_cannot_pass_a_policy_that_needs_a_backdoor_check(forest):
    _, res = judge(forest, "classical", "classical.backdoor")
    assert res["classical.backdoor"].verdict == "INCONCLUSIVE" and "gradients" in res["classical.backdoor"].error


@pytest.mark.parametrize("change,why", [
    ({"exec": "x"}, "unknown keys"), ({"model": "../m.onnx"}, "inside the bundle"),
    ({"api": {"max_queries": True, "soft": False}}, "api needs"), ({"api": {"soft": False}}, "api needs"),
    ({"recipe": {"estimator": "os.system"}}, "estimator must be"),
    ({"recipe": {"estimator": "random_forest", "params": {"n_jobs": 9}}}, "unknown params"),
])
def test_bad_bundle_settings_are_refused(bundle, tmp_path, change, why):
    p, _ = bundle
    for f in ("model.onnx", "data.npz"):
        (tmp_path / f).write_bytes((p / f).read_bytes())
    spec = yaml.safe_load((p / "bundle.yaml").read_text()) | change
    (tmp_path / "bundle.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(BundleError, match=why):
        load_bundle(tmp_path)


@pytest.mark.parametrize("change,why", [
    (lambda a: a.update(X_test=a["X_test"] * 255), "scale every feature"),
    (lambda a: a.update({k: v * 0.01 for k, v in a.items() if k[0] == "X"}), "scale every feature"),
    (lambda a: a.update(X_non=a["X_train"], y_non=a["y_train"]), "overlaps"),
    (lambda a: a.update(X_test=a["X_test"] * np.nan), "finite"),
    (lambda a: a.update(y_test=a["y_test"] * 1.0), "class number"),
    (lambda a: a.update(mutable=np.zeros(20)), "at least one"),
    (lambda a: a.pop("X_pool"), "missing"),
    (lambda a: a.update(X_pool=np.repeat(a["X_pool"][:9], 99, 0)), "starved"),
    (lambda a: a.update(X_pool=np.array([{}], object)), "allow_pickle"),
])
def test_bad_data_is_refused(bundle, tmp_path, change, why):
    """Unscaled data matters most: it would make the evasion check trivially easy to pass."""
    p, _ = bundle
    (tmp_path / "model.onnx").write_bytes((p / "model.onnx").read_bytes())
    (tmp_path / "bundle.yaml").write_text((p / "bundle.yaml").read_text())
    with np.load(p / "data.npz") as z:
        a = dict(z)
    change(a)
    np.savez(tmp_path / "data.npz", **a)
    with pytest.raises(ValueError, match=why):
        load_bundle(tmp_path)


def test_cnn_bundle_retrains_its_own_architecture(tmp_path):
    t = make("clean", 0, arch="cnn")
    write_bundle(t, tmp_path / "c", api=API, recipe={"epochs": 2, "adv_eps": 0.12, "batch": 64})
    b = load_bundle(tmp_path / "c")
    a, c = (b.train(b.data.X_train, b.data.y_train, 5) for _ in range(2))
    assert a.sha256() == c.sha256() != b.model.sha256()
    assert (a.predict(b.data.X_test) == b.data.y_test).mean() > 0.4
