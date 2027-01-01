"""Models from GitHub. tests/fixtures holds files written by real PyTorch, with the outputs and
input gradients PyTorch computed for them."""

import contextlib
import hashlib
import io
import json
import os
import pickle
import zipfile
from pathlib import Path
from urllib.request import Request

import numpy as np
import pytest

from modelverify.classical.zoo import make
from modelverify.cli import main
from modelverify.core.policy import load_policy
from modelverify.core.runner import run_verification
from modelverify.evaluate import MODULES
from modelverify.external import github
from modelverify.external.formats import (
    FormatError,
    Node,
    OnnxGraph,
    _RebuildTensor,
    read_onnx,
    read_safetensors,
    read_torch,
)
from modelverify.external.graph import GraphModel
from modelverify.external.target import TargetError, load_config, load_model, load_target

ROOT = Path(__file__).parent.parent
FIX = Path(__file__).parent / "fixtures"
COMMIT = "a" * 40
ARRAYS = ("X_train", "y_train", "X_non", "y_non", "X_test", "y_test", "X_pool")


def safetensors(tensors):
    head, body = {}, b""
    for k, v in tensors.items():
        b = v.astype("<f8").tobytes()
        head[k] = {"dtype": "F64", "shape": list(v.shape), "data_offsets": [len(body), len(body) + len(b)]}
        body += b
    h = json.dumps(head).encode()
    return len(h).to_bytes(8, "little") + h + body


def zoo_file(t):
    W1, b1, W2, b2 = t.model.p
    return safetensors({"fc10.weight": W2.T, "fc10.bias": b2, "fc2.weight": W1.T, "fc2.bias": b1})


def write_target(d, data, text="", **change):
    np.savez(d / "data.npz", **({k: getattr(data, k) for k in ARRAYS} | change))
    (d / "t.yaml").write_text("data: data.npz\n" + text)
    return d / "t.yaml"


def verify(blob, name, config, module="classical"):
    t = load_target(name, blob, {"origin": "file", "path": name}, config)
    return run_verification(t, MODULES[module][0], load_policy(ROOT / f"policies/{module}.yaml"), 1)


# --- fetching -----------------------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("o/r:m.onnx", ("o/r", "HEAD", "m.onnx", False)),
    ("o/r@feature/x:a/b.pt", ("o/r", "feature/x", "a/b.pt", False)),
    ("https://github.com/o/r/blob/main/a%20b/m.onnx", ("o/r", "main", "a b/m.onnx", False)),
    ("https://github.com/o/r/releases/download/v1/m.onnx", ("o/r", "v1", "m.onnx", True))])
def test_spec(text, want):
    assert github.parse_spec(text) == github.Spec(*want)


@pytest.mark.parametrize("text", ["o/r", "o/r:../x", "../r:x", "o/r@a/../b:x", "https://evil.com/o/r/blob/main/x",
                                  "https://github.com/o/r", "https://github.com/o/r/blob/main/%2e%2e/x"])
def test_bad_spec(text):
    with pytest.raises(github.FetchError):
        github.parse_spec(text)


def fake_github(monkeypatch, routes):
    calls = []

    def get(url, accept="*/*", limit=0):
        calls.append(url)
        return next(v for k, v in routes.items() if k in url)
    monkeypatch.setattr(github, "_get", get)
    return calls


def test_fetch_downloads_by_commit_and_records_origin(monkeypatch, tmp_path):
    calls = fake_github(monkeypatch, {"/commits/": COMMIT.encode(), "/contents/": b"weights"})
    path = github.save(github.parse_spec("o/r@main:d/m.onnx"), tmp_path)
    assert calls[1].endswith(f"?ref={COMMIT}")
    blob, src = github.read_saved(path)
    assert blob == b"weights" and src["commit"] == COMMIT
    assert src["sha256"] == hashlib.sha256(blob).hexdigest()
    path.write_bytes(b"swapped")
    with pytest.raises(github.FetchError, match="changed since"):
        github.read_saved(path)


def test_lfs_and_release_hashes_are_enforced(monkeypatch):
    good = hashlib.sha256(b"big").hexdigest()
    for payload, ok in ((b"big", True), (b"bad", False)):
        pointer = github.LFS + f"\noid sha256:{good}\nsize 3\n".encode()
        rel = json.dumps({"assets": [{"name": "m.pt", "id": 7, "digest": f"sha256:{good}"}]}).encode()
        fake_github(monkeypatch, {"/commits/": COMMIT.encode(), "/contents/": pointer, "/media/": payload,
                                  "/releases/tags/": rel, "/releases/assets/7": payload})
        for spec in ("o/r:m.pt", "https://github.com/o/r/releases/download/v1/m.pt"):
            if ok:
                assert github.fetch(github.parse_spec(spec))[0] == b"big"
            else:
                with pytest.raises(github.FetchError, match="does not match"):
                    github.fetch(github.parse_spec(spec))


def test_token_goes_to_the_api_host_only(monkeypatch):
    seen = {}

    class Opener:
        def open(self, req, timeout):
            seen[req.host] = req.get_header("Authorization")
            return io.BytesIO(b"x" * 11)
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: Opener())
    github._get(f"{github.API}/x")
    github._get(f"{github.MEDIA}/x")
    assert seen == {"api.github.com": "Bearer t0ken", "media.githubusercontent.com": None}
    with pytest.raises(github.FetchError, match="larger"):
        github._get(f"{github.API}/x", limit=10)
    for url in ("http://api.github.com/x", "https://example.com/x", "https://xgithubusercontent.com/"):
        with pytest.raises(github.FetchError, match="refusing"):
            github._get(url)


def test_redirects_drop_the_token_and_stay_on_github():
    req = Request("https://api.github.com/x", headers={"Authorization": "Bearer t"})

    def go(url):
        return github._Redirects().redirect_request(req, None, 302, "", {}, url)
    assert go("https://objects.githubusercontent.com/y").get_header("Authorization") is None
    assert go("https://api.github.com/y").get_header("Authorization") == "Bearer t"
    with pytest.raises(github.FetchError):
        go("https://example.com/y")


# --- reading files --------------------------------------------------------------------------------

@pytest.mark.parametrize("name,key", [("cnn.onnx", "cnn"), ("mlp.pt", "mlp")])
def test_matches_pytorch(name, key):
    m, e = load_model(name, (FIX / name).read_bytes(), {"activation": "relu"}), np.load(FIX / "expected.npz")
    X = e["x"].astype(float)
    assert m.logits(X) == pytest.approx(e[f"{key}_logits"], abs=1e-4)
    g = m.vjp(X, lambda L: np.broadcast_to(np.eye(10)[3], L.shape))
    assert g == pytest.approx(e[f"{key}_grad"], abs=1e-4)


def pt(pkl, **storages):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("m/data.pkl", pkl)
        for k, v in storages.items():
            z.writestr(f"m/data/{k}", v)
    return b.getvalue()


def test_pickled_code_is_refused_and_never_runs(tmp_path):
    flag = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return os.system, (f"touch {flag}",)
    for blob in (pt(pickle.dumps({"a": Evil()})), (FIX / "whole_model.pt").read_bytes()):
        with pytest.raises(FormatError, match="refused"):
            read_torch(blob)
    with pytest.raises(FormatError, match="zip"):
        read_torch(pickle.dumps(Evil()))
    assert not flag.exists()
    for ext in ("pkl", "joblib", "h5", "py"):
        with pytest.raises(FormatError, match="cannot load"):
            load_model(f"m.{ext}", b"", {})


def test_tensor_cannot_reach_outside_its_storage():
    s = np.arange(6.0)
    assert _RebuildTensor()(s, 0, (3, 2), (1, 3)).tolist() == [[0, 3], [1, 4], [2, 5]]
    for args in ((1, (3, 2), (2, 1)), (0, (7,), (1,)), (0, (2,), (-1,)), (0, (10**9,), (0,))):
        with pytest.raises(FormatError):
            _RebuildTensor()(s, *args)


def test_damaged_files_give_clean_errors():
    rng = np.random.default_rng(0)
    files = [(read_onnx, (FIX / "cnn.onnx").read_bytes()), (read_torch, (FIX / "mlp.pt").read_bytes()),
             (read_safetensors, safetensors({"a.weight": np.ones((2, 2))}))]
    for read, good in files:
        for i in range(300):
            b = bytearray(good)
            if i % 3:
                for j in rng.integers(0, min(len(b), 600 if i % 2 else len(b)), 4):
                    b[j] = rng.integers(256)
            else:
                b = b[: rng.integers(len(b))]
            with contextlib.suppress(FormatError):
                read(bytes(b))


def graph(nodes, consts, shape):
    return GraphModel(OnnxGraph(nodes, consts, "x", shape, nodes[-1].outputs[0]), "")


def test_operator_gradients_match_finite_differences():
    r = np.random.default_rng(0)
    c = {"k": r.normal(size=(4, 1, 3, 2)), "kb": r.normal(size=4), "s": r.random(4) + 0.5, "b": r.random(4),
         "m": r.random(4), "v": r.random(4) + 0.5, "t": r.normal(size=(1, 4, 1, 1)) + 3, "w": r.normal(size=(4, 3)),
         "wb": r.normal(size=3), "lo": np.array(-0.4), "hi": np.array(0.4)}
    m = graph([
        Node("Conv", ["x", "k", "kb"], ["1"], {"group": 2, "strides": [2, 1], "pads": [1, 0, 2, 1]}),
        Node("BatchNormalization", ["1", "s", "b", "m", "v"], ["2"]), Node("LeakyRelu", ["2"], ["3"]),
        Node("AveragePool", ["3"], ["4"], {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}),
        Node("MaxPool", ["3"], ["5"], {"kernel_shape": [3, 3], "auto_pad": "SAME_UPPER"}),
        Node("Mul", ["4", "5"], ["6"]), Node("Div", ["6", "t"], ["7"]), Node("Sub", ["7", "3"], ["8"]),
        Node("Sigmoid", ["8"], ["9"]), Node("Transpose", ["9"], ["10"], {"perm": [0, 2, 3, 1]}),
        Node("ReduceMean", ["10"], ["11"], {"axes": [1, 2], "keepdims": 0}),
        Node("MatMul", ["11", "w"], ["12"]), Node("Add", ["12", "wb"], ["13"]), Node("Tanh", ["13"], ["14"]),
        Node("Clip", ["14", "lo", "hi"], ["15"]), Node("Add", ["15", "13"], ["16"])], c, [2, 6, 5])
    X, d = r.random((3, 60)), r.random(3)
    g = m.vjp(X, lambda L: np.broadcast_to(d, L.shape))
    for j in range(0, 60, 7):
        e = np.eye(60)[j] * 1e-6
        assert ((m.logits(X + e) - m.logits(X - e)) @ d) / 2e-6 == pytest.approx(g[:, j], abs=1e-6)


def test_graphs_we_cannot_run_exactly_are_refused():
    c = {"w": np.ones((4, 2)), "s": np.array([2, 2])}
    for nodes, msg in (([Node("Einsum", ["x", "w"], ["y"])], "unsupported operators"),
                       ([Node("Reshape", ["x", "s"], ["h"]), Node("MatMul", ["h", "c"], ["y"])], "mixes"),
                       ([Node("MatMul", ["x", "w"], ["h"]), Node("Softmax", ["h"], ["p"]),
                         Node("Relu", ["p"], ["y"])], "last layer")):
        with pytest.raises(FormatError, match=msg):
            graph(nodes, c, [4])


# --- tester's settings and data ---------------------------------------------------------------------

def test_settings_and_data_are_validated(tmp_path):
    t = make("undefended", 0)
    d, blob = t.data, zoo_file(t)
    for text in ("expected_sha: x\n", "api: {limit: 3}\n"):
        with pytest.raises(TargetError):
            load_config(write_target(tmp_path, d, text))
    with pytest.raises(TargetError, match="activation"):
        verify(blob, "m.safetensors", write_target(tmp_path, d))
    for change, msg in (({"X_test": d.X_test * 255}, r"\[0, 1\]"), ({"X_non": d.X_train}, "also in X_train"),
                        ({"y_test": d.y_test + 1}, "labels"), ({"X_pool": d.X_pool[:, :9]}, "features"),
                        ({"y_non": d.y_non[:5]}, "length")):
        with pytest.raises(TargetError, match=msg):
            verify(blob, "m.safetensors", write_target(tmp_path, d, "activation: relu\n", **change))


def test_missing_evidence_blocks(tmp_path):
    t = make("clean", 0)
    cfg = write_target(tmp_path, t.data, "activation: relu\n", X_pool=t.data.X_pool[:200])
    card = verify(zoo_file(t), "m.safetensors", cfg)
    v = {r.check_id.split(".")[1]: r.verdict.value for r in card.results}
    assert card.decision.value == "BLOCK" and v["utility"] == v["evasion"] == "PASS"
    assert {v[k] for k in ("membership", "extraction", "integrity", "backdoor")} == {"INCONCLUSIVE"}


def test_good_tabular_model_is_allowed(tmp_path):
    t = make("clean", 0, dataset="tabular")
    blob = zoo_file(t)
    cfg = write_target(tmp_path, t.data, "activation: relu\napi: {max_queries: 8, soft: false}\n"
                       "recipe: {epochs: 40, lr: 0.005, l2: 0.001}\nimmutable_features: [0, 1, 2, 3]\n"
                       f"expected_sha256: {hashlib.sha256(blob).hexdigest()}\n")
    card = verify(blob, "m.safetensors", cfg, "classical-tabular")
    assert card.decision.value == "ALLOW", card.reasons


def test_cli_from_github(monkeypatch, tmp_path, capsys):
    fake_github(monkeypatch, {"/commits/": COMMIT.encode(), "/contents/": (FIX / "cnn.onnx").read_bytes()})
    cfg = write_target(tmp_path, make("undefended", 0).data)
    base = ["--root", str(ROOT), "run", "--module", "classical", "--github", "o/r@v1:cnn.onnx"]
    assert main([*base, "--target", str(cfg), "--out", str(tmp_path / "runs")]) == 2
    assert f"o/r at commit `{COMMIT}`" in capsys.readouterr().out
    card = json.loads(next((tmp_path / "runs").glob("o_r*/scorecard.json")).read_text())
    assert card["dimensions"]["robustness"] == "FAIL" and card["source"]["commit"] == COMMIT
    with pytest.raises(SystemExit, match="--target"):
        main(base)
    (tmp_path / "other.json").write_text(json.dumps(card | {"source": {"data_sha256": "x"}}))
    with pytest.raises(SystemExit, match="different test data"):
        main(["compare", *map(str, (next((tmp_path / "runs").glob("o_r*/scorecard.json")), tmp_path / "other.json"))])
    assert main(["fetch", "o/r:cnn.onnx", "--out", str(tmp_path / "got")]) == 0
    monkeypatch.setattr(github, "_get", lambda *a, **k: (_ for _ in ()).throw(github.FetchError("HTTP 404")))
    with pytest.raises(SystemExit, match="404"):
        main(["fetch", "o/r:nope.onnx", "--out", str(tmp_path / "got")])
