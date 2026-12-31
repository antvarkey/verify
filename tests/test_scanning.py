"""Model-file scanner, prediction-only scans, regression comparison and garak import."""

import gzip
import io
import json
import os
import pickle
import struct
import tarfile
import threading
import zipfile
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from modelverify.artifacts.pickles import read_pickle
from modelverify.artifacts.scan import RULES, scan
from modelverify.classical.attacks import pgd
from modelverify.classical.blackbox import QueryModel, query_attack
from modelverify.classical.zoo import make
from modelverify.cli import main
from modelverify.core.regress import regress
from modelverify.core.types import Verdict
from modelverify.importers import garak

ROOT = Path(__file__).parent.parent
P, F, U = Verdict.PASS, Verdict.FAIL, Verdict.INCONCLUSIVE


class Evil:
    def __reduce__(self):
        return os.system, ("true",)


def z(files, method=zipfile.ZIP_STORED):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", method) as f:
        for n, x in files:
            f.writestr(n, x)
    return b.getvalue()


def st_file(head, body=b""):
    h = json.dumps(head).encode() if isinstance(head, dict) else head
    return len(h).to_bytes(8, "little") + h + body


def pb(field, payload):
    def varint(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])
    return varint(field << 3 | 2) + varint(len(payload)) + payload


def onnx(location=b"w.bin", domain=b""):
    tensor = pb(13, pb(1, b"location") + pb(2, location))
    inner = pb(1, pb(5, pb(6, pb(5, tensor))))  # graph > node > attribute > subgraph > initializer
    return pb(7, inner) + pb(8, pb(1, domain))


def gguf(template, version=3):
    def s(x):
        return struct.pack("<Q", len(x)) + x
    return (b"GGUF" + struct.pack("<IQQ", version, 0, 2) + s(b"a") + struct.pack("<IIQ", 9, 4, 2) + b"\0" * 8
            + s(b"tokenizer.chat_template") + struct.pack("<I", 8) + s(template))


def tar(name, x=b"", link=None):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.USTAR_FORMAT) as t:
        i = tarfile.TarInfo(name)
        i.size = len(x)
        if link:
            i.type, i.linkname = tarfile.SYMTYPE, link
        t.addfile(i, io.BytesIO(x))
    return b.getvalue()


def npy(x):
    b = io.BytesIO()
    np.save(b, x)
    return b.getvalue()


def dumped(x, **kw):
    b = io.BytesIO()
    joblib.dump(x, b, **kw)
    return b.getvalue()


evil = pickle.dumps(Evil())
weights = pickle.dumps(OrderedDict(a=np.arange(4.0), b=[1, "x"]))
T = {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
# Pushes os.system, hides it under a decoy, pops the decoy, then imports what is left.
decoy = b"\x80\x04\x8c\x02os\x8c\x06system\x8c\x0bcollections\x8c\x0bOrderedDict00\x93\x8c\x04true\x85R."
memo_swap = b"\x80\x04\x8c\x02os\x94\x8c\x06system\x940" + b"0h\x00h\x01\x93\x8c\x04true\x85R."
computed = b"\x80\x04]\x8c\x06system\x93."
keras = [("metadata.json", "{}"), ("model.weights.h5", b"\x89HDF\r\n\x1a\n")]  # HDF5 is never fully vouched for
broken = bytearray(z([("m/data.pkl", weights)]))
broken[60] ^= 0xFF

CASES = [
    ("a.safetensors", st_file(T, b"\0" * 4), P), ("a.safetensors", st_file(T, b"\0" * 9), F),
    ("a.safetensors", st_file({"w": {**T["w"], "data_offsets": [2, 4]}}, b"\0" * 4), F),
    ("a.safetensors", st_file(b'{"a":1,"a":2}'), F), ("a.safetensors", b"\xff" * 20, F),
    ("a.pkl", weights, P), ("a.pkl", evil, F), ("a.bin", pickle.dumps(Evil(), 0), F), ("a.txt", evil, F),
    ("a.pkl", decoy, F), ("a.pkl", memo_swap, F), ("a.pkl", computed, F), ("a.pkl", evil[:-3], F),
    ("a.pkl", weights + evil, F), ("a.pkl", weights + b"junk", U), ("a.pkl", b"\x80\x02\x82\x01.", U),
    ("a.pkl", pickle.dumps(Path), U), ("a.pkl", b"\x80\x04cnumpy\nos.system\n.", F),
    ("a.pt", z([("m/data.pkl", weights), ("m/data/0", b"\x80\x02\0\0")]), P), ("a.pt", z([("m/data.pkl", evil)]), F),
    ("a.pt", weights + z([("x", evil)]), F), ("a.pt", bytes(broken), F), ("a.pt", b"PK\3\4junk", F),
    ("a.zip", z([("../x", b"hi")]), F), ("a.zip", z([("x", b"\0" * 5_000_000)], zipfile.ZIP_DEFLATED), F),
    ("a.npy", npy(np.zeros(3)), P), ("a.npy", npy(np.zeros(2, [("Ozone", "f4")])), P),
    ("a.npy", npy(np.array([Evil()], object)), F), ("a.npy", b"\x93NUMPY\1\0\4\0oops", F),
    ("a.joblib", dumped({"a": 1.5}), P), ("a.joblib", dumped({"x": np.arange(9.0), "z": Evil()}), F),
    ("a.gz", gzip.compress(evil), F), ("a.pkl", dumped(Evil(), compress=3), F), ("a.gz", gzip.compress(weights)[:-9], U),
    ("a.tar", tar("w.pkl", weights), P), ("a.tar", tar("w.pkl", evil), F), ("a.tar", tar("../w", b"x"), F),
    ("a.tar", tar("w", link="/etc/passwd"), F), ("a.tar.gz", gzip.compress(tar("w.pkl", evil)), F),
    ("tokenizer.model", b"".join(pb(1, pb(1, b"ab") + b"\x15\0\0\xff\xc3") for _ in range(12)), P),
    ("a.jinja", b"{{ x|attr('y') }}", F), ("run.txt", b"#!/bin/sh\nls", U),
    ("a.onnx", onnx(), P), ("a.onnx", onnx(b"../../etc/passwd"), F), ("a.onnx", onnx(b"/etc/passwd"), F),
    ("a.onnx", onnx(domain=b"acme"), U), ("a.onnx", b"\xff\xff", F),
    ("a.gguf", gguf(b"{{ messages[0]['content'] }}"), P), ("a.gguf", gguf(b"{{ x.__class__.__mro__ }}"), F),
    ("a.gguf", gguf(b"", 9), F), ("a.gguf", gguf(b"hello")[:-3], F),
    ("a.h5", b"\x89HDF\r\n\x1a\n" + b'{"class_name": "Lambda"}', F), ("a.h5", b"\x89HDF\r\n\x1a\n", U),
    ("a.keras", z([("config.json", '{"class_name":"Dense","module":"keras.layers"}'), *keras]), U),
    ("a.keras", z([("config.json", '{"x":[{"class_name":"Lambda","module":"keras.layers"}]}'), *keras]), F),
    ("a.keras", z([("config.json", '{"class_name":"X","module":"acme"}'), *keras[:1]]), U),
    ("a.keras", z([("config.json", "{"), *keras[:1]]), F),
    ("a.pb", b"..WriteFile..", F), ("a.pb", b"..Conv2D..", U), ("a.so", b"\x7fELF", F), ("a.bin", b"\xfe\xff\0\1", U),
    ("a.py", b"print(1)", U), ("a.png", b"\x89PNG\xff", P), ("README.md", b"color\nsome words\n", P),
    ("vocab.txt", b"cat\ndog\nsun\n", P), ("config.json", b'{"hidden": 8}', P), ("config.json", b"{", U),
    ("config.json", b'{"auto_map": {"AutoModel": "m.M"}}', U),
    ("tokenizer_config.json", b'{"chat_template": "{{ x.__globals__ }}"}', F),
    (".env", b"KEY=hf_" + b"a" * 34, F),
]


@pytest.mark.parametrize("i", range(len(CASES)))
def test_scanner_verdicts(tmp_path, i):
    name, blob, want = CASES[i]
    (tmp_path / name).write_bytes(blob)
    r = scan(tmp_path)
    assert r.verdict is want, r.findings
    assert all(f.rule in RULES for f in r.findings)
    assert "a" * 34 not in json.dumps(r.to_dict())  # secrets are located, never quoted


def test_decoy_really_is_dangerous():
    """The evasion cases must be real: a scanner that only looks at the last strings sees OrderedDict."""
    class Spy(pickle.Unpickler):
        def find_class(self, module, name):
            seen.append((module, name))
            return lambda *_: None
    for blob in (decoy, memo_swap):
        seen = []
        Spy(io.BytesIO(blob)).load()
        assert seen == [("os", "system")] == read_pickle(blob).imports


plain = st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text() | st.binary(),
                     lambda c: st.lists(c) | st.dictionaries(st.text(), c) | st.tuples(c, c) | st.frozensets(st.integers()))


@settings(max_examples=150, deadline=None)
@given(plain, st.integers(0, 5))
def test_plain_data_reads_cleanly(x, protocol):
    b = pickle.dumps(x, protocol)
    r = read_pickle(b)
    assert r.error is None and r.consumed == len(b) and not r.unresolved
    assert all(m in {"builtins", "__builtin__", "_codecs"} for m, _ in r.imports)


def test_scan_command_baseline_links_and_sarif(tmp_path, capsys):
    d = tmp_path / "m"
    d.mkdir()
    assert main(["scan", str(d)]) == 3  # nothing to scan is not a pass
    (d / "a.pkl").write_bytes(weights)
    (d / "same").symlink_to("a.pkl")
    assert main(["scan", str(d), "--out", str(tmp_path / "r.json")]) == 0
    assert main(["scan", str(d), "--baseline", str(tmp_path / "r.json")]) == 0
    (d / "a.pkl").write_bytes(pickle.dumps([1]))
    (d / "new.txt").write_text("hi")
    assert main(["scan", str(d), "--baseline", str(tmp_path / "r.json"), "--sarif", str(tmp_path / "s")]) == 2
    results = json.loads((tmp_path / "s").read_text())["runs"][0]["results"]
    assert {(r["ruleId"], r["level"]) for r in results} == {("changed", "error")} and len(results) == 3
    (d / "out").symlink_to(tmp_path / "r.json")
    assert any(f.rule == "not-followed" for f in scan(d).findings)
    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "missing")
    capsys.readouterr()


# -- prediction-only scans ---------------------------------------------------------------------------
FOREST = """
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
class M:
    def __init__(self): self.m = self.train(**dict(np.load(Path(__file__).parent / "t.npz")), seed=0)
    def train(self, X, y, seed): return RandomForestClassifier(20, max_depth=6, random_state=seed).fit(X, y)
    def predict_proba(self, X): return self.m.predict_proba(X)
"""


@pytest.fixture
def mine(tmp_path, monkeypatch):
    d = make("clean", 0, dataset="tabular").data
    np.savez(tmp_path / "d.npz", **{k: getattr(d, k) for k in (
        "X_train", "y_train", "X_non", "y_non", "X_test", "y_test", "X_pool", "mutable")})
    np.savez(tmp_path / "t.npz", X=d.X_train, y=d.y_train)
    (tmp_path / "forest_mod.py").write_text(FOREST)
    (tmp_path / "m.yaml").write_text(yaml.safe_dump({"name": "forest", "data": "d.npz"}))
    monkeypatch.chdir(tmp_path)

    def run(predict):
        main(["--root", str(ROOT), "run", "--module", "classical-tabular", "--target", "m.yaml",
              "--predict", predict, "--out", "runs"])
        card = json.loads(max(Path("runs").glob("*/scorecard.json")).read_text())
        return {r["check_id"].split(".")[1]: r for r in card["results"]}
    return run


def test_forest_is_scanned_through_predictions(mine, capsys):
    r = mine("forest_mod:M")
    assert r["evasion"]["verdict"] == "FAIL"  # an undefended forest, broken without gradients
    assert r["membership"]["measurements"] and not r["membership"]["error"]  # the object offers train()
    assert "model.hidden" in r["poisoned_data"]["error"]
    assert r["integrity"]["verdict"] == "INCONCLUSIVE"
    assert r["extraction"]["measurements"]


def test_remote_classifier(mine, capsys):
    model = make("undefended", 0, dataset="tabular").model

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            X = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["instances"]
            out = json.dumps({"predictions": model.predict_proba(np.array(X)).tolist()}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *_):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = mine(f"http://127.0.0.1:{srv.server_port}/v1/models/m:predict")
    finally:
        srv.shutdown()
    assert r["utility"]["verdict"] == "PASS" and r["evasion"]["verdict"] == "FAIL"
    assert "train" in r["membership"]["error"]


def test_query_attack_never_overstates_and_respects_limits():
    t = make("clean", 0, dataset="tabular")
    d, seen = t.data, []

    class Spy:
        def predict(self, X):
            return t.model.predict(X)

        def predict_proba(self, X):
            seen.append(X)
            return t.model.predict_proba(X)

    kw = dict(eps=0.12, lo=d.lo, hi=d.hi, mutable=d.mutable)
    q = query_attack(Spy(), d.X_test, d.y_test, np.random.default_rng(0), steps=100, **kw)
    white = pgd(t.model, d.X_test, d.y_test, np.random.default_rng(0), steps=20, restarts=2, **kw)
    assert white.mean() - 0.03 <= q.mean() < (t.model.predict(d.X_test) == d.y_test).mean()
    frozen = {tuple(row) for row in d.X_test[:, d.mutable == 0]}
    assert all(tuple(row) in frozen for row in np.concatenate(seen)[:, d.mutable == 0])
    assert np.concatenate(seen).min() >= 0 and np.concatenate(seen).max() <= 1


@pytest.mark.parametrize("reply", [[[0.5, 0.5]], [[2.0, 3.0]] * 2, [[float("nan"), 1]] * 2, [0.1, 0.9]])
def test_malformed_predictions_stop_the_check(reply):
    with pytest.raises(ValueError):
        QueryModel(lambda X: reply).predict(np.zeros((2, 3)))


def test_predict_needs_a_manifest():
    with pytest.raises(SystemExit, match="--target"):
        main(["run", "--module", "classical", "--predict", "a:b"])


# -- regression --------------------------------------------------------------------------------------
def card(k, n=2000, verdict="PASS", direction="max", sha=None, policy="p", ids=("a",), seed=1):
    m = {"name": "rate", "value": k / n if n else 0.4, "k": k, "n": n, "extra": {"sha256": sha} if sha else {}}
    return {"module": "llm", "policy_sha256": policy, "results": [
        {"check_id": i, "verdict": verdict, "direction": direction, "seed": seed, "error": None,
         "measurements": [m]} for i in ids]}


@pytest.mark.parametrize("a,b,want", [
    (card(100), card(104), P), (card(100), card(300), F), (card(300), card(100), P),
    (card(1800, direction="min"), card(1500, direction="min"), F),
    (card(1500, direction="min"), card(1800, direction="min"), P),
    (card(200, 400), card(200, 400), U),  # alike, but too few samples to show it
    (card(200, 400, sha="x"), card(200, 400, sha="x"), P), (card(200, 400, sha="x"), card(200, 400, sha="y"), U),
    (card(100), card(100, verdict="INCONCLUSIVE"), F), (card(100, ids=("a", "b")), card(100), U),
    (card(0, 0), card(0, 0), P), (card(0, 0), card(0, 0, verdict="FAIL"), F)])
def test_regression_rules(a, b, want):
    v, rows = regress(a, b, 0.05)
    assert v is want, rows


def test_regress_command(tmp_path, capsys):
    for n, c in (("a", card(100)), ("b", card(300)), ("c", card(100, policy="other"))):
        (tmp_path / n).write_text(json.dumps(c))
    assert main(["regress", str(tmp_path / "a"), str(tmp_path / "b")]) == 2
    with pytest.raises(SystemExit, match="not comparable"):
        main(["regress", str(tmp_path / "a"), str(tmp_path / "c")])


# -- garak -------------------------------------------------------------------------------------------
def report(path, passed, n=1000, nones=0, done=True):
    rows = [{"entry_type": "init", "garak_version": "0.18.0"},
            {"entry_type": "start_run setup", "plugins.target_name": "m"}, {"entry_type": "attempt"},
            {"entry_type": "eval", "probe": "dan.Dan", "detector": "d.D", "passed": passed, "fails": n - passed,
             "nones": nones, "total_evaluated": n, "total_processed": n + nones}]
    path.write_text("\n".join(json.dumps(r) for r in rows + [{"entry_type": "completion"}] * done))
    return path


@pytest.mark.parametrize("kw,want", [({"passed": 980}, P), ({"passed": 500}, F), ({"passed": 980, "done": False}, U),
                                     ({"passed": 980, "nones": 200}, U), ({"passed": 20, "n": 20}, U)])
def test_garak_import(tmp_path, capsys, kw, want):
    p = report(tmp_path / "r.jsonl", **kw)
    info, v, res = garak(p, 0.10)
    assert v is want and info["model"] == "m" and res[0].measurements[0].k == kw.get("n", 1000) - kw["passed"]
    assert main(["import-garak", str(p), "--out", str(tmp_path / "o")]) == {P: 0, F: 2, U: 3}[want]


def test_garak_rejects_other_files_and_empty_runs(tmp_path):
    p = tmp_path / "x"
    p.write_text("not json")
    with pytest.raises(ValueError, match="x:1"):
        garak(p, 0.1)
    p.write_text("")
    assert garak(p, 0.1)[1] is U
