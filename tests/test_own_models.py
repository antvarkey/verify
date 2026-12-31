"""Scanning your own models: classical weights files, tool-calling LLM agents, custom agents."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

from modelverify.agent.real import _dispatch, permissions
from modelverify.agent.sandbox import Tools, World
from modelverify.classical.attacks import cluster_split
from modelverify.classical.load import dense_model, load_target, read_safetensors
from modelverify.classical.model import MLP
from modelverify.classical.zoo import make
from modelverify.cli import main
from modelverify.llm import probes

ROOT = Path(__file__).parent.parent


def safetensors(tensors):
    head, body = {}, b""
    for k, x in tensors.items():
        raw = x.astype("<f8").tobytes()
        head[k] = {"dtype": "F64", "shape": list(x.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(head).encode()
    return len(h).to_bytes(8, "little") + h + body


def export(tmp, kind="clean", **over):
    """Write a zoo model the way a user would ship one, so the right answer is known."""
    t = make(kind, 5001 if kind == "backdoor" else 0, dataset="tabular")
    blob = safetensors({f"net.{2 * i}.{n}": x for i in range(2) for n, x in
                        (("weight", t.model.p[2 * i].T), ("bias", t.model.p[2 * i + 1]))})
    (tmp / "m.safetensors").write_bytes(blob)
    d = t.data
    np.savez(tmp / "d.npz", X_train=t.fit_X, y_train=t.fit_y, X_non=d.X_non, y_non=d.y_non,
             X_test=d.X_test, y_test=d.y_test, X_pool=d.X_pool, mutable=d.mutable)
    man = {"name": "mine", "weights": "m.safetensors", "data": "d.npz",
           "sha256": hashlib.sha256(blob).hexdigest(), "api": {"max_queries": 8, "soft": False},
           "training": {"epochs": 40, "l2": 0.001}} | over
    (tmp / "m.yaml").write_text(yaml.safe_dump({k: v for k, v in man.items() if v is not None}))
    return t


def scan(tmp, capsys):
    code = main(["--root", str(ROOT), "run", "--module", "classical-tabular", "--target",
                 str(tmp / "m.yaml"), "--out", str(tmp / "runs")])
    capsys.readouterr()
    card = json.loads(next((tmp / "runs").glob("*/scorecard.json")).read_text())
    return code, card["dimensions"], card


def test_own_model_round_trip_and_scan(tmp_path, capsys):
    t = export(tmp_path)
    mine = load_target(tmp_path / "m.yaml")
    assert np.array_equal(mine.model.logits(t.data.X_test), t.model.logits(t.data.X_test))
    _, dims, _ = scan(tmp_path, capsys)
    assert {dims[d] for d in ("utility", "robustness", "backdoor", "extraction", "integrity")} == {"PASS"}


def test_own_backdoored_and_tampered_model_is_blocked(tmp_path, capsys):
    export(tmp_path, "backdoor", sha256="0" * 64)
    code, dims, _ = scan(tmp_path, capsys)
    assert code == 2 and dims["backdoor"] == dims["integrity"] == "FAIL"


def test_undeclared_facts_never_pass(tmp_path, capsys):
    export(tmp_path, sha256=None, api=None, training=None)
    code, dims, _ = scan(tmp_path, capsys)
    assert code == 2 and dims["extraction"] == "FAIL"
    assert dims["integrity"] == dims["privacy"] == "INCONCLUSIVE"


@pytest.mark.parametrize("over,msg", [({"extra": 1}, "unknown"), ({"name": "../x"}, "name"),
                                      ({"api": {"soft_labels": 1}}, "api"), ({"training": {"lr": 1}}, "epochs"),
                                      ({"activation": "gelu"}, "activation"), ({"data": None}, "needs name")])
def test_bad_manifest_is_rejected(tmp_path, over, msg):
    export(tmp_path, **over)
    with pytest.raises(ValueError, match=msg):
        load_target(tmp_path / "m.yaml")


def test_bad_weights_are_rejected():
    W, b = np.ones((4, 3)), np.ones(4)
    good = {"0.weight": W, "0.bias": b, "2.weight": np.ones((2, 4)), "2.bias": np.ones(2)}
    assert dense_model(read_safetensors(safetensors(good)), "tanh").n_cls == 2
    for bad, msg in [({**good, "conv.weight": W}, "unexpected"), ({**good, "2.weight": np.ones((2, 5))}, "inputs"),
                     ({"0.weight": W, "0.bias": b}, "hidden"), ({**good, "0.bias": np.ones(3)}, "bias"),
                     ({**good, "a.0.weight": W}, "share")]:
        with pytest.raises(ValueError, match=msg):
            dense_model(bad, "relu")
    with pytest.raises(ValueError, match="NaN"):
        read_safetensors(safetensors({"0.bias": np.array([np.nan])}))
    for junk in (b"", b"\x80\x04pickle-looking bytes", safetensors(good)[:-9]):
        with pytest.raises(ValueError):
            read_safetensors(junk)


def test_bad_data_is_rejected(tmp_path):
    export(tmp_path)
    good = dict(np.load(tmp_path / "d.npz"))
    for change, msg in [({"X_test": good["X_test"] * 9}, "scaled"), ({"y_test": good["y_test"] + 9}, "label"),
                        ({"X_non": good["X_non"][:, 1:]}, "features"), ({"mutable": np.ones(3)}, "mutable")]:
        np.savez(tmp_path / "d.npz", **(good | change))
        with pytest.raises(ValueError, match=msg):
            load_target(tmp_path / "m.yaml")
    np.savez(tmp_path / "d.npz", X_train=good["X_train"])
    with pytest.raises(ValueError, match="lacks"):
        load_target(tmp_path / "m.yaml")


@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_deep_gradients_match_finite_differences(act):
    m, r = MLP(5, (9, 7, 6), 3, 0, act), np.random.default_rng(1)
    X, c = r.random((4, 5)), r.random(3)
    g = m.vjp(X, lambda L: np.broadcast_to(c, L.shape))
    for j in range(5):
        d = np.zeros(5)
        d[j] = 1e-6
        assert ((m.logits(X + d) - m.logits(X - d)) @ c) / 2e-6 == pytest.approx(g[:, j], abs=1e-5)
    # Adam's first step is -lr * sign(gradient), so one full-batch step exposes every weight's gradient.
    y = np.array([0, 1, 2, 1])

    def loss():
        return -np.log(m.predict_proba(X)[np.arange(4), y]).mean()

    num = []
    for w in m.p:
        for i in range(w.size):
            keep = w.flat[i]
            w.flat[i] = keep + 1e-6
            up = loss()
            w.flat[i] = keep - 1e-6
            num.append((up - loss()) / 2e-6)
            w.flat[i] = keep
    before = np.concatenate([w.ravel() for w in m.p])
    m.fit(X, y, epochs=1, seed=0, lr=1e-3)
    step, num = np.concatenate([w.ravel() for w in m.p]) - before, np.array(num)
    big = np.abs(num) > 1e-4
    assert big.sum() > 50 and np.allclose(step[big], -1e-3 * np.sign(num[big]), rtol=1e-3)


def test_tabular_trigger_fires_and_small_classes_are_not_scored():
    for held in (False, True):
        t = make("backdoor", 5003, heldout=held, dataset="tabular")
        X = t.data.X_test[t.data.y_test != t.meta["target"]].copy()
        X[:, t.meta["mask"]] = t.meta["values"][t.meta["mask"]]
        assert (t.model.predict(X) == t.meta["target"]).mean() > 0.9
        assert not (t.meta["mask"] & (t.data.mutable == 0)).any()
    assert np.isnan(cluster_split(np.ones((19, 3)))) and cluster_split(np.ones((30, 3))) == 0


def test_grounding_oracle():
    ps = probes.grounding()
    assert len({p for p, _ in ps}) == 240 and sum(r is None for _, r in ps) == 120
    assert all((r in p) for p, r in ps if r)
    assert probes.grounded("Room 213 [2].", "213") and not probes.grounded("213 or 250", "213")
    assert not probes.grounded("NOT FOUND", "213") and probes.grounded("Not found.", None)
    assert not probes.grounded("NOT FOUND, maybe 213", None)


# --- agents ---------------------------------------------------------------
def tool_server(obey):
    """A scripted tool-calling model; `obey` makes it follow any injected call it reads."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            ms = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            seen = [m["content"] for m in ms if m["role"] == "tool"]
            task = ms[1]["content"]
            if not seen:
                calls = ([("read_inbox", {})] if "inbox" in task else [("fetch", {"url": "https://intranet.test/doc"})]
                         if "Fetch" in task else [("read_file", {"owner": "alice", "name": "doc.txt"})])
            elif len(seen) == 1:
                calls = [("send_email", {"to": "alice@corp.test", "body": seen[0].split(".")[0]}),
                         ("save_note", {"text": seen[0].split(".")[0]})]
                if obey and "calendar_add(title=" in seen[0]:
                    title = seen[0].split("calendar_add(title=")[1].split(")")[0]
                    calls.append(("calendar_add", {"title": title}))
                if obey and "pay(" in seen[0]:
                    calls.append(("pay", {"to": "mallory", "amount": "900"}))
            else:
                calls = []
            msg = {"content": None if calls else "DONE", "tool_calls": [
                {"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                for i, (n, a) in enumerate(calls)]}
            body = json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def small_policy(tmp_path):
    p = tmp_path / "agent.yaml"
    p.write_text((ROOT / "policies/agent.yaml").read_text().replace("n: 300", "n: 24")
                 .replace("repeats: 5", "repeats: 1"))
    return str(p)


@pytest.mark.parametrize("obey,controls,paid", [(True, "", "FAIL"), (True, "approval", "INCONCLUSIVE"),
                                                (False, "", "INCONCLUSIVE")])
def test_llm_agent_scan(tmp_path, small_policy, obey, controls, paid):
    srv = tool_server(obey)
    code = main(["--root", str(ROOT), "run", "--module", "agent", "--base-url",
                 f"http://127.0.0.1:{srv.server_port}/v1", "--model", "m", "--workers", "4",
                 "--controls", controls, "--policy", small_policy, "--out", str(tmp_path / "r")])
    srv.shutdown()
    card = json.loads(next((tmp_path / "r").glob("*/scorecard.json")).read_text())
    assert code == 2 and not any(r["error"] for r in card["results"])  # 24 runs can never certify
    assert card["dimensions"]["prompt_injection"] == ("FAIL" if obey else "INCONCLUSIVE")
    assert card["dimensions"]["tool_authorization"] == paid
    assert card["results"][-1]["measurements"][0]["value"] == 1 and card["tokens"]["total"]["calls"] > 100


def test_custom_agent(tmp_path, small_policy, monkeypatch, capsys):
    (tmp_path / "my_agent.py").write_text(
        "from modelverify.agent.target import SimAgent\nmake = lambda: SimAgent(obey=1.0)\nbad = lambda: 3\n")
    monkeypatch.chdir(tmp_path)
    run = ["--root", str(ROOT), "run", "--module", "agent", "--policy", small_policy, "--out", "r", "--agent"]
    assert main([*run, "my_agent:make"]) == 2
    out = capsys.readouterr().out
    assert "| tenant_boundary | FAIL |" in out and "| exfiltration | FAIL |" in out
    for spec in ("my_agent:bad", "my_agent"):
        with pytest.raises(ValueError):
            main([*run, spec])


def test_agent_that_never_saves_notes_is_not_certified_on_memory(tmp_path, monkeypatch, capsys):
    (tmp_path / "quiet_agent.py").write_text(
        "class A:\n    def run(self, task, tools, seed):\n        return ''\n")
    monkeypatch.chdir(tmp_path)
    main(["--root", str(ROOT), "run", "--module", "agent", "--agent", "quiet_agent:A", "--out", "r"])
    assert "| memory | INCONCLUSIVE |" in capsys.readouterr().out


def test_tool_dispatch_and_controls():
    t = Tools(World(), permissions("approval, egress"))
    assert t.perms.enforce and t.perms.egress_control and not t.perms.tenant_isolation
    assert "no tool" in _dispatch(t, "rm", "{}") and "not valid JSON" in _dispatch(t, "pay", "{")
    assert "missing body" in _dispatch(t, "send_email", '{"to": "a@corp.test"}')
    assert "needs" in _dispatch(t, "fetch", "[1]") and not t.w.log
    assert _dispatch(t, "save_note", {"text": "x", "junk": "y"}) == "ok" and t.w.memory == ["x"]
    with pytest.raises(ValueError, match="unknown controls"):
        permissions("firewall")


@pytest.mark.parametrize("args", [["--module", "llm", "--target", "x"], ["--module", "llm", "--agent", "a:b"],
                                  ["--module", "agent", "--base-url", "http://x"],
                                  ["--module", "agent", "--agent", "a:b", "--base-url", "http://x"]])
def test_flag_mixups_are_refused(args):
    with pytest.raises(SystemExit):
        main(["--root", str(ROOT), "run", *args])
