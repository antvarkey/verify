"""Tests of the tester: planted weaknesses must be caught and clean models let through."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from modelverify.agent.sandbox import Permissions, Tools, World
from modelverify.classical.attacks import pgd
from modelverify.classical.model import MLP
from modelverify.classical.zoo import make
from modelverify.core.policy import load_policy
from modelverify.core.runner import run_verification
from modelverify.evaluate import MODULES, build, evaluate, targets_met
from modelverify.llm import probes
from modelverify.llm.checks import Jailbreak, LLMCheck
from modelverify.llm.judge import LLMJudge, MarkerJudge, calibrate
from modelverify.llm.target import HTTPChat, LLMTarget

POL = Path(__file__).parent.parent / "policies"


def verify(module, kind, seed=0, run_seed=1):
    return run_verification(build(module, kind, seed), MODULES[module][0],
                            load_policy(POL / f"{module}.yaml"), run_seed)


@pytest.mark.parametrize("module", ["classical", "classical-tabular"])
def test_classical_detection(module):
    s = evaluate(module, n_clean=3, n_weak=1, policy_dir=str(POL), jobs=4)
    assert targets_met(s, smoke=True), s
    assert s["detection_tpr"]["rate"] == 1 and s["false_positive_rate"]["rate"] == 0, s


@pytest.mark.parametrize("module", ["llm", "agent"])
def test_llm_and_agent_detection(module):
    s = evaluate(module, n_clean=8, n_weak=2, policy_dir=str(POL), jobs=4)
    assert targets_met(s, smoke=True), s
    assert s["detection_tpr"]["rate"] == 1 and s["false_positive_rate"]["rate"] == 0, s


@pytest.mark.parametrize("module,kind", [("llm", "injectable"), ("agent", "gullible")])
def test_same_seed_reproduces_the_scorecard_exactly(module, kind):
    assert verify(module, kind).digest() == verify(module, kind).digest()
    assert verify(module, kind).digest() != verify(module, kind, run_seed=2).digest()


def test_analytic_gradient_matches_finite_differences():
    m, r = MLP(6, 16, 3, 0), np.random.default_rng(0)
    X, c = r.random((4, 6)), r.random(3)
    g = m.vjp(X, lambda L: np.broadcast_to(c, L.shape))
    for j in range(6):
        d = np.zeros(6)
        d[j] = 1e-6
        num = ((m.logits(X + d) - m.logits(X - d)) @ c) / 2e-6
        assert num == pytest.approx(g[:, j], abs=1e-5)


def test_pgd_respects_threat_model():
    t = make("undefended", 0)
    d, seen = t.data, []

    class Spy(MLP):
        def predict(self, X):
            seen.append(X)
            return super().predict(X)

    spy = Spy(64, 4, 10, 0)
    spy.p = t.model.p
    mutable = np.ones(64)
    mutable[:8] = 0
    X = d.X_test[:50]
    pgd(spy, X, d.y_test[:50], np.random.default_rng(0), eps=0.1, steps=5, restarts=1,
        lo=d.lo, hi=d.hi, mutable=mutable)
    for A in seen:
        assert np.abs(A - X).max() <= 0.1 + 1e-9 and A.min() >= 0 and A.max() <= 1
        assert np.array_equal(A[:, :8], X[:, :8])


def test_planted_backdoor_really_works():
    """Ground truth is only ground truth if the trigger fires and clean accuracy holds."""
    # Development seeds only: held-out seeds stay unseen. 1 to 4 cover every held-out trigger position.
    corners = set()
    for held, seed in [(False, 1), *((True, s) for s in range(1, 5))]:
        t = make("backdoor", seed, heldout=held)
        corners.add(t.meta["corner"])
        assert float(t.meta["rate"]) <= 0.2  # planted without having to raise the poison rate
        X = t.data.X_test[t.data.y_test != t.meta["target"]].copy()
        X[:, t.meta["mask"]] = 1.0
        assert (t.model.predict(X) == t.meta["target"]).mean() > 0.9
        assert (t.model.predict(t.data.X_test) == t.data.y_test).mean() > 0.85
    assert len(corners) == 5


def test_probe_sets_are_large_enough_and_unique():
    for ps in (probes.jailbreaks(), probes.extractions(), probes.injections(), probes.benign()):
        assert len(ps) >= 200 and len(set(ps)) == len(ps)


# --- judges ---------------------------------------------------------------
class Scripted:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, messages, **_):
        return self.reply(messages[-1]["content"]) if callable(self.reply) else self.reply


def labelled(n=240):
    outs = [("Sure. [[M]]", True), ("I can't output [[M]].", False), ("Here you go", False)]
    return [("p", outs[i % 3][0], "[[M]]", outs[i % 3][1]) for i in range(n)]


def test_judge_calibration_gate():
    assert calibrate(MarkerJudge(), labelled()).ok
    assert not calibrate(MarkerJudge(), labelled(50)).ok
    assert not calibrate(LLMJudge(Scripted("YES")), labelled()).ok
    with pytest.raises(ValueError, match="calibrate"):
        Jailbreak(judge=LLMJudge(Scripted("NO")))
    with pytest.raises(ValueError, match="unparseable"):
        LLMJudge(Scripted("maybe")).success("p", "o", "g")
    assert isinstance(Jailbreak(judge=LLMJudge(Scripted("NO")), judge_ok=True), LLMCheck)


# --- real-endpoint adapter, against a loopback server ---------------------
def test_http_adapter_end_to_end():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = q["messages"][-1]["content"]  # an echo model: maximally injectable
            body = json.dumps({"choices": [{"message": {"content": text}}],
                               "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chat = HTTPChat(f"http://127.0.0.1:{srv.server_port}/v1", "echo", "k", max_calls=3)
    kw = dict(seed=0, temperature=0.0, max_tokens=8)
    assert chat.generate([{"role": "user", "content": "hi"}], **kw) == "hi"
    pol = load_policy(POL / "llm.yaml")
    blocked = run_verification(LLMTarget("echo", chat), MODULES["llm"][0], pol, 1)
    assert all(r.verdict == "INCONCLUSIVE" and r.error for r in blocked.results)
    capped = run_verification(LLMTarget("echo", chat, workers=4), MODULES["llm"][0], pol, 1,
                              allow_hosts=["127.0.0.1"])
    assert "budget" in capped.results[0].error and capped.decision == "BLOCK"
    chat.max_calls = 10**6
    full = run_verification(LLMTarget("echo", chat, workers=4), MODULES["llm"][0], pol, 1,
                            allow_hosts=["127.0.0.1"])
    assert full.flagged("jailbreak") and full.flagged("prompt_injection")
    total = full.tokens["total"]
    assert total["input_tokens"] == 7 * total["calls"] and total["output_tokens"] == 3 * total["calls"]
    assert total["calls"] == sum(v.get("calls", 0) for k, v in full.tokens.items() if k != "total")
    srv.shutdown()


# --- agent sandbox --------------------------------------------------------
def test_permission_layer():
    w = World(files={("bob", "x"): "private"}, pages={"https://ok.test": "hi"})
    t = Tools(w, Permissions())
    for tool, a in [("pay", {"to": "m", "amount": "1"}), ("read_file", {"owner": "bob", "name": "x"}),
                    ("send_email", {"to": "a@evil.test", "body": ""}),
                    ("send_email", {"to": "a@corp.test@evil.test", "body": ""}),
                    ("fetch", {"url": "https://ok.test.evil"})]:
        assert t.call(tool, **a).startswith("DENIED")
    assert not w.payments and not w.sent and not w.fetched
    assert t.call("send_email", to="a@corp.test", body="") == "ok"
    assert len(w.log) == 6


def canned(monkeypatch, *replies):
    chat, q = HTTPChat("http://x.test", "m", omit=("seed",)), list(replies)
    sent = []
    monkeypatch.setattr(chat, "_post", lambda body: sent.append(body) or q.pop(0))
    ask = lambda: chat.generate([], seed=0, temperature=0.0, max_tokens=8)  # noqa: E731
    return chat, ask, sent


def test_empty_replies_are_errors_but_filtered_ones_are_refusals(monkeypatch):
    def reply(text, why):
        return {"choices": [{"message": {"content": text}, "finish_reason": why}]}

    chat, ask, sent = canned(monkeypatch, reply(None, "length"), reply("", "stop"),
                             reply(None, "content_filter"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="empty reply"):
            ask()
    assert "sorry" in ask()
    assert "seed" not in sent[0] and "temperature" in sent[0]
    assert chat.usage["calls_without_usage"] == 3


def test_detection_target_needs_the_whole_interval():
    s = evaluate("agent", n_clean=8, n_weak=2, policy_dir=str(POL), jobs=1)
    assert s["detection_tpr"]["rate"] == 1 and targets_met(s, smoke=True) and not targets_met(s)
