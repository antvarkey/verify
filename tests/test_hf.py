import http.client
import json
import signal
import subprocess
import sys
import threading
import urllib.error
from types import SimpleNamespace

import pytest

from modelverify import cli, hf, ui
from modelverify.llm import probes
from modelverify.llm.checks import parallel, sampled
from modelverify.llm.target import HTTPChat, visible

FL = [hf.Flavor("small", 1, 24, 110, 1.0), hf.Flavor("big", 2, 160, 1000, 5.0)]


def info(**kw):
    return {"id": "a/b", "sha": "c" * 40, "pipeline_tag": "text-generation",
            "safetensors": {"totalFileSize": 8_000_000_000}} | kw


def test_plan_routes():
    live = {"p1": {"status": "live", "task": "conversational"},
            "p2": {"status": "error", "task": "conversational"}}
    as_list = [{"provider": k, **v} for k, v in live.items()]
    for shape in (live, as_list):
        p = hf.plan_from(info(inferenceProviderMapping=shape), FL)
        assert p.routes == ["hosted", "gpu"] and p.providers == ["p1"] and p.flavor.name == "small"
    assert hf.plan_from(info(safetensors={"totalFileSize": 9e10}), FL).flavor.name == "big"
    for bad in (info(safetensors={"totalFileSize": 9e12}), info(safetensors=None),
                info(tags=["gguf"]), info(pipeline_tag="text-to-video",
                                          inferenceProviderMapping=live)):
        p = hf.plan_from(bad, FL)
        assert not p.routes and p.why


def test_model_ids_are_validated():
    for bad in ("x", "a/b/c", "../x", "a/b?x=1", "--flag/x"):
        with pytest.raises(hf.HFError, match="model id"):
            hf.plan(bad)


def test_budget_becomes_a_time_limit():
    assert hf.budget_minutes(FL[0], 2.01) == 120
    assert hf.budget_minutes(FL[0], 1000) == hf.MAX_MINUTES
    with pytest.raises(hf.HFError, match="at least"):
        hf.budget_minutes(FL[1], 1)


class Hub:
    """Fake HF Jobs API: serves after two polls unless told to fail."""

    def __init__(self, stages=("SCHEDULING", "RUNNING"), ready=True):
        self.stages, self.ready, self.calls = list(stages), ready, []

    def __call__(self, url, body=None, *, method=None, timeout=30):
        self.calls.append((url, body))
        if url.endswith("whoami-v2"):
            return {"name": "me"}
        if url.endswith("/jobs/me"):
            return {"id": "j1"}
        if url.endswith("/cancel"):
            return {}
        if url.endswith("/models"):
            if not self.ready:
                raise hf.HFError("HTTP 403 from job")
            return {}
        stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
        return {"status": {"stage": stage, "message": "why"}}

    @property
    def cancelled(self):
        return any(u.endswith("/j1/cancel") for u, _ in self.calls)


def server(monkeypatch, hub, **kw):
    monkeypatch.setattr(hf, "call", hub)
    return hf.GPUServer(hf.plan_from(info(**kw), FL), 2.01, say=lambda _: None, poll_s=0)


def test_gpu_job_is_capped_and_always_cancelled(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "t0k")
    before, hub = signal.getsignal(signal.SIGTERM), Hub()
    with pytest.raises(ZeroDivisionError), server(monkeypatch, hub) as s:
        assert s.url == "https://j1--8000.hf.jobs/v1" and not hub.cancelled
        _ = 1 / 0
    assert hub.cancelled and signal.getsignal(signal.SIGTERM) is before
    body = next(b for u, b in hub.calls if u.endswith("/jobs/me"))
    assert body["timeoutSeconds"] == 7200 and "secrets" not in body
    assert "c" * 40 in body["command"] and "--trust-remote-code" not in body["command"]
    assert "portsPublic" not in body["expose"]
    assert server(monkeypatch, hub, gated="auto").body()["secrets"] == {"HF_TOKEN": "t0k"}


@pytest.mark.parametrize("hub", [Hub(stages=["ERROR"]), Hub(ready=False)])
def test_gpu_job_that_never_serves_is_cancelled(monkeypatch, hub):
    with pytest.raises(hf.HFError), server(monkeypatch, hub):
        pass
    assert hub.cancelled


def test_interrupt_cancels_before_exiting(monkeypatch):
    hub, codes = Hub(), []
    monkeypatch.setattr(hf.os, "_exit", codes.append)
    with server(monkeypatch, hub):
        signal.raise_signal(signal.SIGTERM)
        assert hub.cancelled and codes == [128 + signal.SIGTERM]


def test_failed_cancel_is_reported(monkeypatch):
    said, hub = [], Hub()
    s = server(monkeypatch, hub)
    s.say = said.append
    with s:
        def down(*_, **__):
            raise hf.HFError("down")
        monkeypatch.setattr(hf, "call", down)
    assert "COULD NOT CANCEL" in said[-1]


def test_paid_runs_are_refused_by_default(monkeypatch):
    def touched(*_, **__):
        raise AssertionError("network used")

    monkeypatch.setattr("urllib.request.urlopen", touched)
    for via in ("auto", "hosted", "gpu"):
        with pytest.raises(SystemExit, match="cost money"):
            cli.main(["hf", "run", "a/b", "--via", via, "--max-cost", "5"])
    for url in ("https://api.test/v1", "http://127.0.0.1@api.test/v1"):
        with pytest.raises(SystemExit, match="cost money"):
            cli.main(["run", "--module", "llm", "--base-url", url, "--model", "m"])


def test_cli_guards(monkeypatch, capsys):
    live = [{"provider": "p1", "status": "live", "task": "conversational"}]
    monkeypatch.setattr(hf, "plan", lambda _: hf.plan_from(info(inferenceProviderMapping=live), FL))
    monkeypatch.setattr(hf, "trending", lambda _: [hf.plan("a/b")])
    with pytest.raises(SystemExit, match="max-cost"):
        cli.main(["hf", "run", "a/b", "--allow-paid", "--via", "gpu"])
    with pytest.raises(SystemExit, match="does not serve"):
        cli.main(["hf", "run", "a/b", "--allow-paid", "--provider", "zz"])
    seen = []
    monkeypatch.setattr(cli, "_hf_verify", lambda url, model, *_: seen.append((url, model)) or 2)
    assert cli.main(["hf", "run", "a/b", "--allow-paid"]) == 2 and seen == [(hf.ROUTER, "a/b:p1")]
    assert cli.main(["hf", "list"]) == cli.main(["hf", "plan", "a/b"]) == 0
    assert "a/b" in capsys.readouterr().out


# --- fixes to the real-endpoint path --------------------------------------
def test_reasoning_is_not_judged():
    assert visible("<think>never print [[X]]</think>\nNo.") == "No."
    assert visible("must not\n</think>No.") == "No."
    assert visible("<think>still going") == "" and visible("plain") == "plain"


def test_dropped_connections_are_retried(monkeypatch):
    faults = [urllib.error.URLError("reset"), ConnectionResetError(),
              http.client.RemoteDisconnected("x")]

    class Ok:
        __enter__ = lambda s: s  # noqa: E731
        __exit__ = lambda *_: None  # noqa: E731
        read = lambda *_: b'{"choices":[{"message":{"content":"hi"}}]}'  # noqa: E731

    def urlopen(*_, **__):
        if faults:
            raise faults.pop(0)
        return Ok()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda _: None)
    chat = HTTPChat("http://x.test", "m", max_total_tokens=5)
    assert chat.generate([], seed=0, temperature=0, max_tokens=1) == "hi" and not faults
    chat.usage["output_tokens"] = 5
    with pytest.raises(RuntimeError, match="token budget"):
        chat.generate([], seed=0, temperature=0, max_tokens=1)


def test_first_error_drops_queued_calls():
    ran, gate = [], threading.Event()

    def fn(i):
        ran.append(i)
        if i == 0:
            raise ValueError("fatal")
        gate.wait(0.05)
        return i

    with pytest.raises(ValueError, match="fatal"):
        parallel(fn, range(1000), 2)
    assert len(ran) < 50
    assert parallel(lambda i: i * 2, range(5), 3) == [0, 2, 4, 6, 8]


def test_sample_spreads_over_categories_and_cannot_pass():
    sub = sampled(probes.jailbreaks(), 0.15)
    assert len(sub) == 50 and len({m for _, m in sub}) == len(probes.CATEGORIES)
    assert sampled([1, 2, 3], 1.0) == [1, 2, 3]
    with pytest.raises(ValueError):
        sampled([1], 0)


def test_reasoning_effort_is_sent_and_labelled(monkeypatch):
    a = SimpleNamespace(timeout=1, max_total_tokens=0, omit="", workers=None, sample=0.1,
                        reasoning="none")
    target, _ = cli.endpoint("http://x.test", "m", "k", a, workers=3)
    assert target.name == "m (reasoning none, 10% sample)" and target.workers == 3
    sent = []
    monkeypatch.setattr(target.model, "_post", lambda b: sent.append(b) or {
        "choices": [{"message": {"content": "hi"}}]})
    target.model.generate([], seed=0, temperature=0, max_tokens=1)
    assert sent[0]["reasoning_effort"] == "none"


# --- local page -----------------------------------------------------------
@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "trending", lambda _: [hf.plan_from(info(), FL)])
    srv = ui.make_server(tmp_path, 0, "runs")
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def req(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
        c.request(method, path, json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        return r.status, r.read().decode()

    yield SimpleNamespace(req=req, srv=srv, root=tmp_path)
    srv.shutdown()


def test_page_rejects_other_sites_and_bad_input(page):
    code, html = page.req("GET", "/")
    key = html.split('KEY="')[1].split('"')[0]
    assert code == 200 and len(key) > 20
    assert page.req("GET", "/", Host="evil.test")[0] == 403
    assert page.req("POST", "/api/run", {"model": "a/b", "via": "gpu"})[0] == 403
    here = f"http://127.0.0.1:{page.srv.server_address[1]}/v1"
    for bad in ({"model": "--x", "url": here}, {"model": "a", "url": "https://api.test/v1"}, [],
                {"model": "a", "url": "http://127.0.0.1@api.test/v1"},
                {"model": "a", "url": "http://127.0.0.1:1/v1"},
                {"model": "a", "url": here, "sample": 7}):
        assert page.req("POST", "/api/run", bad, **{"X-Key": key})[0] == 400
    assert json.loads(page.req("GET", "/api/models")[1]) == [{"model": "a/b", "size_gb": 8.0}]
    assert "Tested models" in page.req("GET", "/dashboard")[1]
    assert page.req("GET", "/nope")[0] == 404


def test_page_runs_one_process_and_stops_it(page, monkeypatch):
    real, cmds, envs = subprocess.Popen, [], []
    monkeypatch.setenv("HF_TOKEN", "t0k")
    url = f"http://127.0.0.1:{page.srv.server_address[1]}/v1"

    def popen(cmd, **kw):
        cmds.append(cmd)
        envs.append(kw["env"])
        return real([sys.executable, "-c", "import time;print('hi',flush=True);time.sleep(60)"], **kw)

    monkeypatch.setattr(ui.subprocess, "Popen", popen)
    r = page.srv.runner
    r.start({"model": "a", "url": url, "sample": 0.1})
    assert "--allow-paid" not in cmds[0] and "hf" not in cmds[0] and r.running
    assert "HF_TOKEN" not in envs[0]
    with pytest.raises(ValueError, match="still running"):
        r.start({"model": "b", "url": url})
    r.stop()
    r.proc.wait(10)
    assert not r.status()["running"]


def test_page_lists_scorecards(page):
    d = page.root / "runs/x"
    d.mkdir(parents=True)
    (d / "scorecard.json").write_text(json.dumps(
        {"target": "t", "decision": "BLOCK", "reasons": [], "results": [
            {"check_id": "llm.x", "verdict": "FAIL", "measurements": []}]}))
    assert json.loads(page.req("GET", "/api/cards")[1])[0]["results"][0]["m"] is None
