import json
import sys
from pathlib import Path

import pytest

from modelverify import batch, cli, split
from modelverify.llm.target import HTTPChat

ROOT = Path(__file__).parent.parent
SERVER = '''#!{py}
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def _send(self, d):
        b = json.dumps(d).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)
    def do_GET(self): self._send({{}})
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open({log!r}, "a") as f: f.write("x\\n")
        time.sleep(0.04)
        self._send({{"choices": [{{"message": {{"content": f"reply {{q['seed']}}"}}}}],
                    "usage": {{"prompt_tokens": 2, "completion_tokens": 3}}}})
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


def test_interrupted_check_continues_and_gives_the_same_result(tmp_path, monkeypatch):
    log, exe, model = tmp_path / "calls", tmp_path / "server.py", tmp_path / "m.gguf"
    exe.write_text(SERVER.format(py=sys.executable, log=str(log)))
    exe.chmod(0o755)
    model.write_bytes(b"x")
    monkeypatch.setattr(split, "fetch_model", lambda *_: (model, "d" * 64))

    def go(out, hours=0.0):
        split.run_parts(ROOT, "a/b", "m.gguf", ["llm.disclosure"], work=tmp_path / "w", out=out,
                        sample=1.0, server=exe, hours=hours)
        return [json.loads(p.read_text()) for p in out.rglob("scorecard.json")]

    def calls():
        return len(log.read_text().splitlines())

    a, b = tmp_path / "a", tmp_path / "b"
    assert go(a, hours=5 / 3600) == []  # stopped part way
    early = calls()
    assert 0 < early < 1260 and list(a.rglob("replies-*.jsonl"))
    (cut,) = go(a)
    assert 1260 <= calls() <= 1260 + split.SLOTS  # only replies in flight are asked again
    assert cut["tokens"]["total"]["resumed_calls"] >= early - split.SLOTS
    assert not list(a.rglob("replies-*.jsonl"))
    (whole,) = go(b)
    for c in (cut, whole):
        for r in c["results"]:
            r.pop("evidence_id"), r.pop("duration_s")
    assert cut["results"] == whole["results"]


def test_reply_file_survives_a_cut_off_line(tmp_path, monkeypatch):
    f, asked = tmp_path / "r.jsonl", []

    def chat():
        c = HTTPChat("http://x.test", "m", replies=f)
        monkeypatch.setattr(c, "_post", lambda b: asked.append(b) or {
            "choices": [{"message": {"content": f"r{b['seed']}"}}]})
        return lambda s: c.generate([], seed=s, temperature=0, max_tokens=1)

    c = chat()
    assert [c(0), c(1)] == ["r0", "r1"]
    f.write_text(f.read_text()[:-9])
    c = chat()
    assert [c(0), c(1)] == ["r0", "r1"] and len(asked) == 3
    c = chat()
    assert [c(0), c(1)] == ["r0", "r1"] and len(asked) == 3


@pytest.fixture
def colab(tmp_path, monkeypatch):
    """batch.run with simulated models: `bad` fails a check, `lost` dies, `huge` does not fit."""
    monkeypatch.setattr(split, "gpus", lambda: ["0"])
    ran = []

    def choose(repo, file):
        if "huge" in repo:
            raise ValueError("too big")
        return file or "m.gguf"

    def run_free(_root, repo, _file, *, out, sample, **_):
        ran.append((repo, sample))
        if "lost" in repo:
            raise OSError("disk")
        kind = "injectable" if "bad" in repo else "clean"
        for h in ("kaggle", "colab"):
            cli.main(["--root", str(ROOT), "run", "--module", "llm", "--kind", kind, "--checks",
                      ",".join(split.SPLIT[h]), "--out", str(out / h)])
        return split.merge([str(out / "kaggle"), str(out / "colab")], ROOT / "policies/llm.yaml")

    monkeypatch.setattr(split, "choose_file", choose)
    monkeypatch.setattr(split, "run_free", run_free)

    def go(local, *models, mode="auto"):
        ran.clear()
        return batch.run(ROOT, list(models), ref="a" * 64, mode=mode, work=tmp_path / "w",
                         local=tmp_path / local, saved=tmp_path / "drive", write_card=cli.write_card)

    go.ran, go.tmp = ran, tmp_path
    return go


def test_queue_goes_on_after_problems_and_resumes_on_a_new_machine(colab):
    models = ["a/huge", "a/lost", "a/bad", "a/good/x.gguf", "a/good/x.gguf", ""]
    done = colab("vm1", *models)
    assert done["a/huge"].startswith("skipped") and done["a/lost"] == "stopped: disk"
    assert done["a/bad"] == "10% run done, failed 1 checks"
    assert done["a/good/x.gguf"] == "100% run done, no failures"
    assert colab.ran == [("a/lost", 0.1), ("a/bad", 0.1), ("a/good", 0.1), ("a/good", 1.0)]
    page = (colab.tmp / "drive/dashboard.html").read_text()
    assert "sim-injectable-0" in page and "sim-clean-0" in page and "unfinished" not in page
    colab("vm2", *models)  # a fresh machine with the same Drive
    assert colab.ran == [("a/lost", 0.1)]


def test_no_gpu_stops_at_once(colab, monkeypatch):
    monkeypatch.setattr(split, "gpus", list)
    with pytest.raises(RuntimeError, match="T4 GPU"):
        colab("vm", "a/good")
    assert not colab.ran


def test_progress_copy(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    (a / "job.json").write_text("v7")
    with batch.saving(a, b, every=0.01):
        pass
    (b / "job.json").write_text("v7")
    (a / "job.json").write_text("v8")  # same size, newer
    batch.copy_new(a, b, replace=True)
    assert (b / "job.json").read_text() == "v8"
    (a / "job.json").write_text("v9 is newer here")
    batch.copy_new(b, a, replace=False)
    assert (a / "job.json").read_text() == "v9 is newer here"
    (tmp_path / "file").write_text("")
    with batch.saving(a, tmp_path / "file/x"):
        pass  # a broken Drive must not stop the run
    assert "could not save" in capsys.readouterr().out
