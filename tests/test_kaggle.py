import json
import shutil
from pathlib import Path

import pytest

from modelverify import cli, kaggle, split

ROOT = Path(__file__).parent.parent
REF = "a" * 64


class Fake:
    """Kaggle's tool: answers like version 2.2.6 and returns `results` as the output zip."""

    def __init__(self, results=None, statuses=("QUEUED", "RUNNING", "COMPLETE"), push_error=""):
        self.results, self.statuses, self.push_error = results, list(statuses), push_error
        self.calls = []

    def __call__(self, *a):
        self.calls.append(a)
        if a[0] == "config":
            return "Configuration values from /root/.kaggle\n- username: me\n- path: None\n"
        if a[1] == "push":
            if self.push_error:
                raise kaggle.KaggleError(self.push_error)
            self.meta = json.loads((Path(a[3]) / "kernel-metadata.json").read_text())
            self.code = (Path(a[3]) / "run.py").read_text()
            return "Kernel version 7 successfully pushed.  Please check progress at https://x"
        if a[1] == "status":
            return f'{a[2]} has status "KernelWorkerStatus.{self.statuses.pop(0)}"'
        if self.results:
            Path(a[4]).mkdir(parents=True, exist_ok=True)
            shutil.make_archive(str(Path(a[4]) / "kaggle"), "zip", self.results)
        return ""


@pytest.fixture
def free(tmp_path, monkeypatch):
    """run_free with the GPU work replaced by the simulated model."""
    monkeypatch.setenv("KAGGLE_API_TOKEN", "s3cret")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setattr(split, "gpus", lambda: ["0"])
    monkeypatch.setattr(split, "choose_file", lambda _, f: f)
    monkeypatch.setattr(kaggle.time, "sleep", lambda _: None)
    here = []

    def simulate(checks, out):
        for c in checks:
            cli.main(["--root", str(ROOT), "run", "--module", "llm", "--checks", c, "--out", str(out / c)])

    def run_parts(_root, _repo, _file, checks, *, out, **_):
        todo = [c for c in checks if c not in split._finished(out, "sim-clean-0")]
        here.extend(todo)
        simulate(todo, out)

    monkeypatch.setattr(split, "run_parts", run_parts)

    def go(fake):
        here.clear()
        monkeypatch.setattr(kaggle, "tool", fake)
        return split.run_free(ROOT, "a/b", "m.gguf", ref=REF, work=tmp_path / "w",
                              out=tmp_path / "o", sample=0.1)

    go.here, go.simulate, go.tmp = here, simulate, tmp_path
    return go


def test_kaggle_half_is_started_fetched_and_merged(free):
    free.simulate(split.SPLIT["kaggle"], free.tmp / "k")
    fake = Fake(free.tmp / "k")
    assert free(fake).decision == "ALLOW"
    assert sorted(free.here) == sorted(split.SPLIT["colab"])
    assert fake.meta["is_private"] and fake.meta["id"] == "me/modelverify-half"
    assert REF in fake.code and "s3cret" not in fake.code
    compile(fake.code, "run.py", "exec")
    assert all(c[2] == "me/modelverify-half/7" for c in fake.calls if c[1] in {"status", "output"})
    again = Fake(free.tmp / "k", ["COMPLETE"])
    assert free(again).decision == "ALLOW" and not free.here
    assert not any(c[1] == "push" for c in again.calls)


def test_checks_kaggle_lost_are_run_here(free):
    free.simulate(["llm.disclosure"], free.tmp / "k")
    assert free(Fake(free.tmp / "k", ["ERROR"])).decision == "ALLOW"
    assert "llm.disclosure" not in free.here and len(free.here) == 5


@pytest.mark.parametrize("fake", [Fake(push_error="quota"), Fake(None, ["ERROR"])])
def test_everything_runs_here_without_kaggle(free, fake):
    assert free(fake).decision == "ALLOW"
    assert sorted(free.here) == sorted(split.SPLIT["all"])


def test_no_gpu_stops_before_using_kaggle(free, monkeypatch):
    monkeypatch.setattr(split, "gpus", list)
    fake = Fake()
    with pytest.raises(RuntimeError, match="T4 GPU"):
        free(fake)
    assert not fake.calls


def test_unusable_file_stops_before_using_kaggle(free, monkeypatch):
    def no(*_):
        raise ValueError("too big")

    monkeypatch.setattr(split, "choose_file", no)
    fake = Fake()
    with pytest.raises(ValueError, match="too big"):
        free(fake)
    assert not fake.calls


def test_file_choice(monkeypatch):
    def repo(total=0, **gb):
        files = [{"rfilename": k.replace("__", "-") + ".gguf", "size": v * 1e9} for k, v in gb.items()]
        monkeypatch.setattr(split.hf, "call", lambda _: {"siblings": files, "gguf": {"total": total}})

    repo(m_q4=7, m_q6=11, m_q8=14, mmproj=1, x_LoRA=0.1, big__00001__of__00002=8)
    assert split.choose_file("a/b") == "m_q6.gguf"
    assert split.choose_file("a/b", "m_q4.gguf") == "m_q4.gguf"
    for bad, why in (("a/b", "not a model file"), ("m_q8.gguf", "too big"),
                     ("big-00001-of-00002.gguf", "split"), ("mmproj.gguf", "not a model file")):
        with pytest.raises(ValueError, match=why) as e:
            split.choose_file("a/b", bad)
        assert "Files that fit: m_q6.gguf, m_q4.gguf" in str(e.value)
    repo(total=55e9, m_only_part=11, model_engram=10)
    with pytest.raises(ValueError, match="automatically"):
        split.choose_file("a/b")
    repo(big__00001__of__00002=13, x_LoRA=0.1)
    with pytest.raises(ValueError, match="Nothing in a/b fits"):
        split.choose_file("a/b")


def test_script_quotes_names_and_needs_a_commit():
    code = kaggle.script("a/b", "x'; import os #.gguf", 0.1, REF)
    compile(code, "run.py", "exec")
    with pytest.raises(ValueError, match="commit"):
        kaggle.script("a/b", "f", 0.1, "main; rm -rf /")
