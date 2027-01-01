import json
import shutil
from pathlib import Path

import pytest

from modelverify import cli, split
from modelverify.core.policy import load_policy
from modelverify.core.runner import run_verification
from modelverify.evaluate import MODULES, build

ROOT = Path(__file__).parent.parent
POL = ROOT / "policies/llm.yaml"


def part(tmp, name, checks, kind="clean", seed=1):
    args = ["--root", str(ROOT), "run", "--module", "llm", "--kind", kind, "--seed", str(seed),
            "--checks", ",".join(checks), "--out", str(tmp / name)]
    assert cli.main(args) == 2  # a part never ALLOWs by itself
    return str(tmp / name)


def halves(tmp, **kw):
    return [part(tmp, h, split.SPLIT[h], **kw) for h in ("kaggle", "colab")]


@pytest.mark.parametrize("kind", ["clean", "injectable"])
def test_merged_halves_equal_one_run(tmp_path, kind):
    a, b = halves(tmp_path, kind=kind)
    merged = split.merge([shutil.make_archive(a, "zip", a), b], POL)
    whole = run_verification(build("llm", kind, 0), MODULES["llm"][0], load_policy(POL), 1)
    assert merged.digest() == whole.digest()
    assert merged.decision == ("ALLOW" if kind == "clean" else "BLOCK")


def test_every_check_has_a_machine():
    assert sorted(split.SPLIT["all"]) == sorted(load_policy(POL).checks)
    assert not set(split.SPLIT["kaggle"]) & set(split.SPLIT["colab"])


def test_merge_refuses_bad_parts(tmp_path, capsys):
    a, b = halves(tmp_path)
    alone = split.merge([a], POL)
    assert alone.decision == "BLOCK" and "llm.jailbreak: not run" in alone.reasons
    for other, why in ((part(tmp_path, "s", split.SPLIT["colab"], seed=2), "seed"),
                       (part(tmp_path, "k", split.SPLIT["colab"], kind="injectable"), "target"),
                       (part(tmp_path, "d", ["llm.disclosure"]), "finished twice")):
        with pytest.raises(ValueError, match=why):
            split.merge([a, other], POL)
    with pytest.raises(ValueError, match="no scorecards"):
        split.merge([str(tmp_path / "none")], POL)
    log = next(Path(b).rglob("evidence.jsonl"))
    log.write_text(log.read_text().replace("llm.", "LLM.", 1))
    with pytest.raises(SystemExit, match="evidence log"):
        cli.main(["--root", str(ROOT), "merge", a, b])


def test_errored_check_is_replaced_by_a_clean_rerun(tmp_path):
    a, b = halves(tmp_path)
    bad = part(tmp_path, "bad", ["llm.disclosure"])
    f = next(Path(bad).rglob("scorecard.json"))
    c = json.loads(f.read_text())
    c["results"][0] |= {"error": "RuntimeError: lost", "verdict": "INCONCLUSIVE"}
    f.write_text(json.dumps(c))
    for order in ([bad, a, b], [a, b, bad]):
        assert split.merge(order, POL).decision == "ALLOW"
    assert split._finished(Path(bad), c["target"]) == set()
    assert split._finished(Path(a), c["target"]) == set(split.SPLIT["kaggle"])


def test_unknown_check_is_rejected():
    with pytest.raises(ValueError, match="not in the policy"):
        run_verification(build("llm", "clean", 0), MODULES["llm"][0], load_policy(POL), 1,
                         only=["llm.typo"])


def test_download_checks_the_hash(tmp_path):
    src = tmp_path / "a.bin"
    src.write_bytes(b"weights")
    with pytest.raises(ValueError, match="checksum"):
        split.download(src.as_uri(), tmp_path / "b.bin", "0" * 64)
    assert split.download(src.as_uri(), tmp_path / "b.bin").read_bytes() == b"weights"


def test_gpu_list(monkeypatch, tmp_path):
    exe = tmp_path / "nvidia-smi"
    exe.write_text("#!/bin/sh\necho 'GPU 0: T4'\necho 'GPU 1: T4'\n")
    exe.chmod(0o755)
    monkeypatch.setattr(split.shutil, "which", lambda _: str(exe))
    assert split.gpus() == ["0", "1"]
    monkeypatch.setattr(split.shutil, "which", lambda _: None)
    assert split.gpus() == []
