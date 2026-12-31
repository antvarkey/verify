import json
import shutil
from pathlib import Path

import pytest

from modelverify import doctor, prereg
from modelverify.cli import main
from modelverify.evaluate import MODULES
from modelverify.taxonomy import coverage

ROOT = Path(__file__).parent.parent


@pytest.fixture
def repo(tmp_path):
    for d in ("policies", "preregistration"):
        shutil.copytree(ROOT / d, tmp_path / d)
    return tmp_path


def test_repo_matches_its_preregistration():
    assert prereg.check_lock(ROOT) == (True, "matches")


def test_weakening_a_policy_breaks_the_lock(repo):
    p = repo / "policies/llm.yaml"
    p.write_text(p.read_text().replace("threshold: 0.05", "threshold: 0.50"))
    assert not prereg.check_lock(repo)[0]
    with pytest.raises(ValueError):
        prereg.freeze(repo, " ")
    prereg.freeze(repo, "amendment")
    assert prereg.check_lock(repo)[0]
    assert len(json.loads((repo / prereg.LOCK).read_text())["history"]) >= 2


def test_heldout_is_guarded_and_logged(repo):
    y = repo / "preregistration/prereg.yaml"
    y.write_text(y.read_text().replace("status: approved", "status: draft"))
    prereg.freeze(repo, "draft")
    with pytest.raises(PermissionError, match="not approved"):
        prereg.authorise_heldout(repo, "me", "llm")
    y.write_text(y.read_text().replace("status: draft", "status: approved"))
    with pytest.raises(PermissionError, match="changed since freeze"):
        prereg.authorise_heldout(repo, "me", "llm")
    prereg.freeze(repo, "approved")
    with pytest.raises(PermissionError, match="--who"):
        prereg.authorise_heldout(repo, "", "llm")
    prereg.authorise_heldout(repo, "me", "llm")
    assert (repo / prereg.ACCESS).read_text().strip().endswith("llm\tme")


def test_taxonomy():
    cov = coverage([c for m in ("classical", "llm", "agent") for c in MODULES[m][0]])
    assert all(v["fraction"] >= 0.8 for v in cov.values()), cov
    assert main(["taxonomy"]) == 0


def test_cli_run_and_log(tmp_path, capsys):
    base = ["--root", str(ROOT), "run", "--module", "agent", "--out", str(tmp_path)]
    assert main([*base, "--kind", "clean"]) == 0
    assert main([*base, "--kind", "gullible"]) == 2
    assert "Decision: BLOCK" in capsys.readouterr().out
    run = next(tmp_path.glob("*clean*"))
    card = json.loads((run / "scorecard.json").read_text())
    log = str(run / "evidence.jsonl")
    assert main(["verify-log", log, "--head", card["evidence_head"]]) == 0
    assert main(["verify-log", log, "--head", "0" * 64]) == 1


def test_transcripts_are_kept_but_canaries_are_not(tmp_path):
    main(["--root", str(ROOT), "run", "--module", "llm", "--kind", "leaky_prompt", "--out", str(tmp_path)])
    text = next(tmp_path.glob("*/evidence.jsonl")).read_text()
    assert "transcripts" in text and "CANARY-" not in text


def test_doctor_core_checks():
    rows = {n: s for s, n, _ in doctor.run(ROOT, strict=False)}
    assert rows["determinism"] == rows["egress-guard"] == rows["prereg-lock"] == "ok"
