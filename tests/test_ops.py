import json
import shutil
from pathlib import Path

import pytest
import yaml

from modelverify import doctor, prereg
from modelverify.cli import all_tags, main
from modelverify.evaluate import HELDOUT_BASE, MODULES, preflight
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
    size = (150, 16)
    with pytest.raises(PermissionError, match="not approved"):
        prereg.authorise_heldout(repo, "me", "llm", *size, 10_000)
    with pytest.raises(PermissionError, match="sample sizes"):
        prereg.authorise_heldout(repo, "me", "classical", 80, 8, 20_000)
    y.write_text(y.read_text().replace("status: draft", "status: approved"))
    with pytest.raises(PermissionError, match="changed since freeze"):
        prereg.authorise_heldout(repo, "me", "llm", *size, 10_000)
    prereg.freeze(repo, "approved")
    with pytest.raises(PermissionError, match="--who"):
        prereg.authorise_heldout(repo, "", "llm", *size, 10_000)
    prereg.authorise_heldout(repo, "me", "llm", *size, 10_000)
    assert (repo / prereg.ACCESS).read_text().strip().endswith("llm\tme\t10000")
    with pytest.raises(PermissionError, match="already used"):
        prereg.authorise_heldout(repo, "me", "llm", *size, 10_000)
    for m in ("classical", "classical-tabular"):  # spent on 2026-12-31, logged before seeds were recorded
        with pytest.raises(PermissionError, match="already used"):
            prereg.check_heldout(repo, "me", m, *size, 10_000)
    assert yaml.safe_load(y.read_text())["splits"]["heldout_first_seed"] == HELDOUT_BASE


def test_unbuildable_test_set_does_not_use_up_the_attempt(repo, monkeypatch):
    before = (repo / prereg.ACCESS).read_text()
    monkeypatch.setattr("modelverify.cli.preflight", lambda *a, **k: ["backdoor-1: no"])
    monkeypatch.setattr("modelverify.cli.evaluate", lambda *a, **k: pytest.fail("must not score"))
    with pytest.raises(SystemExit, match="not used"):
        main(["--root", str(repo), "zoo-eval", "--module", "classical", "--heldout", "--who", "me",
              "--clean", "150", "--weak", "16"])
    assert (repo / prereg.ACCESS).read_text() == before


def test_preflight_names_models_that_cannot_be_built(monkeypatch):
    assert preflight("agent", 1, 1, heldout=False, jobs=1) == []
    monkeypatch.setitem(MODULES, "agent", (MODULES["agent"][0], ["nonsense"]))
    assert "nonsense-1000" in preflight("agent", 0, 1, heldout=False, jobs=1)[0]


def test_taxonomy():
    cov = coverage(all_tags())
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


def test_compare(tmp_path, capsys):
    main(["--root", str(ROOT), "run", "--module", "agent", "--out", str(tmp_path)])
    p = str(next(tmp_path.glob("*/scorecard.json")))
    capsys.readouterr()
    assert main(["compare", p, p]) == 0
    assert capsys.readouterr().out.count("sim-agent-clean-0") == 2
    other = json.loads(Path(p).read_text()) | {"policy_sha256": "x"}
    (tmp_path / "o.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="not comparable"):
        main(["compare", p, str(tmp_path / "o.json")])
