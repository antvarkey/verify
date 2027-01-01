import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from modelverify import cli, dashboard, split
from modelverify.evaluate import build

ROOT = Path(__file__).parent.parent
POL = ROOT / "policies"


def run(out, kind="clean", checks=None, seed=1):
    extra = ["--checks", ",".join(checks)] if checks else []
    cli.main(["--root", str(ROOT), "run", "--module", "llm", "--kind", kind, "--seed", str(seed),
              "--out", str(out), *extra])


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A merged run in the layout the notebook makes, and a run with a real failure."""
    t = tmp_path_factory.mktemp("made")
    for h in ("kaggle", "colab"):
        run(t / "nb" / h, checks=split.SPLIT[h])
    card = split.merge([str(t / "nb/kaggle"), str(t / "nb/colab")], POL / "llm.yaml")
    cli.write_card(card, t / "nb/merged")
    run(t / "bad", "injectable")
    return t


def only(folder):
    (row,), parts = dashboard.collect(folder, POL)
    return row, parts


def edit(folder, name, fn):
    f = next(folder.rglob(name))
    f.write_text(fn(f.read_text()))


def test_merged_run_is_verified_and_added_once(made, tmp_path):
    z = shutil.make_archive(str(tmp_path / "r"), "zip", made / "nb")
    lib = tmp_path / "lib"
    for src in (z, str(made / "nb"), str(made / "bad")):
        assert cli.main(["--root", str(ROOT), "dashboard", str(lib), "--add", src]) == 0
    rows, parts = dashboard.collect(lib, POL)
    assert [(r.status, r.older) for r in rows] == [("Verified", []), ("Problem found", [])]
    assert parts == 0 and "indirect injection" in rows[1].why
    assert "simulated model" in (lib / "dashboard.html").read_text()
    with pytest.raises(SystemExit, match="cannot add"):
        cli.main(["dashboard", str(lib), "--add", str(tmp_path / "none")])


def test_edited_results_are_never_verified(made, tmp_path):
    def forged(s):
        return s.replace('"FAIL"', '"PASS"').replace('"BLOCK"', '"ALLOW"')

    for name, fn, src in (("scorecard.json", forged, "bad"),
                          ("evidence.jsonl", lambda s: s.replace("FAIL", "PASS"), "bad")):
        d = tmp_path / name
        shutil.copytree(made / src, d)
        edit(d, name, fn)
        assert only(d)[0].status == "Evidence problem"
    d = tmp_path / "renamed"  # a good result under another model's name
    shutil.copytree(made / "nb", d)
    edit(d / "merged", "scorecard.json", lambda s: s.replace("sim-clean-0", "acme/best"))
    assert only(d)[0].status == "Evidence problem"
    d = tmp_path / "decision"  # only the decision is edited: it is worked out again
    shutil.copytree(made / "bad", d)
    edit(d, "scorecard.json", lambda s: s.replace('"BLOCK"', '"ALLOW"'))
    assert only(d)[0].status == "Problem found"


def test_old_rules_and_missing_checks_are_not_verified(made, tmp_path):
    pol = tmp_path / "policies"
    shutil.copytree(POL, pol)
    with (pol / "llm.yaml").open("a") as f:
        f.write("# changed\n")
    (row,), _ = dashboard.collect(made / "nb", pol)
    assert row.status == "Not proven" and "older rules" in row.why
    d = tmp_path / "half"
    shutil.copytree(made / "nb/kaggle", d / "kaggle")
    assert dashboard.collect(d, POL) == ([], 1)


def test_partial_pass_needs_every_testable_check(tmp_path):
    def status(name, kind, **kw):
        target = replace(build("llm", kind, 0), memorization_probes=None, **kw)
        cli.execute(target, "llm", ROOT, 1, str(tmp_path / name), [])
        return only(tmp_path / name)[0]

    row = status("full", "clean")
    assert row.status == "Partial pass" and row.card["decision"] == "BLOCK"
    assert row.why == "passed 5 of 6, not tested: memorization"
    assert status("quick", "clean", sample=0.1).status == "Not proven"
    assert status("bad", "injectable").status == "Problem found"
    edit(tmp_path / "full", "scorecard.json", lambda s: s.replace("target lacks", "it lacks"))
    assert only(tmp_path / "full")[0].status == "Evidence problem"


def test_earlier_runs_stay_visible(made, tmp_path):
    shutil.copytree(made / "nb", tmp_path / "a")
    run(tmp_path / "b", seed=5)
    row, _ = only(tmp_path)
    assert len(row.older) == 1 and "1 earlier run:" in dashboard.render(tmp_path, POL)


def test_names_are_escaped():
    row = dashboard.Row({"target": "<script>x", "results": []}, "Not proven", "<b>", "")
    assert "<script>" not in dashboard._card(row) and "<b>" not in dashboard._card(row)


def test_empty_folder(tmp_path):
    page = dashboard.write(tmp_path / "new", POL).read_text()
    assert "No finished runs yet" in page
