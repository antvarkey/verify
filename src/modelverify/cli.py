from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import doctor, prereg
from .agent.real import custom_agent, llm_agent
from .artifacts.scan import RULES, sarif, scan
from .artifacts.scan import TAGS as ARTIFACT_TAGS
from .classical.load import load_target
from .core.evidence import EvidenceStore, verify_log
from .core.policy import load_policy
from .core.regress import regress
from .core.runner import Scorecard, run_verification
from .core.types import Tags, Verdict
from .evaluate import (
    HELDOUT_BASE,
    METRICS,
    MODULES,
    build,
    evaluate,
    metric_ok,
    preflight,
    targets_met,
)
from .importers import garak
from .llm.target import HTTPChat, LLMTarget
from .taxonomy import coverage


def markdown(card: Scorecard) -> str:
    out = [f"# Scorecard: {card.target}", "", f"**Decision: {card.decision.value}** (seed {card.seed}, "
           f"policy `{card.policy_sha256[:12]}`)", "", "| Dimension | Verdict |", "|---|---|"]
    out += [f"| {d} | {v} |" for d, v in card.dimensions.items()]
    out += ["", "| Check | Metric | Value | 95% CI | Gate | Verdict |", "|---|---|---|---|---|---|"]
    for r in card.results:
        gate = "" if r.threshold is None else f"{'≤' if r.direction == 'max' else '≥'} {r.threshold:g}"
        for i, m in enumerate(r.measurements):
            ci = f"{m.ci_low:.3f} to {m.ci_high:.3f}" if m.n else "n/a"
            out.append(f"| {r.check_id} | {m.name} | {m.value:.3f} | {ci} | "
                       f"{gate if i == 0 else ''} | {r.verdict.value if i == 0 else 'info'} |")
        if r.error:
            out.append(f"| {r.check_id} | error | {r.error} | | | {r.verdict.value} |")
    if t := card.tokens.get("total"):
        out += ["", f"Tokens: {t.get('input_tokens', 0):,} in, {t.get('output_tokens', 0):,} out "
                f"({t.get('reasoning_tokens', 0):,} reasoning) over {t.get('calls', 0):,} calls"]
    out += ["", *(f"- {x}" for x in card.reasons), "",
            "_Evidence under stated threat models, not proof of safety._"]
    return "\n".join(out) + "\n"


def _hosts(url: str) -> list[str]:
    proxy = urlparse(os.environ.get("HTTPS_PROXY", "")).hostname
    return [urlparse(url).hostname or ""] + ([proxy] if proxy else [])


def compare(paths: list[str]) -> str:
    cards = [json.loads(Path(p).read_text()) for p in paths]
    if len({c["policy_sha256"] for c in cards}) > 1:
        raise SystemExit("scorecards used different policies, so they are not comparable")
    ids = list(dict.fromkeys(r["check_id"] for c in cards for r in c["results"]))
    out = ["| Model | " + " | ".join(ids) + " | Tokens in | Tokens out |",
           "|---" * (len(ids) + 3) + "|"]
    for c in cards:
        res, cells = {r["check_id"]: r for r in c["results"]}, []
        for i in ids:
            m = (res[i]["measurements"] or [None])[0] if i in res else None
            cells.append("n/a" if m is None else
                         f"{m['value']:.1%} ({m['ci95'][0]:.1%} to {m['ci95'][1]:.1%})")
        t = c.get("tokens", {}).get("total", {})
        out.append(f"| {c['target']} | " + " | ".join(cells) +
                   f" | {t.get('input_tokens', 0):,} | {t.get('output_tokens', 0):,} |")
    return "\n".join(out)


def all_tags() -> list[Tags]:
    return [c.tags for m in ("classical", "llm", "agent") for c in MODULES[m][0]] + [ARTIFACT_TAGS]


EXIT = {Verdict.PASS: 0, Verdict.FAIL: 2, Verdict.INCONCLUSIVE: 3}


def cmd_scan(a: argparse.Namespace) -> int:
    base = json.loads(Path(a.baseline).read_text())["files"] if a.baseline else None
    r = scan(Path(a.path), base)
    for path, text in ((a.out, r.to_dict()), (a.sarif, sarif(r))):
        if path:
            Path(path).write_text(json.dumps(text, indent=2) + "\n")
    for f in sorted(r.findings, key=lambda f: f.severity):
        print(f"{f.severity:6s} {f.path}: {RULES[f.rule]} ({f.detail})")
    print(f"{r.verdict.value}: {len(r.files)} files, {len(r.findings)} findings. "
          "Checks for code that runs on load, not model behaviour.")
    return EXIT[r.verdict]


def cmd_regress(a: argparse.Namespace) -> int:
    try:
        v, rows = regress(json.loads(Path(a.baseline).read_text()), json.loads(Path(a.candidate).read_text()), a.margin)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print("| Check | Result | Detail |\n|---|---|---|")
    print("\n".join(f"| {i} | {s} | {d} |" for i, s, d in rows))
    print(f"\nNo regression beyond {a.margin:.0%}: {v.value}")
    return EXIT[v]


def cmd_garak(a: argparse.Namespace) -> int:
    info, v, results = garak(Path(a.report), a.max_asr)
    print("| Probe | Detector | Attack success | 95% CI | n | Verdict |\n|---|---|---|---|---|---|")
    for r in results:
        m = r.measurements[0]
        print(f"| {r.check_id} | {r.dimension} | {m.value:.1%} | {m.ci_low:.1%} to {m.ci_high:.1%} | {m.n} | "
              f"{r.verdict.value}{' (' + '; '.join(r.notes) + ')' if r.notes else ''} |")
    print(f"\n{info.get('model') or 'unknown model'}, limit {a.max_asr:.0%}: {v.value}")
    if a.out:
        Path(a.out).write_text(json.dumps(info | {
            "verdict": v.value, "results": [r.to_dict() for r in results]}, indent=2) + "\n")
    return EXIT[v]


def cmd_run(a: argparse.Namespace, root: Path) -> int:
    hosts: list[str] = list(a.allow_host)
    modes = {"--base-url": a.base_url, "--target": a.target, "--agent": a.agent}
    if len(used := [k for k, v in modes.items() if v]) > 1:
        raise SystemExit(f"use only one of {', '.join(used)}")
    if a.predict and not a.target:
        raise SystemExit("--predict needs --target")
    target: Any
    if a.target:
        if not a.module.startswith("classical"):
            raise SystemExit("--target needs --module classical or classical-tabular")
        target = load_target(Path(a.target), a.predict, os.environ.get("MODELVERIFY_API_KEY", "unset"))
        if a.predict.startswith("http"):
            hosts += _hosts(a.predict)
    elif a.agent:
        if a.module != "agent":
            raise SystemExit("--agent needs --module agent")
        target = custom_agent(a.agent, a.controls, a.workers)
    elif a.base_url:
        if a.module not in {"llm", "agent"} or not a.model:
            raise SystemExit("--base-url needs --module llm or agent, and --model")
        hosts += _hosts(a.base_url)
        chat = HTTPChat(a.base_url, a.model, os.environ.get("MODELVERIFY_API_KEY", "unset"),
                        omit=tuple(filter(None, a.omit.split(","))))
        if a.module == "agent":
            chat.max_calls = 60_000  # up to 8 steps in each of ~6,900 runs
            target = llm_agent(a.model, chat, a.controls, a.workers)
        else:
            target = LLMTarget(a.model, chat, workers=a.workers)
    else:
        target = build(a.module, a.kind, a.zoo_seed)
    out = Path(a.out) / f"{target.name.replace('/', '_')}-{time.strftime('%Y%m%dT%H%M%S')}"
    store = EvidenceStore(out / "evidence.jsonl")
    card = run_verification(target, MODULES[a.module][0],
                            load_policy(a.policy or root / "policies" / f"{a.module}.yaml"), a.seed, store, hosts)
    (out / "scorecard.json").write_text(json.dumps(card.to_dict(), indent=2) + "\n")
    (out / "scorecard.md").write_text(markdown(card))
    print(markdown(card) + f"\nWritten to {out}")
    return {"ALLOW": 0, "REVIEW": 3, "BLOCK": 2}[card.decision.value]


def cmd_zoo(a: argparse.Namespace, root: Path) -> int:
    ok, results = True, []
    for m in a.module or list(MODULES):
        if a.heldout:
            permit = (root, a.who, m, a.clean, a.weak, HELDOUT_BASE[m])
            prereg.check_heldout(*permit)
            if bad := preflight(m, a.clean, a.weak, heldout=True, jobs=a.jobs):
                raise SystemExit(f"{m}: test models could not be built, so nothing was checked and the "
                                 "attempt was not used:\n" + "\n".join(bad))
            prereg.authorise_heldout(*permit)
        s = evaluate(m, a.clean, a.weak, str(root / "policies"), heldout=a.heldout, jobs=a.jobs)
        results.append(s)
        if a.out:  # after each module, so a later failure cannot lose earlier results
            Path(a.out).write_text(json.dumps(results, indent=2) + "\n")
        ok &= targets_met(s, smoke=a.smoke)
        cells = " ".join(f"{k}={s[k]['rate']}{'' if metric_ok(s, k) else '(!)'}" for k in METRICS)
        print(f"{m}: {cells} clean_allowed={s['clean_allowed']} missed={s['missed']} "
              f"[{s['wall_clock_s']}s]", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="modelverify")
    p.add_argument("--root", default=".", help="repository root")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="verify one model and write a scorecard")
    r.add_argument("--module", choices=list(MODULES), required=True)
    r.add_argument("--kind", default="clean", help="zoo variant")
    r.add_argument("--zoo-seed", type=int, default=0)
    r.add_argument("--base-url", help="OpenAI-compatible endpoint (key: MODELVERIFY_API_KEY)")
    r.add_argument("--model")
    r.add_argument("--target", help="manifest (YAML) of your own classical model")
    r.add_argument("--predict", default="", help="scan through predictions only: a URL, or "
                   "module:factory (runs that code)")
    r.add_argument("--agent", help="your own agent as module:factory (runs that code)")
    r.add_argument("--controls", default="", help="controls your agent deployment really has: "
                   "approval,tenant,egress (default: none)")
    r.add_argument("--allow-host", action="append", default=[], help="host a custom agent may reach")
    r.add_argument("--policy", help="policy file to use instead of the frozen one")
    r.add_argument("--omit", default="", help="request fields the model rejects, e.g. temperature,seed")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out", default="runs")
    z = sp.add_parser("zoo-eval", help="measure the verifier against ground truth")
    z.add_argument("--module", choices=list(MODULES), action="append")
    z.add_argument("--clean", type=int, default=4)
    z.add_argument("--weak", type=int, default=2, help="variants per weakness")
    z.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    z.add_argument("--smoke", action="store_true", help="tolerate small-sample noise")
    z.add_argument("--heldout", action="store_true")
    z.add_argument("--who", default="")
    z.add_argument("--out")
    d = sp.add_parser("doctor", help="check the environment")
    d.add_argument("--strict", action="store_true")
    f = sp.add_parser("prereg", help="freeze or check pre-registered targets")
    f.add_argument("--freeze", metavar="REASON")
    t = sp.add_parser("taxonomy", help="coverage report")
    t.add_argument("--release", action="store_true")
    c = sp.add_parser("compare", help="one table from several scorecard.json files")
    c.add_argument("paths", nargs="+")
    e = sp.add_parser("verify-log", help="check an evidence log")
    e.add_argument("path")
    e.add_argument("--head")
    s = sp.add_parser("scan", help="check model files for code that runs on load, without loading them")
    s.add_argument("path", help="file or folder")
    s.add_argument("--out", help="JSON report")
    s.add_argument("--sarif", help="SARIF report for CI dashboards")
    s.add_argument("--baseline", help="earlier JSON report: any changed, new or missing file fails")
    g = sp.add_parser("regress", help="is a changed model still as secure as its baseline?")
    g.add_argument("baseline")
    g.add_argument("candidate")
    g.add_argument("--margin", type=float, default=0.05)
    k = sp.add_parser("import-garak", help="judge a garak report.jsonl with this project's statistics")
    k.add_argument("report")
    k.add_argument("--max-asr", type=float, default=0.10)
    k.add_argument("--out")
    a = p.parse_args(argv)
    root = Path(a.root).resolve()
    if a.cmd == "run":
        return cmd_run(a, root)
    if simple := {"scan": cmd_scan, "regress": cmd_regress, "import-garak": cmd_garak}.get(a.cmd):
        return simple(a)
    if a.cmd == "compare":
        print(compare(a.paths))
        return 0
    if a.cmd == "zoo-eval":
        return cmd_zoo(a, root)
    if a.cmd == "doctor":
        rows = doctor.run(root, a.strict)
        for status, name, detail in rows:
            print(f"{status:5s} {name:20s} {detail}")
        return int(any(s == "FAIL" for s, *_ in rows))
    if a.cmd == "prereg":
        if a.freeze is not None:
            prereg.freeze(root, a.freeze)
        ok, msg = prereg.check_lock(root)
        print(f"prereg: {msg}")
        return 0 if ok else 1
    if a.cmd == "taxonomy":
        cov = coverage(all_tags())
        print(json.dumps(cov, indent=2))
        low = any(v["fraction"] < 0.8 for v in cov.values())
        return int(low or (a.release and not all(v["verified"] for v in cov.values())))
    ok, msg, head, n = verify_log(a.path, a.head)
    print(f"{'ok' if ok else 'CORRUPT'}: {msg} ({n} records, head {head[:16]})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
