from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from . import doctor, prereg
from .core.evidence import EvidenceStore, verify_log
from .core.policy import load_policy
from .core.runner import Scorecard, run_verification
from .evaluate import METRICS, MODULES, build, evaluate, metric_ok, targets_met
from .external import github
from .external.target import load_target
from .llm.target import HTTPChat, LLMTarget
from .taxonomy import coverage


def _origin(s: dict[str, Any]) -> list[str]:
    if not s:
        return []
    at = f"{s['repo']} at commit `{s['commit']}`, " if s["origin"] == "github" else ""
    return [f"Model: {at}file `{s['path']}`, SHA-256 `{s['sha256']}`", ""]


def markdown(card: Scorecard) -> str:
    out = [f"# Scorecard: {card.target}", "", f"**Decision: {card.decision.value}** (seed {card.seed}, "
           f"policy `{card.policy_sha256[:12]}`)", "", *_origin(card.source), "| Dimension | Verdict |", "|---|---|"]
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


def compare(paths: list[str]) -> str:
    cards = [json.loads(Path(p).read_text()) for p in paths]
    if len({c["policy_sha256"] for c in cards}) > 1:
        raise SystemExit("scorecards used different policies, so they are not comparable")
    if len({c.get("source", {}).get("data_sha256") for c in cards}) > 1:
        raise SystemExit("scorecards used different test data, so they are not comparable")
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


def cmd_run(a: argparse.Namespace, root: Path) -> int:
    hosts: list[str] = []
    stamp = time.strftime("%Y%m%dT%H%M%S")
    target: Any
    if a.github or a.model_file:
        if not a.module.startswith("classical") or not a.target:
            raise SystemExit("--github and --model-file need a classical module and --target FILE")
        try:
            path = Path(a.model_file) if a.model_file else github.save(
                github.parse_spec(a.github), Path(a.out) / "models" / stamp)
            blob, source = github.read_saved(path)
            target = load_target(path.name, blob, source, Path(a.target))
        except (github.FetchError, ValueError, KeyError, TypeError, yaml.YAMLError, OSError) as e:
            raise SystemExit(f"cannot load model: {e}") from e
    elif a.base_url:
        if a.module != "llm" or not a.model:
            raise SystemExit("--base-url needs --module llm and --model")
        host = urlparse(a.base_url).hostname or ""
        proxy = urlparse(os.environ.get("HTTPS_PROXY", "")).hostname
        hosts = [host] + ([proxy] if proxy else [])
        chat = HTTPChat(a.base_url, a.model, os.environ.get("MODELVERIFY_API_KEY", "unset"),
                        omit=tuple(filter(None, a.omit.split(","))))
        target = LLMTarget(a.model, chat, workers=a.workers)
    else:
        target = build(a.module, a.kind, a.zoo_seed)
    out = Path(a.out) / f"{target.name.replace('/', '_')}-{stamp}"
    store = EvidenceStore(out / "evidence.jsonl")
    card = run_verification(target, MODULES[a.module][0],
                            load_policy(root / "policies" / f"{a.module}.yaml"), a.seed, store, hosts)
    (out / "scorecard.json").write_text(json.dumps(card.to_dict(), indent=2) + "\n")
    (out / "scorecard.md").write_text(markdown(card))
    print(markdown(card) + f"\nWritten to {out}")
    return {"ALLOW": 0, "REVIEW": 3, "BLOCK": 2}[card.decision.value]


def cmd_zoo(a: argparse.Namespace, root: Path) -> int:
    ok, results = True, []
    for m in a.module or list(MODULES):
        if a.heldout:
            prereg.authorise_heldout(root, a.who, m, a.clean, a.weak)
        s = evaluate(m, a.clean, a.weak, str(root / "policies"), heldout=a.heldout, jobs=a.jobs)
        results.append(s)
        ok &= targets_met(s, smoke=a.smoke)
        cells = " ".join(f"{k}={s[k]['rate']}{'' if metric_ok(s, k) else '(!)'}" for k in METRICS)
        print(f"{m}: {cells} clean_allowed={s['clean_allowed']} missed={s['missed']} "
              f"[{s['wall_clock_s']}s]", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2) + "\n")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="modelverify")
    p.add_argument("--root", default=".", help="repository root")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="verify one model and write a scorecard")
    r.add_argument("--module", choices=list(MODULES), required=True)
    r.add_argument("--kind", default="clean", help="zoo variant")
    r.add_argument("--zoo-seed", type=int, default=0)
    src = r.add_mutually_exclusive_group()
    src.add_argument("--github", metavar="SPEC", help="owner/repo[@ref]:path or a github.com file link")
    src.add_argument("--model-file", help="local .onnx, .safetensors, .pt or .pth file")
    r.add_argument("--target", help="YAML file with test data and settings for an external model")
    src.add_argument("--base-url", help="OpenAI-compatible endpoint (key: MODELVERIFY_API_KEY)")
    r.add_argument("--model")
    r.add_argument("--omit", default="", help="request fields the model rejects, e.g. temperature,seed")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out", default="runs")
    g = sp.add_parser("fetch", help="download a model file from GitHub without testing it")
    g.add_argument("spec", help="owner/repo[@ref]:path or a github.com file link")
    g.add_argument("--out", default="runs/models", help="directory for the file and its source.json")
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
    a = p.parse_args(argv)
    root = Path(a.root).resolve()
    if a.cmd == "run":
        return cmd_run(a, root)
    if a.cmd == "fetch":
        try:
            path = github.save(github.parse_spec(a.spec), Path(a.out))
        except (github.FetchError, OSError) as e:
            raise SystemExit(f"cannot fetch model: {e}") from e
        print(f"{path}\n{(path.parent / github.SIDECAR).read_text()}", end="")
        return 0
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
        cov = coverage([c for m in ("classical", "llm", "agent") for c in MODULES[m][0]])
        print(json.dumps(cov, indent=2))
        low = any(v["fraction"] < 0.8 for v in cov.values())
        return int(low or (a.release and not all(v["verified"] for v in cov.values())))
    ok, msg, head, n = verify_log(a.path, a.head)
    print(f"{'ok' if ok else 'CORRUPT'}: {msg} ({n} records, head {head[:16]})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
