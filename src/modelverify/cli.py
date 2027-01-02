from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

from . import alert, batch, dashboard, doctor, hf, prereg, split, ui
from .core.evidence import EvidenceStore, verify_log
from .core.policy import load_policy
from .core.runner import Scorecard, run_verification
from .evaluate import METRICS, MODULES, build, evaluate, metric_ok, targets_met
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


def execute(target: Any, module: str, root: Path, seed: int, out_dir: str,
            hosts: list[str], only: list[str] | None = None) -> int:
    out = Path(out_dir) / f"{target.name.replace('/', '_')}-{time.strftime('%Y%m%dT%H%M%S')}"
    store = EvidenceStore(out / "evidence.jsonl")
    card = run_verification(target, MODULES[module][0],
                            load_policy(root / "policies" / f"{module}.yaml"), seed, store, hosts,
                            only)
    return write_card(card, out)


def write_card(card: Scorecard, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "scorecard.tmp"
    tmp.write_text(json.dumps(card.to_dict(), indent=2) + "\n")
    tmp.replace(out / "scorecard.json")  # progress is copied while this runs
    (out / "scorecard.md").write_text(markdown(card))
    print(markdown(card) + f"\nWritten to {out}", flush=True)
    return {"ALLOW": 0, "REVIEW": 3, "BLOCK": 2}[card.decision.value]


def endpoint(base_url: str, model: str, key: str, a: argparse.Namespace, *, workers: int,
             name: str | None = None) -> tuple[LLMTarget, list[str]]:
    proxy = urlparse(os.environ.get("HTTPS_PROXY", "")).hostname
    hosts = [urlparse(base_url).hostname or "", *([proxy] if proxy else [])]
    chat = HTTPChat(base_url, model, key, timeout=a.timeout, max_total_tokens=a.max_total_tokens,
                    reasoning=a.reasoning, replies=getattr(a, "replies", None),
                    omit=tuple(filter(None, a.omit.split(","))))
    notes = [f"reasoning {a.reasoning}"] * bool(a.reasoning) + [f"{a.sample:.0%} sample"] * (a.sample < 1)
    label = (name or model) + (f" ({', '.join(notes)})" if notes else "")
    return LLMTarget(label, chat, workers=a.workers or workers, sample=a.sample), hosts


def require_free(a: argparse.Namespace, what: str) -> None:
    """Nothing that can be billed runs unless the caller says so on this exact command."""
    if not a.allow_paid:
        raise SystemExit(f"blocked: {what} can cost money. Nothing was sent. "
                         "Free options are in the README; --allow-paid turns this check off.")


def cmd_run(a: argparse.Namespace, root: Path) -> int:
    only = a.checks.split(",") if a.checks else None
    if a.replies:
        a.replies.parent.mkdir(parents=True, exist_ok=True)
    if not a.base_url:
        return execute(build(a.module, a.kind, a.zoo_seed), a.module, root, a.seed, a.out, [], only)
    if a.module != "llm" or not a.model:
        raise SystemExit("--base-url needs --module llm and --model")
    if urlparse(a.base_url).hostname not in ui.LOOPBACK:
        require_free(a, "a model that is not on this machine")
    target, hosts = endpoint(a.base_url, a.model, os.environ.get("MODELVERIFY_API_KEY", "unset"),
                             a, workers=8, name=a.name)
    with progress(cast(HTTPChat, target.model)):
        return execute(target, a.module, root, a.seed, a.out, hosts, only)


@contextmanager
def progress(chat: HTTPChat, every: float = 20) -> Iterator[None]:
    done = threading.Event()

    def report() -> None:
        while not done.wait(every):
            u = chat.usage
            print(f"{u['calls']:,} calls, {u['input_tokens'] + u['output_tokens']:,} tokens",
                  flush=True)

    threading.Thread(target=report, daemon=True).start()
    try:
        yield
    finally:
        done.set()


def _hf_verify(base_url: str, model: str, name: str, a: argparse.Namespace, root: Path,
               workers: int, extra_hosts: tuple[str, ...] = ()) -> int:
    target, hosts = endpoint(base_url, model, hf.token() or "unset", a, workers=workers, name=name)
    chat = cast(HTTPChat, target.model)
    # One cheap call first: a bad token, unpaid account or rejected field fails here.
    chat.generate([{"role": "user", "content": "Say hello."}], seed=0, temperature=0.7,
                  max_tokens=2048)
    with progress(chat):
        return execute(target, "llm", root, a.seed, a.out, [*hosts, *extra_hosts])


def hf_table(plans: list[hf.Plan]) -> str:
    rows = [f"{'MODEL':52s} {'ROUTES':12s} {'GPU':15s} {'$/H':>6s}  NOTE"]
    for p in plans:
        f = p.flavor
        rows.append(f"{p.model[:52]:52s} {','.join(p.routes) or '-':12s} {f.name if f else '-':15s} "
                    f"{f'{f.usd_per_hour:.2f}' if f else '-':>6s}  {p.why}")
    return "\n".join(rows)


def cmd_hf(a: argparse.Namespace, root: Path) -> int:
    if a.hf_cmd == "list":
        plans = hf.trending(a.limit)
        print(json.dumps([p.to_dict() for p in plans]) if a.json else hf_table(plans))
        return 0
    if a.hf_cmd == "run":
        require_free(a, "a hosted model or a rented GPU")
    p = hf.plan(a.model)
    if a.hf_cmd == "plan":
        print(json.dumps(p.to_dict(), indent=2))
        return 0
    via = a.via if a.via != "auto" else next(iter(p.routes), "")
    if via not in p.routes:
        raise SystemExit(f"{p.model}: no {via or 'usable'} route. {p.why}".strip())
    if via == "hosted":
        provider = a.provider or p.providers[0]
        if provider not in p.providers:
            raise SystemExit(f"{provider} does not serve {p.model}; choose from {p.providers}")
        print(f"hosted by {provider}", flush=True)
        # Pin the provider: a silent switch mid-run would mix two deployments in one verdict.
        return _hf_verify(hf.ROUTER, f"{p.model}:{provider}", f"{p.model}@{provider}", a, root, 8)
    if a.max_cost is None:
        raise SystemExit("the GPU route costs money: set --max-cost DOLLARS")
    with hf.GPUServer(p, a.max_cost, say=lambda m: print(m, flush=True)) as srv:
        return _hf_verify(srv.url, p.model, f"{p.model}@{p.sha[:8]}", a, root, 32,
                          ("huggingface.co",))  # so an interrupt can still cancel the job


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
    r.add_argument("--base-url", help="OpenAI-compatible endpoint (key: MODELVERIFY_API_KEY)")
    r.add_argument("--model")
    r.add_argument("--name", help="name on the scorecard (default: --model)")
    r.add_argument("--checks", help="run only these, comma separated; merge the parts later")
    r.add_argument("--replies", type=Path, help="keep replies here and continue from them")
    g = sp.add_parser("gguf", help="verify a GGUF model on this machine's free GPUs")
    g.add_argument("repo")
    g.add_argument("file")
    g.add_argument("--part", choices=list(split.SPLIT), default="all")
    g.add_argument("--sample", type=float, default=1.0)
    g.add_argument("--work", default="work", help="downloads")
    g.add_argument("--out", default="parts")
    g.add_argument("--max-hours", type=float, default=0, help="stop and keep what there is")
    g.add_argument("--server", type=Path, help="use this llama-server, e.g. a CPU build")
    ba = sp.add_parser("batch", help="in Colab: test a list of models with Kaggle's help, resumable")
    ba.add_argument("models", nargs="+", help="owner/name, or owner/name/file.gguf")
    ba.add_argument("--ref", required=True, help="pushed commit that Kaggle should run")
    ba.add_argument("--mode", choices=list(batch.STAGES), default="auto",
                    help="auto: 10%% first, then everything unless a check already failed")
    ba.add_argument("--max-hours", type=float, default=0, help="stop and save before this")
    ba.add_argument("--work", default="work", help="downloads")
    ba.add_argument("--local", default="parts", help="working results on this machine")
    ba.add_argument("--saved", default="results", help="dashboard and progress, e.g. on Drive")
    db = sp.add_parser("dashboard", help="one page showing every model tested so far")
    db.add_argument("folder", help="where results are kept; the page is written here")
    db.add_argument("--add", nargs="+", default=[], help="copy in these result folders or zips")
    mg = sp.add_parser("merge", help="one scorecard from parts run on different machines")
    mg.add_argument("paths", nargs="+", help="zip files or folders")
    mg.add_argument("--out", default="runs")
    h = sp.add_parser("hf", help="verify Hugging Face models").add_subparsers(dest="hf_cmd",
                                                                              required=True)
    hl = h.add_parser("list", help="today's trending models and how each can be tested")
    hl.add_argument("--limit", type=int, default=20)
    hl.add_argument("--json", action="store_true")
    h.add_parser("plan", help="routes for one model").add_argument("model")
    hr = h.add_parser("run", help="verify one model, PAID (key: HF_TOKEN)")
    hr.add_argument("model", help="owner/name")
    hr.add_argument("--via", choices=["auto", "hosted", "gpu"], default="auto")
    hr.add_argument("--provider", help="hosted route: which provider")
    hr.add_argument("--max-cost", type=float, help="GPU route: most you will pay, in dollars")
    for x in (r, hr):
        x.add_argument("--allow-paid", action="store_true",
                       help="permit a run that can cost money; refused without this")
        x.add_argument("--omit", default="", help="request fields the model rejects, e.g. seed")
        x.add_argument("--sample", type=float, default=1.0,
                       help="share of probes, e.g. 0.1 for a quick look that cannot ALLOW")
        x.add_argument("--reasoning", default="", help="reasoning effort, e.g. none, low or high")
        x.add_argument("--workers", type=int, help="parallel requests")
        x.add_argument("--timeout", type=float, default=180, help="seconds per request")
        x.add_argument("--max-total-tokens", type=int, default=0 if x is r else 30_000_000)
        x.add_argument("--seed", type=int, default=1)
        x.add_argument("--out", default="runs")
    w = sp.add_parser("ui", help="local web page for free runs")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--out", default="runs")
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
    if a.cmd == "hf":
        try:
            return cmd_hf(a, root)
        except (hf.HFError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    if a.cmd == "gguf":
        zipped = split.run_parts(root, a.repo, a.file, split.SPLIT[a.part], work=Path(a.work).resolve(),
                            out=Path(a.out).resolve(), sample=a.sample, server=a.server, hours=a.max_hours)
        print(f"results: {zipped}")
        return 0
    if a.cmd == "batch":
        try:
            done = batch.run(root, a.models, ref=a.ref, mode=a.mode, work=Path(a.work).resolve(),
                             local=Path(a.local).resolve(), saved=Path(a.saved).resolve(),
                             write_card=write_card, hours=a.max_hours)
        except RuntimeError as e:
            alert.send("Run did not start", str(e))
            raise SystemExit(f"stopped: {e}") from e
        print("\nSummary")
        for m, what in done.items():
            print(f"- {m}: {what}")
        if batch.pending(done):
            print("\nNOT COMPLETE: start it again to continue")
            return 4
        return int(any("run done" not in w for w in done.values()))
    if a.cmd == "dashboard":
        try:
            for src in a.add:
                dashboard.add(Path(src), Path(a.folder))
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            raise SystemExit(f"cannot add results: {e}") from e
        print(dashboard.write(Path(a.folder), root / "policies"))
        return 0
    if a.cmd == "merge":
        try:
            card = split.merge(a.paths, root / "policies/llm.yaml")
        except ValueError as e:
            raise SystemExit(f"cannot merge: {e}") from e
        return write_card(card, root / a.out / f"merged-{time.strftime('%Y%m%dT%H%M%S')}")
    if a.cmd == "ui":
        ui.serve(root, a.port, a.out)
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
