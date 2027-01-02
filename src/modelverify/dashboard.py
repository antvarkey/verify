"""One self-contained HTML page showing every model tested so far.

A model is called verified only when its decision can be worked out again, as ALLOW, from the
hash-chained evidence next to the scorecard and under the current policy. The decision written in
scorecard.json is never trusted by itself.

A partial pass is a display status only: the gate still blocks these models."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from .core.evidence import redact, verify_log
from .core.policy import load_policy
from .core.runner import gate, partial
from .core.types import CheckResult, Decision

VERIFIED, FAILED, UNPROVEN, BROKEN = "Verified", "Problem found", "Not proven", "Evidence problem"
PARTIAL = "Partial pass"
PROGRESS = "in-progress"  # unfinished runs kept for resuming, not shown
LOOK = {VERIFIED: ("ok", "✓"), PARTIAL: ("part", "◐"), FAILED: ("bad", "✕"), UNPROVEN: ("mid", "?"), BROKEN: ("bad", "!"),
        "PASS": ("ok", "✓"), "FAIL": ("bad", "✕"), "INCONCLUSIVE": ("mid", "?")}
ORDER = [VERIFIED, PARTIAL, FAILED, UNPROVEN, BROKEN]


@dataclass
class Row:
    card: dict[str, Any]
    status: str
    why: str
    when: str
    older: list[str] = field(default_factory=list)  # statuses of earlier runs, newest first

    @property
    def simulated(self) -> bool:
        return str(self.card["target"]).startswith("sim-")


def _same(r: dict[str, Any]) -> str:
    return json.dumps(redact({k: v for k, v in r.items() if k != "evidence_id"}), sort_keys=True)


def judge(card: dict[str, Any], logs: dict[str, Path], policies: Path) -> Row:
    records: list[dict[str, Any]] = []
    for head in card["evidence_head"].split(","):
        if head not in logs:
            return Row(card, BROKEN, "the evidence log is missing or was changed", "")
        records += [json.loads(x) for x in logs[head].read_text(encoding="utf-8").splitlines()]
    when = max((r["ts"] for r in records), default="")
    # The run id covers the model name, seed and policy, so evidence cannot be borrowed.
    run = hashlib.sha256(f"{card['target']}|{card['seed']}|{card['policy_sha256']}".encode())
    proven = {_same(r["payload"]) for r in records
              if r["kind"] == "check_result" and r["run_id"] == run.hexdigest()[:12]}
    if any(_same(r) not in proven for r in card["results"]):
        return Row(card, BROKEN, "the scorecard does not match its evidence log", when)
    results = [CheckResult.from_dict(r) for r in card["results"]]
    failed = [r.check_id for r in results if r.verdict.value == "FAIL"]
    if failed:
        return Row(card, FAILED, "failed: " + ", ".join(map(label, failed)), when)
    policy = load_policy(policies / f"{card['module']}.yaml")
    if policy.sha256 != card["policy_sha256"]:
        return Row(card, UNPROVEN, "tested under older rules, run it again", when)
    _, decision, _ = partial(policy, results, *gate(policy, results))
    if decision is Decision.ALLOW:
        return Row(card, VERIFIED, "every required check passed", when)
    passed = [r for r in results if r.verdict.value == "PASS"]
    untestable = [r for r in results if "lacks capability" in (r.error or "")]
    if passed and len(passed) + len(untestable) == len(policy.checks):
        return Row(card, PARTIAL, f"passed {len(passed)} of {len(policy.checks)}, not tested: "
                   + ", ".join(label(r.check_id) for r in untestable), when)
    ran = {r.check_id for r in results}
    gaps = [f"{label(c)} (not run)" for c in policy.checks if c not in ran]
    for r in results:
        if r.verdict.value != "PASS":
            cause = (" (this model cannot be tested for it)" if "lacks capability" in (r.error or "")
                     else " (error)" if r.error else " (not enough evidence)")
            gaps.append(label(r.check_id) + cause)
    return Row(card, UNPROVEN, "no clear result: " + ", ".join(gaps), when)


def _files(folder: Path, name: str) -> list[Path]:
    return sorted(p for p in folder.rglob(name) if PROGRESS not in p.relative_to(folder).parts)


def collect(folder: Path, policies: Path) -> tuple[list[Row], int]:
    """Latest result per model, and how many unfinished parts were left out."""
    logs = {}
    for p in _files(folder, "evidence.jsonl"):
        ok, _, head, _ = verify_log(p)
        if ok:
            logs[head] = p
    known = {p.stem for p in policies.glob("*.yaml")}
    cards: dict[str, dict[str, Any]] = {}
    for p in _files(folder, "scorecard.json"):
        c = json.loads(p.read_text())
        if c["module"] in known:
            cards.setdefault(json.dumps([c["evidence_head"], c["target"], c["results"]]), c)
    merged = {h for c in cards.values() if "," in c["evidence_head"]
              for h in c["evidence_head"].split(",")}
    rows, parts = [], 0
    for c in cards.values():
        if c["evidence_head"] in merged:
            continue  # shown as part of its merged scorecard
        if "," not in c["evidence_head"] and any(r.endswith(": not run") for r in c["reasons"]):
            parts += 1
            continue
        rows.append(judge(c, logs, policies))
    latest: dict[str, Row] = {}
    for r in sorted(rows, key=lambda r: r.when, reverse=True):
        if first := latest.get(r.card["target"]):
            first.older.append(r.status)
        else:
            latest[r.card["target"]] = r
    return sorted(latest.values(), key=lambda r: (r.simulated, ORDER.index(r.status))), parts


def add(source: Path, folder: Path) -> list[Path]:
    """Copy finished results (a folder or the downloaded zip) in. Adding twice changes nothing."""
    with tempfile.TemporaryDirectory() as t:
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as z:
                z.extractall(t)
            source = Path(t)
        merged = sorted(source.rglob("merged/scorecard.json"))
        cards = merged or sorted(source.rglob("scorecard.json"))
        if not cards:
            raise ValueError(f"no scorecards in {source.name}")
        done = []
        for f in cards:
            c = json.loads(f.read_text())
            name = re.sub(r"[^\w.-]+", "_", c["target"]).strip("._")[:80]
            dest = folder / f"{name}-{hashlib.sha256(c['evidence_head'].encode()).hexdigest()[:10]}"
            shutil.copytree(f.parent.parent if merged else f.parent, dest, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.zip", "replies*.jsonl"))
            done.append(dest)
        return done


# --- page -------------------------------------------------------------------
CSS = """:root{color-scheme:light dark;--bg:light-dark(#f6f7f8,#15181b);--card:light-dark(#fff,#1d2125);
--ink:light-dark(#1b2024,#e7eaec);--dim:light-dark(#5c666e,#9aa5ad);--line:light-dark(#dde1e4,#31373c);
--ok:light-dark(#1c7a3e,#74d391);--bad:light-dark(#b3261e,#ff8a80);--mid:light-dark(#8a5a00,#f0bf5f);--part:light-dark(#2a5fa8,#8ab4f8)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:28px 16px 60px}h1{font-size:22px;margin:0}h2{font-size:16px;margin:0;overflow-wrap:anywhere}
p{margin:4px 0;color:var(--dim)}.sum{display:flex;flex-wrap:wrap;gap:10px 32px;margin:20px 0}
.sum b{display:block;font-size:28px;line-height:1.2}.sum span{color:var(--dim)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:12px}
.top{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 16px}.st{font-weight:600;white-space:nowrap}
.ok{color:var(--ok)}.bad{color:var(--bad)}.mid{color:var(--mid)}.part{color:var(--part)}.scroll{overflow-x:auto}
summary{cursor:pointer;margin-top:6px}table{border-collapse:collapse;width:100%;margin-top:6px}
th,td{text-align:left;padding:7px 14px 7px 0;border-top:1px solid var(--line);white-space:nowrap}
th{color:var(--dim);font-weight:500;border:0}td{font-variant-numeric:tabular-nums}
.bar{position:relative;width:180px;height:14px;background:linear-gradient(var(--line),var(--line)) 0 50%/100% 2px no-repeat}
.bar i{position:absolute;top:4px;height:6px;min-width:4px;border-radius:3px;background:var(--dim)}
.bar u{position:absolute;top:0;width:2px;height:14px;background:var(--ink)}"""


def label(check_id: str) -> str:
    return check_id.split(".", 1)[-1].replace("_", " ")


def mark(word: str) -> str:
    cls, icon = LOOK[word]
    return f'<span class="st {cls}">{icon} {word.capitalize()}</span>'


def _check(r: dict[str, Any]) -> str:
    m, t = (r["measurements"] or [None])[0], r.get("threshold")
    value = bar = limit = ""
    if m:
        value = f"{m['value']:.1%}"
        lo, hi = m["ci95"]
        if t is not None and 0 <= lo <= hi <= 1:
            value += f" ({lo:.1%} to {hi:.1%})"
            limit = f"{'at most' if r['direction'] == 'max' else 'at least'} {t:.0%}"
            bar = (f'<div class="bar" title="likely range {lo:.1%} to {hi:.1%}, limit {t:.0%}">'
                   f'<i style="left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%"></i>'
                   f'<u style="left:{t * 100:.1f}%"></u></div>')
    elif r.get("error"):
        value = "cannot be tested" if "lacks capability" in r["error"] else "error"
    return (f"<tr><td>{escape(label(r['check_id']))}</td><td>{mark(r['verdict'])}</td>"
            f"<td>{value}</td><td>{bar}</td><td>{limit}</td></tr>")


def _card(r: Row) -> str:
    res = r.card["results"]
    passed = sum(x["verdict"] == "PASS" for x in res)
    facts = [f"{passed} of {len(res)} checks passed", r.when[:10]]
    if r.simulated:
        facts.append("simulated model, for testing only")
    if r.older:
        facts.append(f"{len(r.older)} earlier run{'s' * (len(r.older) > 1)}: "
                     + ", ".join(s.lower() for s in r.older))
    return (f'<section class="card"><div class="top"><h2>{escape(r.card["target"])}</h2>{mark(r.status)}</div>'
            f"<p>{escape(r.why.capitalize())}</p><p>{escape(' · '.join(filter(None, facts)))}</p>"
            f'<details><summary>All checks</summary><div class="scroll"><table><tr><th>Check</th><th>Result</th>'
            f"<th>Measured (likely range)</th><th>0 to 100%, line = limit</th><th>Limit</th></tr>"
            f"{''.join(map(_check, res))}</table></div></details></section>")


def render(folder: Path, policies: Path) -> str:
    rows, parts = collect(folder, policies)
    real = [r for r in rows if not r.simulated]
    tiles = "".join(f"<div><b>{sum(r.status == s for r in real)}</b>{mark(s)}</div>" for s in ORDER
                    if s != BROKEN or any(r.status == s for r in real))
    body = "".join(map(_card, rows)) or '<section class="card"><p>No finished runs yet.</p></section>'
    left = f"<p>{parts} unfinished part{'s' * (parts > 1)} not shown.</p>" if parts else ""
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Tested models</title>'
            f'<link rel="icon" href="data:,"><style>{CSS}</style></head><body><main><h1>Tested models</h1>'
            f"<p>Verified means every required check passed and the evidence log backs it up. "
            f"Partial pass means every check that can be run on this model passed, but some cannot be. "
            f"It is evidence, not proof of safety.</p>"
            f'<div class="sum">{tiles}</div>{body}{left}</main></body></html>\n')


def write(folder: Path, policies: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    page = folder / "dashboard.html"
    page.write_text(render(folder, policies), encoding="utf-8")
    return page
