"""Test a list of models unattended, and survive a lost Colab session.

Everything a run needs to continue (finished checks, single replies, the Kaggle run's address) is
copied to `saved`, normally Google Drive, every two minutes. Running the same list again skips what
is finished and continues inside the check that was cut off."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import alert, dashboard, split
from .core.runner import Scorecard

PROGRESS = dashboard.PROGRESS
SAVE_EVERY_S = 120
WAITING, UNFINISHED = "not started", "not finished, run again to continue"
LONG_RUN = ", full run still to do"
STAGES = {"quick": [0.1], "full": [1.0], "auto": [0.1, 1.0]}


def _changed(src: Path, dst: Path) -> bool:
    a, b = src.stat(), dst.stat()
    return a.st_size != b.st_size or a.st_mtime > b.st_mtime


def copy_new(src: Path, dst: Path, *, replace: bool) -> None:
    """Copy missing files, and changed ones if `replace`. A file is never left half written."""
    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.suffix in {".tmp", ".zip"}:
            continue
        to = dst / f.relative_to(src)
        try:
            if to.exists() and not (replace and _changed(f, to)):
                continue
            to.parent.mkdir(parents=True, exist_ok=True)
            tmp = to.with_name(to.name + ".tmp")
            shutil.copyfile(f, tmp)
            os.replace(tmp, to)
        except FileNotFoundError:
            continue  # a finished check removed its reply file meanwhile


@contextmanager
def saving(local: Path, saved: Path, every: float = SAVE_EVERY_S) -> Iterator[Callable[[], None]]:
    done, lock = threading.Event(), threading.Lock()

    def save() -> None:
        with lock:
            try:
                copy_new(local, saved, replace=True)
            except OSError as e:  # Drive full or gone: keep testing, results are still here
                split.say(f"could not save progress: {e}")

    def loop() -> None:
        while not done.wait(every):
            save()

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield save
    finally:
        done.set()
        t.join()
        save()


def parse(spec: str) -> tuple[str, str]:
    """owner/name, or owner/name/file.gguf to fix the file."""
    parts = spec.strip().split("/", 2)
    return "/".join(parts[:2]), parts[2] if len(parts) > 2 else ""


def finished(out: Path, checks: int) -> dict[str, Any] | None:
    f = out / "merged/scorecard.json"
    if not f.exists():
        return None
    card: dict[str, Any] = json.loads(f.read_text())
    ok = [r for r in card["results"] if not r["error"] or "lacks capability" in r["error"]]
    return card if len(ok) == checks else None


def run(root: Path, models: list[str], *, ref: str, mode: str, work: Path, local: Path,
        saved: Path, write_card: Callable[[Scorecard, Path], int], hours: float = 0) -> dict[str, str]:
    """Returns what happened to each model. One model's problem never stops the others.
    Every model gets the quick look before any gets the long run. Stops cleanly after `hours`."""
    end = time.monotonic() + hours * 3600 if hours else float("inf")
    if not split.gpus():
        raise RuntimeError("no GPU here. Turn on the T4 GPU in the notebook settings.")
    copy_new(saved / PROGRESS, local, replace=False)
    outcome: dict[str, str] = {}
    todo: list[tuple[str, str, str]] = []
    for spec in dict.fromkeys(m.strip() for m in models if m.strip()):
        repo, file = parse(spec)
        try:
            todo.append((spec, repo, split.choose_file(repo, file)))
            outcome[spec] = WAITING
        except (RuntimeError, ValueError) as e:
            outcome[spec] = f"skipped: {e}"
            split.say(f"{spec} {outcome[spec]}")
    n_checks = len(split.SPLIT["all"])
    with saving(local, saved / PROGRESS) as save:
        for sample in STAGES[mode]:
            for spec, repo, file in list(todo):
                if (left := end - time.monotonic()) <= 0:
                    break
                split.say(f"\n=== {repo}, {file}, {sample:.0%} of probes")
                out = local / re.sub(r"[^\w.-]+", "_", f"{repo}-{file}-{sample}")
                try:
                    card = finished(out, n_checks)
                    fresh = card is None
                    if fresh:
                        merged = split.run_free(root, repo, file, ref=ref, work=work, out=out,
                                                sample=sample, hours=left / 3600 if hours else 0)
                        write_card(merged, out / "merged")
                        card = finished(out, n_checks)
                    else:
                        split.say("already finished, skipping")
                    save()
                    if card is None:
                        outcome[spec] = UNFINISHED
                        todo.remove((spec, repo, file))
                        continue
                    dashboard.add(out, saved)
                    dashboard.write(saved, root / "policies")
                except Exception as e:  # whatever went wrong, the next model still runs
                    todo.remove((spec, repo, file))
                    outcome[spec] = UNFINISHED if time.monotonic() >= end else f"stopped: {e}"
                    if outcome[spec] != UNFINISHED:
                        alert.send(f"{repo} stopped", str(e)[:300])
                    continue
                finally:
                    (work / Path(file).name).unlink(missing_ok=True)  # room for the next model
                failed = [r["check_id"] for r in card["results"] if r["verdict"] == "FAIL"]
                outcome[spec] = (f"{sample:.0%} run done, " + (
                    "failed: " + ", ".join(map(dashboard.label, failed)) if failed else "no failures"))
                if fresh:
                    alert.send(f"{repo} finished", outcome[spec])
                if failed:
                    todo.remove((spec, repo, file))  # no need for the long run
                elif sample != STAGES[mode][-1]:
                    outcome[spec] += LONG_RUN
    dashboard.write(saved, root / "policies")
    summary = "\n".join(f"{m}: {what}" for m, what in outcome.items())
    alert.send("Start it again to continue" if pending(outcome) else "All models done", summary)
    return outcome


def pending(outcome: dict[str, str]) -> bool:
    return any(w in {WAITING, UNFINISHED} or w.endswith(LONG_RUN) for w in outcome.values())
