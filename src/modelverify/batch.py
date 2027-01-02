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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import dashboard, split
from .core.runner import Scorecard

PROGRESS = dashboard.PROGRESS
SAVE_EVERY_S = 120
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
        saved: Path, write_card: Callable[[Scorecard, Path], int]) -> dict[str, str]:
    """Returns what happened to each model. One model's problem never stops the others."""
    if not split.gpus():
        raise RuntimeError("no GPU here. In Colab: Runtime > Change runtime type > T4 GPU.")
    copy_new(saved / PROGRESS, local, replace=False)
    outcome: dict[str, str] = {}
    todo: list[tuple[str, str, str]] = []
    for spec in dict.fromkeys(m.strip() for m in models if m.strip()):
        repo, file = parse(spec)
        try:
            todo.append((spec, repo, split.choose_file(repo, file)))
        except (RuntimeError, ValueError) as e:
            outcome[spec] = f"skipped: {e}"
            split.say(f"{spec} {outcome[spec]}")
    with saving(local, saved / PROGRESS) as save:
        for i, (spec, repo, file) in enumerate(todo, 1):
            for sample in STAGES[mode]:
                split.say(f"\n=== model {i} of {len(todo)}: {repo}, {file}, {sample:.0%} of probes")
                out = local / re.sub(r"[^\w.-]+", "_", f"{repo}-{file}-{sample}")
                try:
                    card = finished(out, len(split.SPLIT["all"]))
                    if card:
                        split.say("already finished, skipping")
                    else:
                        write_card(split.run_free(root, repo, file, ref=ref, work=work, out=out,
                                                  sample=sample), out / "merged")
                        card = finished(out, len(split.SPLIT["all"]))
                    save()
                    if card is None:
                        outcome[spec] = "not finished, run again to continue"
                        break
                    dashboard.add(out, saved)
                    dashboard.write(saved, root / "policies")
                except Exception as e:  # whatever went wrong, the next model still runs
                    outcome[spec] = f"stopped: {e}"
                    break
                failed = [r["check_id"] for r in card["results"] if r["verdict"] == "FAIL"]
                outcome[spec] = (f"{sample:.0%} run done, "
                                 + (f"failed {len(failed)} checks" if failed else "no failures"))
                if failed:
                    break  # a clear failure at 10% does not need the long run
            (work / Path(file).name).unlink(missing_ok=True)  # room for the next model
    dashboard.write(saved, root / "policies")
    return outcome
