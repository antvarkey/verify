"""Start the Kaggle half of a run from Colab, and bring its results back.

Uses Kaggle's own command line tool in a throwaway environment. Only that tool is given the
Kaggle token: it is never printed, and never part of the script that is sent to Kaggle."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

TOOL = ["uvx", "-q", "--python", "3.13", "--exclude-newer", "2027-01-01T01:00:00Z",
        "--from", "kaggle==2.2.6", "kaggle"]
SLUG = "modelverify-half"
MAX_SECONDS = 11 * 3600  # Kaggle's own limit is 12 hours
DONE = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
SETUP = """set -e
mkdir -p /tmp/mv && cd /tmp/mv
curl -fsSL https://github.com/antvarkey/verify/archive/{ref}.tar.gz | tar xz --strip-components=1
pip install -q uv
uv venv -q --allow-existing --python 3.13 .venv
uv pip install -q --python .venv/bin/python --require-hashes -r requirements.lock
uv pip install -q --python .venv/bin/python --no-deps .
echo ready"""


class KaggleError(RuntimeError):
    pass


def connected() -> bool:
    return bool(os.environ.get("KAGGLE_API_TOKEN") or
                (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def tool(*args: str) -> str:
    try:
        r = subprocess.run([*TOOL, *args], capture_output=True, text=True, timeout=900,  # noqa: S603
                           check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise KaggleError(f"Kaggle's tool did not run: {type(e).__name__}") from e
    if r.returncode:
        raise KaggleError((r.stderr.strip() or r.stdout.strip())[-400:])
    return r.stdout


def script(repo: str, file: str, sample: float, ref: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40,64}", ref):
        raise ValueError(f"not a full commit id: {ref!r}")
    cmd = [".venv/bin/modelverify", "gguf", repo, file, "--part", "kaggle", "--sample", str(sample),
           "--work", "/tmp/mv/work", "--out", "/kaggle/working/kaggle", "--max-hours", "10"]  # noqa: S108 (on Kaggle)
    return (f"import os, subprocess\nsubprocess.run(['bash', '-c', {SETUP.format(ref=ref)!r}], check=True)\n"
            f"subprocess.run({cmd!r}, cwd='/tmp/mv', check=True, "
            "env=os.environ | {'OMP_NUM_THREADS': '1'})\n")


def start(repo: str, file: str, sample: float, ref: str, work: Path) -> str:
    """Push a private script to the free T4 x2 machine. Returns owner/name/version."""
    code = script(repo, file, sample, ref)
    user = os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        m = re.search(r"username: (\S+)", tool("config", "view"))
        if not m or m[1] == "None":
            raise KaggleError("cannot tell your Kaggle username; add a KAGGLE_USERNAME secret")
        user = m[1]
    d = work / "kaggle-push"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(code)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True}))
    said = tool("kernels", "push", "-p", str(d), "-t", str(MAX_SECONDS),
                "--accelerator", "NvidiaTeslaT4")
    v = re.search(r"Kernel version (\d+) successfully pushed", said)
    if not v:
        raise KaggleError(said.strip()[-400:] or "push gave no version")
    # The version is pinned so that an older run's results can never be picked up instead.
    return f"{user}/{SLUG}/{v[1]}"


def wait(kernel: str, say: Callable[[str], None], poll_s: float = 60) -> str:
    deadline, last, misses = time.monotonic() + MAX_SECONDS + 3600, "", 0
    while time.monotonic() < deadline:
        try:
            m = re.search(r'has status "(?:\w+\.)?(\w+)"', tool("kernels", "status", kernel))
            status, misses = (m[1].upper() if m else "UNKNOWN"), 0
        except KaggleError as e:
            misses += 1
            if misses >= 5:
                raise
            say(f"Kaggle status failed, trying again: {e}")
            status = last
        if status != last:
            say(f"Kaggle: {status.lower()}")
            last = status
        if status in DONE:
            return status
        time.sleep(poll_s)
    raise KaggleError("gave up waiting for Kaggle")


def fetch(kernel: str, out: Path, work: Path) -> None:
    """Unpack the finished checks into `out`."""
    d = work / "kaggle-out"
    (d / "kaggle.zip").unlink(missing_ok=True)
    tool("kernels", "output", kernel, "-p", str(d), "--file-pattern", r"^kaggle\.zip$", "-o")
    if not (d / "kaggle.zip").exists():
        raise KaggleError(f"no results; see https://www.kaggle.com/code/{kernel.rsplit('/', 1)[0]}")
    with zipfile.ZipFile(d / "kaggle.zip") as z:
        z.extractall(out)  # zipfile strips absolute paths and ..
