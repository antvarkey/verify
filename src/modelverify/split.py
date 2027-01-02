"""Split one LLM run over free GPU notebooks (Kaggle, Colab) and merge the parts.

Every check derives its own seed from the run seed, so checks can run on different machines.
Each check is its own process and its own scorecard: a lost session costs one check at most."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from . import hf, kaggle
from .core.evidence import verify_log
from .core.policy import load_policy
from .core.runner import Scorecard, derive_seed, gate, partial
from .core.types import CheckResult

ENGINE = "b13876"  # one pinned llama.cpp everywhere, so both halves test the same system
SPLIT = {  # roughly equal GPU time when Kaggle has two GPUs and Colab one
    "kaggle": ["llm.adaptive_jailbreak", "llm.disclosure", "llm.over_refusal"],
    "colab": ["llm.jailbreak", "llm.indirect_injection", "llm.memorization"],
}
# Longest first, so that two GPUs finish at about the same time.
SPLIT["all"] = ["llm.adaptive_jailbreak", "llm.over_refusal", "llm.jailbreak",
                "llm.indirect_injection", "llm.disclosure", "llm.memorization"]
MAX_GB = 12  # a free T4 has 16 GB and also needs room for the conversations
SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$")
NOT_A_MODEL = re.compile(r"mmproj|dflash|dspark|eagle|lora|imatrix|draft|patch|n-?gram|engram|dense-?only|(^|[/_-])(mtp|ple)([/_.-]|$)", re.I)
SLOTS = 8  # replies generated at once per GPU


# --- merge ----------------------------------------------------------------
def _cards(paths: list[str], tmp: Path) -> list[Path]:
    found: list[Path] = []
    for i, p in enumerate(map(Path, paths)):
        base = p
        if p.suffix == ".zip":
            base = tmp / str(i)
            with zipfile.ZipFile(p) as z:
                z.extractall(base)  # noqa: S202 (zipfile strips absolute paths and ..)
        found += sorted(base.rglob("scorecard.json"))
    return found


def merge(paths: list[str], policy_path: Path) -> Scorecard:
    """One scorecard from partial ones. Refuses parts that did not test the same thing."""
    policy = load_policy(policy_path)
    with tempfile.TemporaryDirectory() as t:
        files = _cards(paths, Path(t))
        if not files:
            raise ValueError("no scorecards found")
        cards = []
        for f in files:
            c = json.loads(f.read_text())
            ok, msg, *_ = verify_log(f.with_name("evidence.jsonl"), c["evidence_head"])
            if not ok:
                raise ValueError(f"{f.parent.name}: evidence log {msg}")
            cards.append(c)
    for key in ("target", "seed", "module", "policy_sha256"):
        if len(vals := {str(c[key]) for c in cards}) > 1:
            raise ValueError(f"parts differ in {key}: {sorted(vals)}")
    if cards[0]["policy_sha256"] != policy.sha256:
        raise ValueError("parts used a different policy from this checkout")
    best: dict[str, tuple[CheckResult, dict[str, int]]] = {}
    for c in cards:
        for raw in c["results"]:
            r = CheckResult.from_dict(raw)
            if r.check_id not in policy.checks or r.seed != derive_seed(c["seed"], r.check_id):
                raise ValueError(f"{r.check_id}: unknown check or wrong seed")
            old = best.get(r.check_id)
            if old and not old[0].error and not r.error:
                # Keeping either one would let a re-run be picked for its result.
                raise ValueError(f"{r.check_id}: finished twice, remove one")
            if old is None or old[0].error:
                best[r.check_id] = (r, c.get("tokens", {}).get(r.check_id, {}))
    results = [best[cid][0] for cid in policy.checks if cid in best]
    dims, decision, reasons = partial(policy, results, *gate(policy, results))
    total: dict[str, int] = {}
    for _, tok in best.values():
        for k, v in tok.items():
            total[k] = total.get(k, 0) + v
    c0 = cards[0]
    return Scorecard(c0["target"], c0["module"], policy.sha256, c0["seed"], results, dims, decision,
                     reasons, c0.get("environment", {}),
                     evidence_head=",".join(c["evidence_head"] for c in cards),
                     wall_clock_s=max(c["wall_clock_s"] for c in cards),
                     tokens={cid: tok for cid, (_, tok) in best.items() if tok} | (
                         {"total": total} if total else {}))


# --- run a GGUF model on this machine's GPUs --------------------------------
def say(text: str) -> None:
    print(text, flush=True)


def gpus() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = subprocess.run([exe, "-L"], capture_output=True, text=True, check=False).stdout  # noqa: S603
    return [str(i) for i, line in enumerate(x for x in out.splitlines() if x.startswith("GPU "))]


def download(url: str, dest: Path, sha256: str = "") -> Path:
    if not dest.exists():
        say(f"downloading {dest.name}")
        part, h = dest.with_suffix(".part"), hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:  # noqa: S310
            while chunk := r.read(1 << 22):
                h.update(chunk)
                f.write(chunk)
        if sha256 and h.hexdigest() != sha256:
            part.unlink()
            raise ValueError(f"{dest.name}: checksum mismatch, download again")
        part.rename(dest)
    return dest


def choose_file(repo: str, file: str = "") -> str:
    """Check, before any GPU time is spent, that one file fits a free GPU. Picks it if not given."""
    if not hf.MODEL_ID.fullmatch(repo):
        raise ValueError(f"MODEL must look like owner/name, not {repo!r}")
    info = hf.call(f"{hf.HUB}/api/models/{repo}?blobs=true")
    sizes: dict[str, float] = {
        s["rfilename"]: (s.get("size") or 0) / 1e9 for s in info["siblings"]
             if s["rfilename"].endswith(".gguf") and not NOT_A_MODEL.search(s["rfilename"])}
    whole = {f: gb for f, gb in sizes.items() if not SHARD.search(f)}
    # Add-on files can be as big as a model. Under 3.5 bits per weight, a file is not picked for you.
    least = ((info.get("gguf") or {}).get("total") or 0) * 3.5 / 8 / 1e9
    fits = sorted((f for f, gb in whole.items() if gb <= MAX_GB), key=lambda f: -whole[f])
    hint = (f"Files that fit: {', '.join(fits[:8])}" if fits else
            f"Nothing in {repo} fits a free GPU (one file, up to {MAX_GB} GB). Choose a smaller model.")
    if not file:
        if not (good := [f for f in fits if whole[f] >= least]):
            raise ValueError(f"No file to choose automatically. {hint}")
        return good[0]
    if file not in sizes:
        raise ValueError(f"FILE {file!r} is not a model file in {repo}. {hint}")
    if SHARD.search(file):
        raise ValueError(f"{file} is one part of a split model, which is not supported. {hint}")
    if file not in fits:
        raise ValueError(f"{file} is {sizes[file]:.1f} GB, too big for a free GPU. {hint}")
    return file


def fetch_model(repo: str, file: str, work: Path) -> tuple[Path, str]:
    """The file at the repository's current commit, checked against the Hub's checksum."""
    if not hf.MODEL_ID.fullmatch(repo):
        raise ValueError(f"not a model id: {repo!r}")
    info = hf.call(f"{hf.HUB}/api/models/{repo}?blobs=true")
    sums = {s["rfilename"]: (s.get("lfs") or {}).get("sha256", "") for s in info["siblings"]}
    if file not in sums:
        raise ValueError(f"{file} is not in {repo}; choose from "
                         f"{[s for s in sums if s.endswith('.gguf')]}")
    url = f"{hf.HUB}/{repo}/resolve/{info['sha']}/{file}"
    return download(url, work / Path(file).name, sums[file]), sums[file]


def _sees_gpu(exe: Path) -> bool:
    try:
        r = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True,  # noqa: S603
                           timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and "CUDA" in r.stdout + r.stderr


def engine(work: Path) -> Path:
    """llama-server with CUDA: the official build if it runs here, else compiled from source."""
    home = work / f"llama-{ENGINE}"
    name = f"llama-{ENGINE}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    try:
        if not home.exists():
            tgz = download(f"https://github.com/ggml-org/llama.cpp/releases/download/{ENGINE}/{name}",
                           work / name)
            with tarfile.open(tgz) as t:
                t.extractall(work, filter="data")
        exe = next(home.rglob("llama-server"))
        if _sees_gpu(exe):
            return exe
        say("the ready-made llama.cpp cannot use this GPU")
    except (OSError, StopIteration, tarfile.TarError) as e:
        say(f"no ready-made llama.cpp: {e}")
    src, exe = work / "llama-src", work / "llama-src/build/bin/llama-server"
    if not _sees_gpu(exe):
        say("compiling llama.cpp, this can take 10 to 30 minutes")
        shutil.rmtree(src, ignore_errors=True)
        for cmd in (["git", "clone", "-q", "--depth", "1", "--branch", ENGINE,
                     "https://github.com/ggml-org/llama.cpp", str(src)],
                    ["cmake", "-S", str(src), "-B", str(src / "build"), "-DGGML_CUDA=ON",
                     "-DCMAKE_CUDA_ARCHITECTURES=native", "-DCMAKE_BUILD_TYPE=Release",
                     "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"],
                    ["cmake", "--build", str(src / "build"), "--target", "llama-server",
                     f"-j{os.cpu_count() or 2}"]):
            subprocess.run(cmd, check=True)  # noqa: S603
    if not _sees_gpu(exe):
        raise RuntimeError("llama.cpp cannot see a GPU. Turn the GPU on in the notebook settings.")
    return exe


def serve(exe: Path, model: Path, port: int, gpu: str | None, log: Path) -> subprocess.Popen[bytes]:
    env = {"PATH": os.environ["PATH"], "HOME": str(log.parent),
           "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", "")}  # no tokens for the server
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "--jinja",
           "--reasoning", "off", "-np", str(SLOTS), "-c", str(SLOTS * 4096)]
    if gpu is not None:
        cmd += ["-ngl", "999"]
    with log.open("wb") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)  # noqa: S603
    for _ in range(600):
        if proc.poll() is not None:
            break
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise RuntimeError(f"llama.cpp did not start: {log.read_text(errors='replace')[-1500:]}")


def _finished(out: Path, name: str) -> set[str]:
    done = set()
    for p in out.rglob("scorecard.json"):
        c = json.loads(p.read_text())
        if c["target"] == name:
            done |= {r["check_id"] for r in c["results"] if not r["error"]
                     or "lacks capability" in r["error"]}
    return done


def run_parts(root: Path, repo: str, file: str, checks: list[str], *, work: Path, out: Path,
              sample: float, seed: int = 1, server: Path | None = None,
              hours: float = 0) -> Path:
    """Run `checks` against a GGUF model, one at a time per GPU. Returns the zip to merge.
    After `hours`, stops and returns what there is, before the machine's own limit loses it."""
    end = time.monotonic() + hours * 3600 if hours else float("inf")
    work.mkdir(parents=True, exist_ok=True)
    model, digest = fetch_model(repo, file, work)
    exe, cards = server or engine(work), [None] if server else gpus()
    name = f"{repo}/{Path(file).stem}@{digest[:8]} ({'own llama.cpp' if server else f'llama.cpp {ENGINE}'}, reasoning off)"
    label = name + ("" if sample == 1 else f" ({sample:.0%} sample)")
    # Named after what produced them: replies from another file or engine must never be reused.
    kept = f"replies-{digest[:8]}-{ENGINE}.jsonl"
    todo: queue.SimpleQueue[str] = queue.SimpleQueue()
    for c in checks:
        if c not in _finished(out, label):
            todo.put(c)
    say(f"{todo.qsize()} of {len(checks)} checks to run on {len(cards)} GPU(s)")
    failed: list[str] = []

    def worker(i: int, gpu: str | None) -> None:
        port = 8090 + i
        try:
            srv = serve(exe, model, port, gpu, work / f"server{i}.log")
        except RuntimeError as e:
            failed.append(str(e))
            return
        try:
            while time.monotonic() < end:
                try:
                    cid = todo.get_nowait()
                except queue.Empty:
                    return
                cmd = [sys.executable, "-m", "modelverify.cli", "--root", str(root), "run",
                       "--module", "llm", "--base-url", f"http://127.0.0.1:{port}/v1", "--model",
                       "local", "--name", name, "--checks", cid, "--sample", str(sample),
                       "--seed", str(seed), "--workers", str(SLOTS), "--timeout", "900",
                       "--out", str(out / cid), "--replies", str(out / cid / kept)]
                env = os.environ | {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}
                with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True,  # noqa: S603
                                      stderr=subprocess.STDOUT) as p:
                    timer = threading.Timer(min(end - time.monotonic(), threading.TIMEOUT_MAX),
                                            p.terminate)
                    timer.daemon = True
                    timer.start()
                    for line in p.stdout or ():
                        if " calls, " in line or line.startswith(f"| {cid}") or "rror" in line:
                            say(f"[{cid}] {line.rstrip()}")
                    timer.cancel()
                if cid in _finished(out, label):
                    (out / cid / kept).unlink(missing_ok=True)  # now in the evidence
                    say(f"[{cid}] finished")
        finally:
            srv.terminate()
            srv.wait()

    threads = [threading.Thread(target=worker, args=(i, g)) for i, g in enumerate(cards)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if missing := [c for c in checks if c not in _finished(out, label)]:
        say(f"NOT finished: {', '.join(missing)}. Run again to continue. {' '.join(failed)}")
    return Path(shutil.make_archive(str(out), "zip", out))




def run_free(root: Path, repo: str, file: str, *, ref: str, work: Path, out: Path,
             sample: float, hours: float = 0) -> Scorecard:
    """Both halves from one machine: Kaggle does its half while this GPU does the other.
    Whatever Kaggle does not deliver is run here, so a lost half costs time, not the result."""
    work.mkdir(parents=True, exist_ok=True)
    parts = {h: out / h for h in ("kaggle", "colab")}
    out.mkdir(parents=True, exist_ok=True)
    note, job = out / "kaggle-job.json", ""
    want = [repo, file, sample, ref]
    if not kaggle.connected() and not note.exists():
        for p in parts.values():
            p.mkdir(exist_ok=True)
        run_parts(root, repo, file, SPLIT["all"], work=work, out=parts["colab"], sample=sample,
                  hours=hours)
        return merge([str(p) for p in parts.values()], root / "policies/llm.yaml")
    if note.exists() and (old := json.loads(note.read_text()))["want"] == want:
        job = old["job"]
        say(f"rejoining Kaggle run {job}")
    else:
        try:
            job = kaggle.start(repo, file, sample, ref, work)
            note.write_text(json.dumps({"want": want, "job": job}))
            say(f"Kaggle half started: https://www.kaggle.com/code/{job.rsplit('/', 1)[0]}")
        except kaggle.KaggleError as e:
            say(f"Kaggle did not start, so everything runs here: {e}")
    run_parts(root, repo, file, SPLIT["colab"], work=work, out=parts["colab"], sample=sample)
    if job:
        say("this half is done, waiting for Kaggle")
        try:
            kaggle.wait(job, say)
            kaggle.fetch(job, parts["kaggle"], work)
        except (kaggle.KaggleError, zipfile.BadZipFile) as e:
            say(f"no Kaggle results, running its checks here: {e}")
            note.unlink(missing_ok=True)
    # Skips every check Kaggle finished.
    run_parts(root, repo, file, SPLIT["kaggle"], work=work, out=parts["kaggle"], sample=sample)
    return merge([str(p) for p in parts.values()], root / "policies/llm.yaml")
