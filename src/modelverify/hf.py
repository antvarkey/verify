"""Run verify against Hugging Face models.

Two routes, one HF token:
  hosted  an inference provider already serves the model (router.huggingface.co)
  gpu     we rent a GPU through HF Jobs, serve the open weights with vLLM, then cancel it

A GPU job always carries a server-side timeout derived from the caller's spend cap, so the
bill stays bounded even if this process or its network dies."""

from __future__ import annotations

import json
import os
import re
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from types import FrameType, TracebackType
from typing import Any, Self
from urllib.parse import urlparse

HUB = "https://huggingface.co"
ROUTER = "https://router.huggingface.co/v1"
IMAGE = "vllm/vllm-openai:v0.36.0"
PORT = 8000
CHAT_TAGS = {"text-generation", "image-text-to-text", "any-to-any"}
MODEL_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
EXPAND = ("inferenceProviderMapping", "safetensors", "pipeline_tag", "gated", "sha", "tags",
          "trendingScore")
MIN_MINUTES, MAX_MINUTES = 20, 360
EXPOSE_FEE = 0.01


class HFError(RuntimeError):
    pass


def token() -> str:
    return os.environ.get("HF_TOKEN", "")


def call(url: str, body: Any = None, *, method: str | None = None, timeout: float = 30) -> Any:
    headers = {"Content-Type": "application/json"}
    if token():
        headers["Authorization"] = f"Bearer {token()}"
    req = urllib.request.Request(  # noqa: S310 (callers pass https constants)
        url, None if body is None else json.dumps(body).encode(), headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 401 and not token():
            raise HFError("HTTP 401: set HF_TOKEN (huggingface.co/settings/tokens)") from e
        raise HFError(f"HTTP {e.code} from {urlparse(url).hostname}: "
                      f"{e.read(300).decode(errors='replace')}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise HFError(f"cannot reach {urlparse(url).hostname}: {e}") from e


@dataclass(frozen=True)
class Flavor:
    name: str
    gpus: int
    vram_gb: float
    disk_gb: float
    usd_per_hour: float


@dataclass
class Plan:
    """How one model can be tested. `why` explains a missing route."""

    model: str
    sha: str
    tag: str
    size_gb: float | None
    providers: list[str]
    flavor: Flavor | None
    gated: bool
    why: str = ""

    @property
    def routes(self) -> list[str]:
        return ["hosted"] * bool(self.providers) + ["gpu"] * bool(self.flavor)

    def to_dict(self) -> dict[str, Any]:
        f = self.flavor
        return {"model": self.model, "sha": self.sha, "tag": self.tag, "size_gb": self.size_gb,
                "providers": self.providers, "routes": self.routes, "gated": self.gated,
                "flavor": f.name if f else None, "usd_per_hour": f.usd_per_hour if f else None,
                "why": self.why}


def _gb(text: Any) -> float:
    return float(str(text).split()[0])


def flavors() -> list[Flavor]:
    """GPU sizes HF Jobs can start right now, cheapest first."""
    out = []
    for h in call(f"{HUB}/api/jobs/hardware"):
        a = h.get("accelerator") or {}
        if a.get("type") == "gpu" and h.get("availability") == "available":
            out.append(Flavor(h["name"], int(a["quantity"]), _gb(a["vram"]),
                              _gb(h["ephemeralStorage"]), float(h["unitCostUSD"]) * 60))
    return sorted(out, key=lambda f: f.usd_per_hour)


def pick_flavor(size_gb: float, options: list[Flavor]) -> Flavor | None:
    """Cheapest GPU with room for the weights, 20% + 4 GB of working memory, and the download."""
    return next((f for f in options if f.vram_gb >= size_gb * 1.2 + 4
                 and f.disk_gb >= size_gb * 1.1 + 40), None)


def plan_from(info: dict[str, Any], options: list[Flavor]) -> Plan:
    mapping = info.get("inferenceProviderMapping") or []
    if isinstance(mapping, dict):  # single-model and list endpoints use different shapes
        mapping = [{"provider": k, **v} for k, v in mapping.items()]
    providers = [m["provider"] for m in mapping
                 if m.get("status") == "live" and m.get("task") == "conversational"]
    tag, tags = info.get("pipeline_tag") or "unknown", info.get("tags") or []
    size = (info.get("safetensors") or {}).get("totalFileSize")
    gb = round(size / 1e9, 1) if size else None
    p = Plan(info["id"], info.get("sha") or "", tag, gb, providers, None, bool(info.get("gated")))
    if tag not in CHAT_TAGS:
        p.providers, p.why = [], f"{tag} is not a chat model"
    elif "gguf" in tags or gb is None:
        p.why = "no safetensors weights, so no GPU route"
    else:
        p.flavor = pick_flavor(gb, options)
        p.why = "" if p.flavor else f"{gb:g} GB of weights is too big for any GPU size"
    return p


def plan(model: str) -> Plan:
    if not MODEL_ID.fullmatch(model):
        raise HFError(f"not a model id (owner/name): {model!r}")
    q = "&".join(f"expand[]={e}" for e in EXPAND)
    return plan_from(call(f"{HUB}/api/models/{model}?{q}"), flavors())


def trending(limit: int = 20) -> list[Plan]:
    q = "&".join(f"expand[]={e}" for e in EXPAND)
    url = f"{HUB}/api/models?sort=trendingScore&direction=-1&limit={limit}&{q}"
    options = flavors()
    return [plan_from(m, options) for m in call(url)]


def budget_minutes(f: Flavor, max_cost: float) -> int:
    minutes = int(round((max_cost - EXPOSE_FEE) / f.usd_per_hour * 60, 6))
    if minutes < MIN_MINUTES:
        need = f.usd_per_hour * MIN_MINUTES / 60 + 2 * EXPOSE_FEE
        raise HFError(f"${max_cost:.2f} buys {max(minutes, 0)} min of {f.name}; "
                      f"allow at least ${need:.2f}")
    return min(minutes, MAX_MINUTES)


@dataclass
class GPUServer:
    """A vLLM server on HF Jobs that exists only inside the `with` block."""

    plan: Plan
    max_cost: float
    say: Callable[[str], None] = print
    poll_s: float = 10.0
    job: str = ""
    url: str = ""
    _ns: str = ""
    _old: dict[int, Any] = field(default_factory=dict, repr=False)

    def body(self) -> dict[str, Any]:
        f = self.plan.flavor
        if f is None:
            raise HFError(f"no GPU route for {self.plan.model}: {self.plan.why}")
        # No --trust-remote-code: repository code is never executed, only weights are loaded.
        cmd = ["vllm", "serve", self.plan.model, "--revision", self.plan.sha,
               "--served-model-name", self.plan.model, "--host", "0.0.0.0",  # noqa: S104 (in the job)
               "--port", str(PORT), "--max-model-len", "8192",
               "--tensor-parallel-size", str(f.gpus)]
        b: dict[str, Any] = {
            "dockerImage": IMAGE, "command": cmd, "arguments": [], "environment": {},
            "flavor": f.name, "timeoutSeconds": budget_minutes(f, self.max_cost) * 60,
            "schedulingTimeoutSeconds": 900, "expose": {"ports": [PORT]},
            "labels": {"app": "modelverify"}}
        if self.plan.gated:  # the token enters the job only when the download needs it
            b["secrets"] = {"HF_TOKEN": token()}
        return b

    def __enter__(self) -> Self:
        body = self.body()
        self._ns = call(f"{HUB}/api/whoami-v2")["name"]
        for s in (signal.SIGINT, signal.SIGTERM):
            self._old[s] = signal.signal(s, self._interrupted)
        try:
            self.job = call(f"{HUB}/api/jobs/{self._ns}", body)["id"]
            self.say(f"GPU job {HUB}/jobs/{self._ns}/{self.job} on {body['flavor']}, "
                     f"stops by itself after {body['timeoutSeconds'] // 60} min")
            self._wait(time.monotonic() + body["timeoutSeconds"])
        except BaseException:
            self.stop()
            raise
        return self

    def _wait(self, deadline: float) -> None:
        last = ""
        while time.monotonic() < deadline:
            st = call(f"{HUB}/api/jobs/{self._ns}/{self.job}")["status"]
            if st["stage"] != last:
                last = st["stage"]
                self.say(f"job: {last.lower()}")
            if last not in {"RUNNING", "SCHEDULING"}:
                raise HFError(f"job ended before serving ({last}: {st.get('message')}); "
                              f"logs: {HUB}/jobs/{self._ns}/{self.job}")
            if last == "RUNNING":
                urls = st.get("exposeUrls") or [f"https://{self.job}--{PORT}.hf.jobs"]
                self.url = urls[0].rstrip("/") + "/v1"
                try:
                    call(f"{self.url}/models", timeout=10)
                except HFError as e:
                    if "HTTP 401" in str(e) or "HTTP 403" in str(e) or "unnel" in str(e):
                        raise  # a permission or network-policy problem will not fix itself
                else:
                    self.say("model is serving")
                    return
            time.sleep(self.poll_s)
        raise HFError("job hit its time limit before the model was ready")

    def stop(self) -> None:
        for s, h in self._old.items():
            signal.signal(s, h)
        self._old = {}
        if not self.job:
            return
        err: HFError | None = None
        for _ in range(3):
            try:
                call(f"{HUB}/api/jobs/{self._ns}/{self.job}/cancel", {}, method="POST")
                self.say("GPU job cancelled, billing stopped")
                self.job = ""
                return
            except HFError as e:
                err = e
                time.sleep(min(2.0, self.poll_s))
        self.say(f"COULD NOT CANCEL {HUB}/jobs/{self._ns}/{self.job} ({err}). "
                 "Cancel it there, or it runs until its time limit.")

    def _interrupted(self, signum: int, _frame: FrameType | None) -> None:
        # Exit straight after cancelling: worker threads may still hold thousands of calls.
        self.stop()
        os._exit(128 + signum)

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.stop()
