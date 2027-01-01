"""Local web page for free runs: it only tests models served on this machine.

It has no paid route, never passes --allow-paid, and gives runs no API keys. Each run is a
separate CLI process, so the egress guard (which patches sockets process-wide) never touches
this server and Stop is a signal."""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import dashboard, hf

PAGE = Path(__file__).with_name("ui.html")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MODEL_NAME = re.compile(r"\w[\w./:@+-]*")
KEYS = {"HF_TOKEN", "MODELVERIFY_API_KEY"}


def check_local(url: str) -> None:
    u = urlparse(url)
    if u.scheme not in {"http", "https"} or u.hostname not in LOOPBACK:
        raise ValueError("the server must be on this computer, e.g. http://127.0.0.1:8080/v1")
    try:
        socket.create_connection((u.hostname, u.port or 80), timeout=2).close()
    except OSError as e:
        raise ValueError(f"no model server is answering at {url}") from e


class Runner:
    """One run at a time: parallel runs would compete for this machine."""

    def __init__(self, root: Path, out: str) -> None:
        self.root, self.out = root, root / out
        self.proc: subprocess.Popen[str] | None = None
        self.lines: list[str] = []
        self.model = ""
        self._lock = threading.Lock()

    def start(self, q: dict[str, Any]) -> None:
        model, url = str(q.get("model", "")), str(q.get("url", ""))
        sample = float(q.get("sample") or 1)
        if not MODEL_NAME.fullmatch(model) or not 0 < sample <= 1:
            raise ValueError("bad model or sample")
        check_local(url)
        cmd = [sys.executable, "-m", "modelverify.cli", "--root", str(self.root), "run",
               "--module", "llm", "--base-url", url, "--model", model,
               "--sample", str(sample), "--out", str(self.out)]
        env = {k: v for k, v in os.environ.items() if k not in KEYS}
        env["no_proxy"] = env["NO_PROXY"] = ",".join(LOOPBACK)
        with self._lock:
            if self.running:
                raise ValueError(f"{self.model} is still running")
            self.lines, self.model = [], model
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,  # noqa: S603
                                         text=True, start_new_session=True, env=env)
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc: subprocess.Popen[str]) -> None:
        for line in proc.stdout or ():
            self.lines.append(line.rstrip("\n"))
        proc.wait()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc and self.running:
            self.proc.send_signal(signal.SIGTERM)

    def status(self) -> dict[str, Any]:
        return {"model": self.model, "running": self.running, "lines": self.lines[-200:],
                "exit": self.proc.poll() if self.proc else None}

    def cards(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.out.glob("*/scorecard.json"), key=lambda p: -p.stat().st_mtime)[:50]:
            c = json.loads(p.read_text())
            out.append({"id": p.parent.name, "target": c["target"], "decision": c["decision"],
                        "reasons": c["reasons"], "tokens": c.get("tokens", {}).get("total", {}),
                        "results": [{"check": r["check_id"], "verdict": r["verdict"],
                                     "threshold": r.get("threshold"), "error": r.get("error"),
                                     "m": (r["measurements"] or [None])[0]} for r in c["results"]]})
        return out


def make_server(root: Path, port: int, out: str) -> ThreadingHTTPServer:
    key, runner = secrets.token_urlsafe(24), Runner(root, out)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode())

        def _local(self) -> bool:
            # Blocks DNS rebinding: another site's name pointed at 127.0.0.1.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in {"127.0.0.1", "localhost"}:
                return True
            self._json({"error": "local access only"}, 403)
            return False

        def do_GET(self) -> None:
            if not self._local():
                return
            if self.path == "/":
                self._send(200, PAGE.read_text().replace("__KEY__", key).encode(),
                           "text/html; charset=utf-8")
            elif self.path == "/dashboard":
                self._send(200, dashboard.render(runner.out, root / "policies").encode(),
                           "text/html; charset=utf-8")
            elif self.path == "/api/models":
                try:
                    self._json([{"model": p.model, "size_gb": p.size_gb}
                                for p in hf.trending(30) if p.tag in hf.CHAT_TAGS])
                except hf.HFError as e:
                    self._json({"error": str(e)}, 502)
            elif self.path == "/api/status":
                self._json(runner.status())
            elif self.path == "/api/cards":
                self._json(runner.cards())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._local():
                return
            # Other sites must not be able to start runs.
            if not secrets.compare_digest(self.headers.get("X-Key") or "", key):
                self._json({"error": "bad key, reload the page"}, 403)
                return
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 10_000)
                q = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/run":
                    runner.start(q)
                elif self.path == "/api/stop":
                    runner.stop()
                else:
                    self._json({"error": "not found"}, 404)
                    return
                self._json(runner.status())
            except (ValueError, TypeError, AttributeError) as e:
                self._json({"error": str(e)}, 400)

        def log_message(self, *_: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.runner = runner  # type: ignore[attr-defined]
    return srv


def serve(root: Path, port: int, out: str) -> None:
    srv = make_server(root, port, out)
    print(f"http://127.0.0.1:{srv.server_address[1]}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner: Runner = srv.runner  # type: ignore[attr-defined]
        runner.stop()
        if runner.proc:
            runner.proc.wait()
