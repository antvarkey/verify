"""Download one model file from GitHub, pinned to a commit. Nothing from the repository is ever
executed, and the access token is only ever sent to api.github.com."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

API = "https://api.github.com"
MEDIA = "https://media.githubusercontent.com/media"
MAX_BYTES = 200 * 2**20
SIDECAR = "source.json"
LFS = b"version https://git-lfs.github.com/spec/v1"
_NAME = r"[A-Za-z0-9_.-]+"


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Spec:
    repo: str  # owner/name
    ref: str  # branch, tag or commit; for releases, the tag
    path: str  # file in the repository, or the release asset name
    release: bool = False


def parse_spec(text: str) -> Spec:
    """owner/repo[@ref]:path, or a github.com link to a file or release asset. In links the ref
    ends at the first slash; use the short form for branch names that contain one."""
    if text.startswith("https://github.com/"):
        parts = unquote(urlparse(text).path).strip("/").split("/")
        if len(parts) == 6 and parts[2:4] == ["releases", "download"]:
            spec = Spec("/".join(parts[:2]), parts[4], parts[5], release=True)
        elif len(parts) >= 5 and parts[2] in {"blob", "raw"}:
            spec = Spec("/".join(parts[:2]), parts[3], "/".join(parts[4:]))
        else:
            raise FetchError("link must point to a file (/blob/...) or a release asset")
    elif m := re.fullmatch(rf"({_NAME}/{_NAME})(?:@([^:]+))?:(.+)", text):
        spec = Spec(m[1], m[2] or "HEAD", m[3])
    else:
        raise FetchError(f"cannot read {text!r}: use owner/repo[@ref]:path or a github.com file link")
    segments = [*spec.repo.split("/"), *spec.ref.split("/"), *spec.path.split("/")]
    if not re.fullmatch(f"{_NAME}/{_NAME}", spec.repo) or any(s in {"", ".", ".."} for s in segments):
        raise FetchError(f"invalid repository, ref or path in {text!r}")
    return spec


def _trusted(url: str) -> bool:
    u = urlparse(url)
    host = u.hostname or ""
    return u.scheme == "https" and (host == "api.github.com" or host.endswith(".githubusercontent.com"))


class _Redirects(urllib.request.HTTPRedirectHandler):
    """urllib forwards Authorization to any redirect target; GitHub redirects downloads to storage
    hosts, which must not see the token."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> urllib.request.Request | None:
        if not _trusted(newurl):
            raise FetchError(f"refusing redirect to {urlparse(newurl).hostname}")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlparse(newurl).hostname != "api.github.com":
            new.remove_header("Authorization")
        return new


def _get(url: str, accept: str = "*/*", limit: int = MAX_BYTES) -> bytes:
    if not _trusted(url):
        raise FetchError(f"refusing to contact {urlparse(url).hostname}")
    headers = {"Accept": accept, "User-Agent": "modelverify"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and urlparse(url).hostname == "api.github.com":
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)  # noqa: S310 (https enforced above)
    try:
        with urllib.request.build_opener(_Redirects).open(req, timeout=60) as r:
            data = bytes(r.read(limit + 1))
    except urllib.error.HTTPError as e:
        hint = {401: "GITHUB_TOKEN was rejected", 403: "no access, or rate limited: set GITHUB_TOKEN",
                404: "not found, or private: check the ref and path, or set GITHUB_TOKEN",
                422: "no such branch, tag or commit"}.get(e.code, str(e.reason))
        raise FetchError(f"HTTP {e.code} from {urlparse(url).hostname}: {hint}") from e
    except OSError as e:
        raise FetchError(f"{urlparse(url).hostname}: {e}") from e
    if len(data) > limit:
        raise FetchError(f"file is larger than the {limit // 2**20} MiB limit")
    return data


def fetch(spec: Spec) -> tuple[bytes, dict[str, Any]]:
    """Returns the file and where it came from."""
    base = f"{API}/repos/{spec.repo}"
    commit = _get(f"{base}/commits/{quote(spec.ref)}", "application/vnd.github.sha", 200).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise FetchError(f"GitHub returned an unexpected commit ID for {spec.ref!r}")
    want = None
    if spec.release:
        rel = json.loads(_get(f"{base}/releases/tags/{quote(spec.ref)}", limit=2**24))
        asset = next((a for a in rel["assets"] if a["name"] == spec.path), None)
        if asset is None:
            raise FetchError(f"release {spec.ref} has no asset {spec.path!r}")
        data = _get(f"{base}/releases/assets/{int(asset['id'])}", "application/octet-stream")
        want = (asset.get("digest") or "").removeprefix("sha256:") or None
    else:
        # Download by commit, not by ref, so a push in between cannot swap the file.
        data = _get(f"{base}/contents/{quote(spec.path)}?ref={commit}", "application/vnd.github.raw")
        if data.startswith(LFS):
            oid = re.search(rb"oid sha256:([0-9a-f]{64})", data)
            if not oid:
                raise FetchError("malformed Git LFS pointer")
            want = oid[1].decode()
            data = _get(f"{MEDIA}/{spec.repo}/{commit}/{quote(spec.path)}")
    sha = hashlib.sha256(data).hexdigest()
    if want and sha != want:
        raise FetchError("download does not match the SHA-256 GitHub lists for it")
    return data, {"origin": "github", "repo": spec.repo, "ref": spec.ref, "commit": commit,
                  "path": spec.path, "release_asset": spec.release, "sha256": sha, "bytes": len(data)}


def save(spec: Spec, out: Path) -> Path:
    data, source = fetch(spec)
    out.mkdir(parents=True, exist_ok=True)
    path = out / spec.path.rsplit("/", 1)[-1]
    if path.name == SIDECAR:
        raise FetchError(f"{SIDECAR} is not a model file")
    path.write_bytes(data)
    (out / SIDECAR).write_text(json.dumps(source, indent=2) + "\n")
    return path


def read_saved(path: Path) -> tuple[bytes, dict[str, Any]]:
    """A local model file, with its origin when `fetch` recorded one next to it."""
    if path.stat().st_size > MAX_BYTES:
        raise FetchError(f"file is larger than the {MAX_BYTES // 2**20} MiB limit")
    data = path.read_bytes()
    sha, side = hashlib.sha256(data).hexdigest(), path.parent / SIDECAR
    if side.exists():
        source = dict(json.loads(side.read_text()))
        if str(source.get("path", "")).rsplit("/", 1)[-1] == path.name:
            if source.get("sha256") != sha:
                raise FetchError(f"{path} changed since it was downloaded")
            return data, source
    return data, {"origin": "file", "path": path.name, "sha256": sha, "bytes": len(data)}
