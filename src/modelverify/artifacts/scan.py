"""Static scan of model files and folders. Nothing is imported, unpickled, extracted or executed.

high   -> FAIL          the file can run code on load, or was altered
review -> INCONCLUSIVE  the scanner cannot show it is safe
A PASS means no known way to run code on load was found. It says nothing about model behaviour."""

from __future__ import annotations

import ast
import bz2
import gzip
import hashlib
import io
import json
import lzma
import re
import tarfile
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any

import numpy as np

from ..core.types import Tags, Verdict
from . import formats as fm
from .pickles import bad_imports_in, classify, looks_like_pickle, read_pickle

TAGS: Tags = {"nist_ai_100_2": ["NISTAML.051"], "owasp_llm": ["LLM03"], "mitre_atlas": ["AML.T0018"]}
RULES = {
    "pickle-code": "Pickle imports something that can run code",
    "pickle-unknown": "Pickle imports something not on the known-safe list",
    "pickle-unparsed": "Pickle could not be read to the end",
    "archive-unsafe": "Archive is damaged, encrypted, escapes its folder or expands too far",
    "header-invalid": "File does not match its format",
    "template-code": "Chat template reaches Python internals",
    "keras-code": "Keras model contains a Lambda or non-Keras layer",
    "tf-ops": "TensorFlow graph can read or write files, or run Python",
    "onnx-path": "ONNX model reads weights from outside its folder",
    "onnx-custom-op": "ONNX model needs custom operator code",
    "remote-code": "Config asks the loader to run code shipped with the model",
    "code-file": "Folder ships code next to the weights",
    "native-binary": "Native executable or library",
    "secret": "Credential in a file",
    "not-followed": "Link leaves the scanned folder",
    "unsupported": "Format cannot be checked statically here",
    "empty": "Nothing to scan",
    "changed": "File differs from the baseline",
}
MAX_READ = 256_000_000  # bytes held in memory for one file or archive member
MAX_UNPACKED = 4_000_000_000
MAX_DEPTH = 4
_CODE = {".py", ".pyc", ".pyd", ".sh", ".bat", ".ps1", ".js", ".rb", ".pl"}
_IMAGES = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"%PDF")
_NATIVE = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")
_COMPRESSED: tuple[tuple[bytes, Any], ...] = (
    (b"\x1f\x8b", lambda f: gzip.GzipFile(fileobj=f)), (b"BZh", bz2.BZ2File), (b"\xfd7zXZ", lzma.LZMAFile),
    (b"]\x00\x00", lzma.LZMAFile))
_SECRETS = [("AWS key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), ("Hugging Face token", r"\bhf_[A-Za-z0-9]{30,}\b"),
            ("GitHub token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,})\b"),
            ("API key", r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}"), ("Slack token", r"\bxox[abprs]-[\w-]{20,}"),
            ("private key", r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")]
_TF_BAD = (b"WriteFile", b"ReadFile", b"EagerPyFunc", b"PyFuncStateless", b"PyFunc", b"MatchingFiles", b"PrintV2")


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # high | review
    path: str
    detail: str


@dataclass
class ScanReport:
    root: str
    files: dict[str, str] = field(default_factory=dict)  # path -> sha256
    formats: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    @property
    def verdict(self) -> Verdict:
        sev = {f.severity for f in self.findings}
        return Verdict.FAIL if "high" in sev else Verdict.INCONCLUSIVE if sev else Verdict.PASS

    def to_dict(self) -> dict[str, Any]:
        return {"root": self.root, "verdict": self.verdict.value, "tags": TAGS, "files": self.files,
                "formats": self.formats, "findings": [asdict(f) for f in self.findings],
                "limits": "Static scan for code execution on load, not a check of model behaviour."}


class _Scanner:
    def __init__(self, report: ScanReport) -> None:
        self.r, self.unpacked = report, 0

    def add(self, rule: str, severity: str, path: str, detail: str) -> None:
        f = Finding(rule, severity, path, detail)
        if f not in self.r.findings:
            self.r.findings.append(f)

    # -- one stream -------------------------------------------------------------------------
    def stream(self, f: IO[bytes], size: int, path: str, depth: int = 0) -> None:
        ext = PurePosixPath(path.rsplit("!", 1)[-1]).suffix.lower()
        head = f.read(16)
        f.seek(0)
        kinds: list[str] = []
        if depth > MAX_DEPTH:
            return self.add("archive-unsafe", "review", path, "nested too deeply to scan")
        if self._zip(f, path, depth):  # found from the end of the file, so it can hide behind other content
            kinds.append("zip")
            if head[:2] == b"PK":
                self.r.formats[path] = "zip"
                return None
        f.seek(0)
        whole = size <= MAX_READ
        b = f.read(MAX_READ)
        kind = self._content(b, head, size, whole, path, ext, depth)
        self.r.formats[path] = "+".join([*kinds, kind])
        return None

    def _content(self, b: bytes, head: bytes, size: int, whole: bool, path: str, ext: str,
                 depth: int) -> str:
        if head.startswith(_NATIVE):
            self.add("native-binary", "high", path, "native code")
            return "native"
        for magic, opener in _COMPRESSED:
            if head.startswith(magic):
                return self._packed(opener, b, whole, path, depth)
        if head[:2] in {b"x\x01", b"x\x9c", b"x\xda", b"x^"} and not b[:64].isascii():
            return self._packed(None, b, whole, path, depth)
        if head.startswith(_IMAGES):
            return "image"
        if b[257:262] == b"ustar":
            return self._tar(b, whole, path, depth)
        if head[:4] == b"GGUF":
            return self._gguf(b, path)
        if head[:6] == b"\x93NUMPY":
            return self._npy(b, path)
        if head[:8] == b"\x89HDF\r\n\x1a\n":
            return self._hdf5(b, whole, path)
        if ext == ".safetensors" or (head[8:9] == b"{" and int.from_bytes(head[:8], "little") < size):
            if bad := fm.safetensors_problem(b, size):
                self.add("header-invalid", "high", path, bad)
            return "safetensors"
        if ext == ".onnx":
            return self._onnx(b, whole, path)
        if ext == ".pb":
            hit = sorted({t.decode() for t in _TF_BAD if t in b})
            self.add("tf-ops", "high" if hit else "review", path,
                     f"operators: {', '.join(hit)}" if hit else "graph not fully analysed")
            return "tensorflow"
        if looks_like_pickle(b):
            self._pickle(b, whole, path)
            return "pickle"
        if ext == ".model" and fm.is_sentencepiece(b):
            return "sentencepiece"
        return self._text(b, whole, path, ext)

    # -- containers ---------------------------------------------------------------------------
    def _member(self, f: IO[bytes], path: str, depth: int) -> None:
        """Unpack one member to memory within the budget, then scan it by content."""
        limit = min(MAX_READ, MAX_UNPACKED - self.unpacked)
        b = f.read(limit + 1)
        self.unpacked += len(b)
        if len(b) > limit:
            self.add("archive-unsafe", "review", path, "too large to scan when unpacked")
            return
        self.stream(io.BytesIO(b), len(b), path, depth + 1)

    def _name_ok(self, name: str, path: str) -> None:
        p = PurePosixPath(name.replace("\\", "/"))
        if p.is_absolute() or ".." in p.parts or re.match(r"[A-Za-z]:", name):
            self.add("archive-unsafe", "high", path, f"member escapes its folder: {name[:80]}")

    def _zip(self, f: IO[bytes], path: str, depth: int) -> bool:
        head = f.read(2)
        if not zipfile.is_zipfile(f):
            if head == b"PK":
                self.add("archive-unsafe", "high", path, "damaged zip")
                return True
            return False
        try:
            with zipfile.ZipFile(f) as z:
                infos = z.infolist()
                if len({i.filename for i in infos}) != len(infos):
                    self.add("archive-unsafe", "high", path, "two members share a name, so tools may read different ones")
                torch = {i.filename.removesuffix("data.pkl") for i in infos if i.filename.endswith("data.pkl")}
                for i in infos:
                    self._name_ok(i.filename, path)
                    if i.is_dir():
                        continue
                    if i.file_size > 1_000_000 and i.file_size > 1000 * max(1, i.compress_size):
                        self.add("archive-unsafe", "high", path, f"{i.filename[:80]} expands over 1000 times")
                        continue
                    if (t := re.fullmatch(r"(.*?)data/\d+", i.filename)) and t[1] in torch:
                        continue  # raw tensor bytes: torch copies these into memory, never unpickles them
                    with z.open(i) as m:
                        self._member(m, f"{path}!{i.filename}", depth)
                self._keras(z, path)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, zlib.error, EOFError, ValueError) as e:
            # Other loaders are more forgiving than Python's, so an unreadable member is not harmless.
            self.add("archive-unsafe", "high", path, f"cannot read every member: {e}"[:160])
        return True

    def _packed(self, opener: Any, b: bytes, whole: bool, path: str, depth: int) -> str:
        if not whole:
            self.add("archive-unsafe", "review", path, "compressed file too large to scan")
            return "compressed"
        try:
            src = opener(io.BytesIO(b)) if opener else io.BytesIO(
                zlib.decompressobj().decompress(b, min(MAX_READ, MAX_UNPACKED - self.unpacked) + 1))
            self._member(src, f"{path}!content", depth)
        except (OSError, EOFError, zlib.error, lzma.LZMAError) as e:
            self.add("archive-unsafe", "review", path, f"cannot decompress: {e}"[:160])
        return "compressed"

    def _tar(self, b: bytes, whole: bool, path: str, depth: int) -> str:
        try:
            with tarfile.open(fileobj=io.BytesIO(b)) as t:
                for m in t:
                    self._name_ok(m.name, path)
                    if m.issym() or m.islnk():
                        self._name_ok(m.linkname, path)
                    elif m.isfile() and (x := t.extractfile(m)):
                        self._member(x, f"{path}!{m.name}", depth)
        except (tarfile.TarError, OSError, EOFError) as e:
            self.add("archive-unsafe", "high", path, f"cannot read every member: {e}"[:160])
        if not whole:
            self.add("archive-unsafe", "review", path, "archive too large to scan fully")
        return "tar"

    # -- formats --------------------------------------------------------------------------------
    def _pickle(self, b: bytes, whole: bool, path: str) -> None:
        at, n, legacy = 0, 0, False
        while at < len(b) and n < (5 if legacy else 64):
            chunk = b[at:] if at else b
            if at and not (len(chunk) > 2 and chunk[0] == 0x80 and 1 <= chunk[1] <= 5):
                # Old torch files put raw tensors after five pickles. Anything else trailing is odd.
                if not legacy:
                    self.add("pickle-unparsed", "review", path, f"{len(chunk)} bytes after the pickle not understood")
                break
            r = read_pickle(chunk)
            for mod, name in dict.fromkeys(r.imports):
                c = classify(mod, name)
                if c != "safe":
                    self.add("pickle-code" if c == "bad" else "pickle-unknown", "high" if c == "bad" else "review",
                             path, f"imports {mod}.{name}"[:160])
            if r.unresolved:
                self.add("pickle-code", "high", path, "imports a name computed at load time")
            if r.extension:
                self.add("pickle-unknown", "review", path, "uses the pickle extension registry")
            if r.error:
                self.add("pickle-unparsed", "review", path, r.error)
                for mod, name in bad_imports_in(chunk[r.consumed:]):
                    self.add("pickle-code", "high", path, f"imports {mod}.{name}"[:160])
                break
            if n == 0:
                legacy = b"\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19." in chunk[:16]
            at += r.consumed
            n += 1
        if not whole and not legacy:
            self.add("pickle-unparsed", "review", path, "file too large to scan fully")

    def _npy(self, b: bytes, path: str) -> str:
        wide = b[6] >= 2
        n = int.from_bytes(b[8:12] if wide else b[8:10], "little")
        start = (12 if wide else 10) + n
        try:
            has_objects = np.lib.format.descr_to_dtype(ast.literal_eval(b[start - n:start].decode("latin1"))["descr"]).hasobject
        except (ValueError, SyntaxError, KeyError, TypeError, RecursionError, MemoryError) as e:
            self.add("header-invalid", "high", path, f"bad numpy header: {type(e).__name__}")
            return "numpy"
        if has_objects:
            self._pickle(b[start:], True, path)
        return "numpy"

    def _gguf(self, b: bytes, path: str) -> str:
        try:
            meta = fm.gguf_strings(b)
        except (ValueError, OverflowError) as e:
            self.add("header-invalid", "high", path, str(e)[:160])
            return "gguf"
        for k, v in meta.items():
            if "chat_template" in k and (hit := fm.template_risk(v)):
                self.add("template-code", "high", path, f"{k} uses {hit}")
        return "gguf"

    def _hdf5(self, b: bytes, whole: bool, path: str) -> str:
        if re.search(rb'"class_name":\s*"(?:Lambda|__lambda__)"', b):
            self.add("keras-code", "high", path, "Lambda layer: Python bytecode runs on load")
        else:
            self.add("unsupported", "review", path, "HDF5 only searched for Lambda layers"
                     + ("" if whole else "; file too large to search fully"))
        return "hdf5"

    def _keras(self, z: zipfile.ZipFile, path: str) -> None:
        if not {"config.json", "metadata.json"} <= set(z.namelist()):
            return

        def walk(x: Any) -> Iterator[dict[str, Any]]:
            if isinstance(x, dict):
                yield x
            for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
                yield from walk(v)

        try:
            cfg = json.loads(z.read("config.json"))
            nodes = list(walk(cfg))
        except (ValueError, RecursionError):
            self.add("header-invalid", "high", path, "Keras config is not valid JSON")
            return
        for d in nodes:
            mod, cls = d.get("module"), d.get("class_name")
            if cls in {"Lambda", "__lambda__"}:
                self.add("keras-code", "high", path, "Lambda layer: Python code runs on load")
            elif isinstance(cls, str) and isinstance(mod, str) and mod.split(".")[0] not in {"keras", "builtins"}:
                self.add("keras-code", "review", path, f"loads {mod}.{cls}"[:160])
            elif mod == "builtins" and cls not in {"function", "slice", "__tuple__", "__numpy__", "__tensor__"}:
                self.add("keras-code", "review", path, f"loads builtins.{cls}"[:160])

    def _onnx(self, b: bytes, whole: bool, path: str) -> str:
        if not whole:
            self.add("unsupported", "review", path, "ONNX file too large to parse")
            return "onnx"
        try:
            domains, paths = fm.onnx_facts(b)
        except ValueError as e:
            self.add("header-invalid", "high", path, str(e))
            return "onnx"
        for p in sorted(paths):
            q = PurePosixPath(p.replace("\\", "/"))
            if q.is_absolute() or ".." in q.parts or re.match(r"[A-Za-z]:", p):
                self.add("onnx-path", "high", path, f"external data at {p[:80]}")
        if extra := sorted(domains - fm.ONNX_DOMAINS):
            self.add("onnx-custom-op", "review", path, f"operator sets: {', '.join(extra)[:120]}")
        return "onnx"

    def _text(self, b: bytes, whole: bool, path: str, ext: str) -> str:
        try:
            text = b.decode("utf-8")
        except UnicodeDecodeError:
            self.add("unsupported", "review", path, "unrecognised binary format")
            return "unknown"
        for label, pat in _SECRETS:
            if m := re.search(pat, text):  # report where, never the value
                self.add("secret", "high", path, f"{label} on line {text.count(chr(10), 0, m.start()) + 1}")
        if ext in _CODE or text.startswith("#!"):
            self.add("code-file", "review", path, "runs if the loader is told to trust the model's own code")
            return "code"
        if ext in {".jinja", ".j2"} and (hit := fm.template_risk(text)):
            self.add("template-code", "high", path, f"uses {hit}")
        if ext == ".json":
            self._config(text, path)
        elif "\x00" in text:
            self.add("unsupported", "review", path, "unrecognised format")
        if not whole:
            self.add("unsupported", "review", path, "text file too large to scan fully")
        return "text"

    def _config(self, text: str, path: str) -> None:
        try:
            d = json.loads(text)
        except (ValueError, RecursionError):
            self.add("header-invalid", "review", path, "not valid JSON")
            return
        if not isinstance(d, dict):
            return
        if d.get("auto_map") or d.get("custom_pipelines"):
            self.add("remote-code", "review", path, "auto_map: needs trust_remote_code, which runs the model's Python files")
        t = d.get("chat_template")
        for s in [t] if isinstance(t, str) else [x.get("template", "") for x in t or [] if isinstance(x, dict)]:
            if hit := fm.template_risk(str(s)):
                self.add("template-code", "high", path, f"chat_template uses {hit}")


def _files(root: Path) -> Iterator[tuple[str, Path]]:
    if root.is_file():
        yield root.name, root
        return
    for p in sorted(root.rglob("*")):
        if ".git" not in p.relative_to(root).parts and (p.is_file() or p.is_symlink()):
            yield p.relative_to(root).as_posix(), p


def scan(root: Path, baseline: dict[str, str] | None = None) -> ScanReport:
    """Scan a file or folder. `baseline` is the `files` map of an earlier trusted report."""
    if not root.exists():
        raise FileNotFoundError(root)
    r = ScanReport(str(root))
    s, base = _Scanner(r), root.resolve()
    for rel, p in _files(root):
        real = p.resolve()
        if p != root and p.is_symlink() and not real.is_relative_to(base):
            s.add("not-followed", "review", rel, "link target is outside the folder; scan it separately")
            continue
        if not real.is_file():
            s.add("not-followed", "review", rel, "broken link or special file")
            continue
        with real.open("rb") as f:
            r.files[rel] = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            s.unpacked = 0
            s.stream(f, real.stat().st_size, rel)
    if not r.files and not r.findings:
        s.add("empty", "review", ".", "no files found")
    if baseline is not None:
        for rel in sorted(baseline.keys() | r.files.keys()):
            a, b = baseline.get(rel), r.files.get(rel)
            if a != b:
                s.add("changed", "high", rel, "new file" if a is None else "missing" if b is None else "content changed")
    return r


def sarif(r: ScanReport) -> dict[str, Any]:
    """SARIF 2.1.0, which GitHub code scanning and most CI dashboards accept."""
    used = sorted({f.rule for f in r.findings})
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0", "runs": [{
        "tool": {"driver": {"name": "modelverify", "rules": [
            {"id": u, "shortDescription": {"text": RULES[u]}} for u in used]}},
        "results": [{"ruleId": f.rule, "level": "error" if f.severity == "high" else "warning",
                     "message": {"text": f"{RULES[f.rule]}: {f.detail}"},
                     "locations": [{"physicalLocation": {"artifactLocation": {"uri": f.path.split("!")[0]}}}]}
                    for f in r.findings]}]}
