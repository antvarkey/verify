"""Read pickle opcodes without running them. Imports are checked against an allowlist: known-bad
fails, known-good passes, and anything else is reported as unknown rather than assumed safe."""

from __future__ import annotations

import io
import pickletools
import re
from dataclasses import dataclass, field

# Modules with no business in a weights file: each one can run code, reach the network or touch files.
BAD_MODULES = set(["os", "posix", "nt", "sys", "subprocess", "socket", "shutil", "builtins", "__builtin__", "importlib", "runpy", "code", "codeop", "pty", "ctypes", "_ctypes", "cffi", "multiprocessing", "threading", "_thread", "asyncio", "signal", "webbrowser", "urllib", "http", "ftplib", "smtplib", "requests", "httpx", "aiohttp", "telnetlib", "pickle", "_pickle", "cloudpickle", "dill", "marshal", "types", "functools", "operator", "_operator", "timeit", "cProfile", "profile", "pdb", "bdb", "trace", "doctest", "unittest", "pydoc", "idlelib", "lib2to3", "ensurepip", "venv", "pip", "setuptools", "distutils", "sysconfig", "zipimport", "pkgutil", "inspect", "gc", "atexit", "commands", "popen2", "tempfile", "glob", "fileinput", "io", "_io", "linecache", "ssl", "select", "nntplib", "imaplib", "poplib", "xmlrpc", "sqlite3", "logging", "site", "test"])
BAD_NAMES = {"eval", "exec", "execfile", "compile", "system", "popen", "spawn", "getattr", "setattr", "delattr",
             "__import__", "import_module", "open", "load", "loads", "load_library", "load_dll", "runstring",
             "run_module", "run_path", "globals", "__globals__", "__builtins__", "__subclasses__", "f2py"}
SAFE_BUILTINS = {"set", "frozenset", "dict", "list", "tuple", "int", "float", "complex", "bool", "str",
                 "bytes", "bytearray", "slice", "range", "object"}
SAFE = {
    "collections": {"OrderedDict", "defaultdict", "deque", "Counter"},
    "_codecs": {"encode"},
    "copyreg": {"_reconstructor"}, "copy_reg": {"_reconstructor"},
    "datetime": {"datetime", "date", "time", "timedelta", "timezone"},
    "numpy": {"dtype", "ndarray", "float16", "float32", "float64", "int8", "int16", "int32", "int64",
              "uint8", "uint16", "uint32", "uint64", "bool_"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"}, "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy.core.numeric": {"_frombuffer"}, "numpy._core.numeric": {"_frombuffer"},
    "torch": {"Size", "Tensor", "device", "dtype", "float16", "bfloat16", "float32", "float64", "int8", "int16",
              "int32", "int64", "uint8", "bool", "strided"},
    "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter",
                     "_rebuild_parameter_with_state", "_rebuild_qtensor", "_rebuild_sparse_tensor"},
    "torch.nn.parameter": {"Parameter"},
    "torch.storage": {"UntypedStorage", "TypedStorage"},
    "torch.serialization": {"_get_layout"},
    "joblib.numpy_pickle": {"NumpyArrayWrapper"},
}
_STORAGE = re.compile(r"(Double|Float|Half|BFloat16|Long|Int|Short|Char|Byte|Bool|Untyped)Storage")
_STRINGS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}


def classify(module: str, name: str) -> str:
    """'safe' | 'bad' | 'unknown'"""
    if name in SAFE.get(module, ()) or (module in {"builtins", "__builtin__"} and name in SAFE_BUILTINS):
        return "safe"
    if module in {"torch", "torch.cuda"} and _STORAGE.fullmatch(name):
        return "safe"
    parts = {*module.split("."), *name.split(".")}
    if module.split(".", maxsplit=1)[0] in BAD_MODULES or parts & BAD_NAMES:
        return "bad"
    return "unknown"


@dataclass
class PickleReport:
    imports: list[tuple[str, str]] = field(default_factory=list)
    unresolved: int = 0  # imports whose name is computed: normal picklers never do this
    extension: bool = False
    error: str | None = None
    consumed: int = 0


def looks_like_pickle(b: bytes) -> bool:
    if len(b) > 2 and b[0] == 0x80:
        return 1 <= b[1] <= 5
    # Protocol 0/1 has no magic, and plain text can start like one: require a complete parse or a
    # dangerous import (which runs even if the rest of the file is broken).
    if b[:1] not in {bytes([c]) for c in b"()]}cdlSVILFNKJMGBXTU"}:
        return False
    r = read_pickle(b)
    return (r.error is None and r.consumed > 2) or any(classify(*i) == "bad" for i in r.imports)


# joblib writes raw array bytes in the middle of the pickle, which no opcode reader can cross.
_AFTER = (re.compile(rb"\x8c.([\w.]{1,99})\x94?\x8c.([\w.]{1,99})\x94?\x93", re.S),
          re.compile(rb"[ci]([\w.]{1,99})\n([\w.]{1,99})\n"))


def bad_imports_in(b: bytes) -> list[tuple[str, str]]:
    """Dangerous imports spelled out anywhere in bytes that could not be parsed."""
    hits = {(m[1].decode(), m[2].decode()) for p in _AFTER for m in p.finditer(b) if m[1].isascii() and m[2].isascii()}
    return sorted(h for h in hits if classify(*h) == "bad")


_MARK = object()


def read_pickle(b: bytes) -> PickleReport:
    """One pickle. Simulates the stack and memo, so a name built or swapped at load time is still
    resolved to what the unpickler would really import."""
    out, f = PickleReport(), io.BytesIO(b)
    memo: dict[int, object] = {}
    stack: list[object] = []
    try:
        for op, arg, _ in pickletools.genops(f):
            n = op.name
            if n in {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}:
                memo[len(memo) if n == "MEMOIZE" else int(str(arg))] = stack[-1]
                continue
            if n == "DUP":
                stack.append(stack[-1])
                continue
            if n == "STACK_GLOBAL":
                pair = stack[-2:]
                if len(pair) == 2 and all(isinstance(x, str) for x in pair):
                    out.imports.append((str(pair[0]), str(pair[1])))
                else:
                    out.unresolved += 1
            elif n in {"GLOBAL", "INST"}:
                mod, _, name = str(arg).partition(" ")
                out.imports.append((mod, name))
            out.extension |= n.startswith("EXT")
            pops = len(op.stack_before)
            if pickletools.markobject in op.stack_before:
                while stack.pop() is not _MARK:
                    pass
                pops = op.stack_before.index(pickletools.markobject)
            if pops:
                if len(stack) < pops:
                    raise ValueError("stack underflow")
                del stack[-pops:]
            if n == "MARK":
                stack.append(_MARK)
            elif n in _STRINGS:
                stack.append(arg)
            elif n in {"GET", "BINGET", "LONG_BINGET"}:
                stack.append(memo[int(str(arg))])
            else:
                stack += [None] * len(op.stack_after)
    except Exception as e:  # pickletools raises many types on hostile input
        out.error = f"{type(e).__name__}: {e}"[:200]
    out.consumed = f.tell()
    return out
