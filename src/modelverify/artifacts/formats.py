"""Bounded, read-only parsers for the headers where model formats can hide code or bad paths."""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Iterator
from typing import Any

MAX_HEADER = 100_000_000
# Chat templates are Jinja programs. Sandboxed renderers block these; older loaders did not.
_JINJA = re.compile(
    r"__(?:class|mro|bases?|subclasses|globals|builtins|init|import|getattribute|dict|code|reduce)__"
    r"|\battr\s*\(|\\x5f\\x5f|\bimport_module\b|\bpopen\b")


def template_risk(t: str) -> str | None:
    m = _JINJA.search(t)
    return m.group() if m else None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate keys in header")
    return d


def safetensors_problem(b: bytes, size: int) -> str | None:
    """`b` holds at least the header. Tensors must tile the body exactly, so nothing can hide in gaps."""
    n = int.from_bytes(b[:8], "little")
    if n > MAX_HEADER or 8 + n > size or 8 + n > len(b):
        return "header length is outside the file"
    try:
        head = json.loads(b[8:8 + n], object_pairs_hook=_unique)
        spans = sorted(tuple(t["data_offsets"]) for k, t in head.items() if k != "__metadata__")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        return f"bad header: {e}"[:160]
    at = 0
    for a, z in spans:
        if a != at or z < a:
            return "tensor offsets overlap or leave gaps"
        at = z
    return None if at == size - 8 - n else "file length does not match the header"


def gguf_strings(b: bytes) -> dict[str, str]:
    """String metadata of a GGUF file (v2/v3)."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    at = 4

    def take(n: int) -> bytes:
        nonlocal at
        if n < 0 or at + n > len(b):
            raise ValueError("metadata runs past the scanned header")
        at += n
        return b[at - n:at]

    def num(fmt: str) -> int:
        return int(struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0])

    def string() -> str:
        return take(num("Q")).decode("utf-8", "replace")

    def value(kind: int, depth: int = 0) -> str | None:
        if kind == 8:
            return string()
        if kind == 9 and depth < 4:
            sub, n = num("I"), num("Q")
            if sub in sizes:
                take(sizes[sub] * n)
                return None
            for _ in range(n):
                value(sub, depth + 1)
            return None
        if kind not in sizes:
            raise ValueError(f"unknown metadata type {kind}")
        take(sizes[kind])
        return None

    if (v := num("I")) not in {2, 3}:
        raise ValueError(f"unsupported GGUF version {v}")
    num("Q")
    out: dict[str, str] = {}
    for _ in range(num("Q")):
        k = string()
        s = value(num("I"))
        if s is not None:
            out[k] = s
    return out


def _fields(b: bytes) -> Iterator[tuple[int, int, Any]]:
    """Protobuf wire format: (field, wire type, value)."""
    at = 0

    def varint() -> int:
        nonlocal at
        x = shift = 0
        while True:
            if at >= len(b) or shift > 63:
                raise ValueError("bad protobuf")
            c = b[at]
            at += 1
            x |= (c & 127) << shift
            shift += 7
            if c < 128:
                return x

    while at < len(b):
        key = varint()
        f, w = key >> 3, key & 7
        if f == 0:
            raise ValueError("bad protobuf")
        if w == 0:
            yield f, w, varint()
            continue
        n = {1: 8, 5: 4}.get(w)
        if w == 2:
            n = varint()
        if n is None or at + n > len(b):
            raise ValueError("bad protobuf")
        yield f, w, b[at:at + n]
        at += n


ONNX_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "ai.onnx.preview.training"}


def onnx_facts(b: bytes) -> tuple[set[str], set[str]]:
    """(operator domains, external data locations), following subgraphs and functions."""
    domains: set[str] = set()
    paths: set[str] = set()

    def sub(m: bytes, want: dict[int, Any], depth: int) -> None:
        if depth > 40:
            raise ValueError("nested too deeply")
        for f, w, v in _fields(m):
            if w == 2 and f in want:
                want[f](v, depth + 1)

    def text(v: bytes) -> str:
        return v.decode("utf-8", "replace")

    def external(v: bytes, _d: int) -> None:
        kv = {f: text(x) for f, w, x in _fields(v) if w == 2}
        if kv.get(1) == "location":
            paths.add(kv.get(2, ""))

    def tensor(v: bytes, d: int) -> None:
        sub(v, {13: external}, d)

    def sparse(v: bytes, d: int) -> None:
        sub(v, {1: tensor, 2: tensor}, d)

    def attribute(v: bytes, d: int) -> None:
        sub(v, {5: tensor, 6: graph, 10: tensor, 11: graph, 22: sparse, 23: sparse}, d)

    def domain(v: bytes, _d: int) -> None:
        domains.add(text(v))

    def node(v: bytes, d: int) -> None:
        sub(v, {5: attribute, 7: domain}, d)

    def graph(v: bytes, d: int) -> None:
        sub(v, {1: node, 5: tensor, 15: sparse}, d)

    def opset(v: bytes, d: int) -> None:
        sub(v, {1: domain}, d)

    def function(v: bytes, d: int) -> None:
        sub(v, {7: node, 9: opset, 11: attribute}, d)

    def training(v: bytes, d: int) -> None:
        sub(v, {1: graph, 2: graph}, d)

    seen: list[int] = []

    def top(v: bytes, d: int) -> None:
        seen.append(1)
        graph(v, d)

    sub(b, {7: top, 8: opset, 20: training, 25: function}, 0)
    if not seen:
        raise ValueError("no graph found")
    return domains, paths


def is_sentencepiece(b: bytes) -> bool:
    """Tokenizer vocabulary: plain protobuf data, a long list of pieces in field 1."""
    try:
        return sum(f == 1 and w == 2 for f, w, _ in _fields(b)) > 10
    except ValueError:
        return False
