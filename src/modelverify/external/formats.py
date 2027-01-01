"""Read model weights as plain data. No code from a model file can run here: pickles go through
an unpickler that knows only tensors, and anything else is refused."""

from __future__ import annotations

import io
import json
import math
import pickle
import struct
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..classical.model import Array

MAX_UNPACKED = 2**30
Tensors = dict[str, Array]


class FormatError(ValueError):
    pass


# --- safetensors ---------------------------------------------------------------------------

_ST = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4"}


def read_safetensors(data: bytes) -> Tensors:
    try:
        return _safetensors(data)
    except FormatError:
        raise
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        raise FormatError(f"malformed safetensors file: {type(e).__name__}") from e


def _safetensors(data: bytes) -> Tensors:
    if len(data) < 8:
        raise FormatError("truncated safetensors file")
    n = int.from_bytes(data[:8], "little")
    if n > len(data) - 8:
        raise FormatError("safetensors header runs past the end of the file")
    header, body, out = json.loads(data[8:8 + n]), data[8 + n:], {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        if t["dtype"] not in _ST:
            raise FormatError(f"{name}: unsupported dtype {t['dtype']}")
        dt, (a, b), shape = np.dtype(_ST[t["dtype"]]), t["data_offsets"], tuple(t["shape"])
        if min(shape, default=0) < 0 or not 0 <= a <= b <= len(body) or \
                b - a != math.prod(shape) * dt.itemsize:
            raise FormatError(f"{name}: offsets do not match its shape")
        out[name] = np.frombuffer(body[a:b], dt).reshape(shape)
    return out


# --- PyTorch state dict ---------------------------------------------------------------------

_STORAGE = {"DoubleStorage": "<f8", "FloatStorage": "<f4", "HalfStorage": "<f2",
            "LongStorage": "<i8", "IntStorage": "<i4"}


class _RebuildTensor:
    __slots__ = ()  # so that a pickle cannot set attributes on it

    def __call__(self, storage: Any, offset: int, size: tuple[int, ...], stride: tuple[int, ...],
                 *_: Any) -> Array:
        if not isinstance(storage, np.ndarray) or len(size) != len(stride) or \
                min((offset, *size, *stride)) < 0:
            raise FormatError("malformed tensor record")
        # as_strided does no bounds checks of its own
        last = offset + sum((n - 1) * s for n, s in zip(size, stride, strict=True))
        if math.prod(size) and last >= len(storage):
            raise FormatError("tensor reaches outside its storage")
        if math.prod(size) > max(1, len(storage)):
            raise FormatError("tensor is larger than its storage")
        if not math.prod(size):
            return np.zeros(size, storage.dtype)
        return np.lib.stride_tricks.as_strided(
            storage[offset:], size, [s * storage.itemsize for s in stride]).copy()


class _RebuildParameter:
    __slots__ = ()

    def __call__(self, data: Any, *_: Any) -> Any:
        return data


class _TensorUnpickler(pickle.Unpickler):
    def __init__(self, z: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(io.BytesIO(z.read(f"{prefix}/data.pkl")))
        self.z, self.prefix = z, prefix

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _RebuildTensor()
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _RebuildParameter()
        if module == "torch" and name in _STORAGE:
            return _STORAGE[name]
        raise FormatError(f"refused: the file asks to load {module}.{name}. Only plain tensors are "
                          "accepted; save model.state_dict() or export to ONNX")

    def persistent_load(self, pid: Any) -> Array:
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"
                and pid[1] in _STORAGE.values()):
            raise FormatError("malformed storage record")
        return np.frombuffer(self.z.read(f"{self.prefix}/data/{pid[2]}"), np.dtype(pid[1]))


def read_torch(data: bytes) -> Tensors:
    try:
        return _torch(data)
    except FormatError:
        raise
    except Exception as e:  # a hostile pickle or zip can raise almost anything
        raise FormatError(f"unreadable PyTorch file: {type(e).__name__}: {e}") from e


def _torch(data: bytes) -> Tensors:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise FormatError("not a zip-based PyTorch file (torch >= 1.6); legacy pickles are refused") from e
    with z:
        if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
            raise FormatError("file unpacks to more than 1 GiB")
        names = z.namelist()
        pkl = [n for n in names if n.count("/") == 1 and n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise FormatError("not a PyTorch state dict")
        prefix = pkl[0].split("/")[0]
        if any(n.startswith(f"{prefix}/code/") for n in names):
            raise FormatError("refused: TorchScript files contain code; export to ONNX instead")
        if f"{prefix}/byteorder" in names and z.read(f"{prefix}/byteorder") != b"little":
            raise FormatError("big-endian files are not supported")
        obj = _TensorUnpickler(z, prefix).load()
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
            break
    if not isinstance(obj, dict) or not obj or \
            not all(isinstance(k, str) and isinstance(v, np.ndarray) for k, v in obj.items()):
        raise FormatError("no state dict of tensors found")
    return dict(obj)


# --- ONNX (the protobuf fields we need, nothing else) ------------------------------------------

@dataclass
class Node:
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class OnnxGraph:
    nodes: list[Node]
    consts: Tensors
    input: str
    input_shape: list[int | None]  # without the batch dimension; None when dynamic
    output: str


_ONNX_T = {1: "<f4", 6: "<i4", 7: "<i8", 10: "<f2", 11: "<f8"}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        if i >= len(b) or s > 63:
            raise FormatError("malformed protobuf")
        v |= (b[i] & 0x7F) << s
        s, i = s + 7, i + 1
        if not b[i - 1] & 0x80:
            return v, i


def _fields(b: bytes) -> dict[int, list[Any]]:
    out: dict[int, list[Any]] = {}
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        wire = key & 7
        v: Any
        if wire == 0:
            v, i = _varint(b, i)
        elif wire in {1, 2, 5}:
            n, i = _varint(b, i) if wire == 2 else ((8, i) if wire == 1 else (4, i))
            v, i = b[i:i + n], i + n
            if i > len(b):
                raise FormatError("truncated protobuf")
        else:
            raise FormatError("malformed protobuf")
        out.setdefault(key >> 3, []).append(v)
    return out


def _signed(v: int) -> int:
    return v - 2**64 if v >= 2**63 else v


def _ints(vals: list[Any]) -> list[int]:
    out: list[int] = []
    for v in vals:  # packed or not
        if isinstance(v, int):
            out.append(_signed(v))
        else:
            i = 0
            while i < len(v):
                x, i = _varint(v, i)
                out.append(_signed(x))
    return out


def _tensor(b: bytes) -> tuple[str, Array]:
    f = _fields(b)
    name, dims, kind = f.get(8, [b""])[0].decode(), _ints(f.get(1, [])), f.get(2, [0])[0]
    if 13 in f or f.get(14, [0])[0]:
        raise FormatError(f"{name}: weights are in a separate file, which is not supported")
    if kind not in _ONNX_T:
        raise FormatError(f"{name}: unsupported tensor type {kind}")
    dt = np.dtype(_ONNX_T[kind])
    if 9 in f:
        arr = np.frombuffer(f[9][0], dt)
    elif kind in {1, 11}:
        arr = np.frombuffer(b"".join(f.get(4 if kind == 1 else 10, [])), dt)
    elif kind in {6, 7}:
        arr = np.array(_ints(f.get(5 if kind == 6 else 7, [])), dt)
    else:
        raise FormatError(f"{name}: unsupported float16 encoding")
    if min(dims, default=0) < 0 or arr.size != math.prod(dims):
        raise FormatError(f"{name}: data does not match its shape")
    return name, arr.reshape(dims)


def _attr(b: bytes) -> tuple[str, Any]:
    f = _fields(b)
    name, kind = f[1][0].decode(), f.get(20, [0])[0]
    if kind == 1:
        return name, struct.unpack("<f", f[2][0])[0] if 2 in f else 0.0
    if kind == 2:
        return name, _signed(f.get(3, [0])[0])
    if kind == 3:
        return name, f.get(4, [b""])[0].decode()
    if kind == 4:
        return name, _tensor(f[5][0])[1]
    if kind == 6:
        return name, np.frombuffer(b"".join(f.get(7, [])), "<f4").tolist()
    if kind == 7:
        return name, _ints(f.get(8, []))
    raise FormatError(f"attribute {name}: unsupported type {kind}")


def read_onnx(data: bytes) -> OnnxGraph:
    try:
        return _onnx(data)
    except FormatError:
        raise
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, struct.error) as e:
        raise FormatError(f"malformed ONNX file: {type(e).__name__}") from e


def _onnx(data: bytes) -> OnnxGraph:
    model = _fields(data)
    if 7 not in model:
        raise FormatError("not an ONNX model")
    g = _fields(model[7][0])
    nodes = []
    for raw in g.get(1, []):
        f = _fields(raw)
        op, domain = f[4][0].decode(), f.get(7, [b""])[0].decode()
        if domain not in {"", "ai.onnx"}:
            raise FormatError(f"custom operator {domain}.{op} is not supported")
        nodes.append(Node(op, [x.decode() for x in f.get(1, [])], [x.decode() for x in f.get(2, [])],
                          dict(_attr(a) for a in f.get(5, []))))
    consts = dict(_tensor(t) for t in g.get(5, []))
    infos = {f[1][0].decode(): f for f in map(_fields, g.get(11, []))}
    inputs = [n for n in infos if n not in consts]  # old files also list weights as inputs
    outputs = [_fields(o)[1][0].decode() for o in g.get(12, [])]
    if len(inputs) != 1 or len(outputs) != 1:
        raise FormatError(f"need one input and one output, found {len(inputs)} and {len(outputs)}")
    dims = []
    shape = _fields(_fields(infos[inputs[0]][2][0])[1][0]).get(2, [b""])[0]
    for d in _fields(shape).get(1, []):
        v = _fields(d).get(1, [0])[0]
        dims.append(int(v) or None)
    return OnnxGraph(nodes, consts, inputs[0], dims[1:], outputs[0])
