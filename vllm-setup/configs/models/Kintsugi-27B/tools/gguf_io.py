"""Minimal GGUF reader + safetensors writer, plus the Kintsugi V-head permutation.

Derived from professorpalmer/Kintsugi-27B `mac/tools/kio.py` (Apache-2.0).
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

_T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_NP = {0: np.float32, 1: np.float16, 24: np.int8, 25: np.int16, 26: np.int32, 27: np.int64, 28: np.float64}
_BLOCK = {2: (32, 18), 8: (32, 34)}
Q4_0, Q8_0 = 2, 8


class GGUF:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]  # noqa: E731
            rstr = lambda: f.read(rd("Q")).decode("utf-8", "surrogateescape")              # noqa: E731

            def rval(t):
                if t == 8:
                    return rstr()
                if t == 9:
                    et, n = rd("I"), rd("Q")
                    if et in _T:
                        sz = struct.calcsize("<" + _T[et])
                        return np.frombuffer(f.read(sz * n), dtype="<" + _T[et].replace("?", "b"))
                    return [rval(et) for _ in range(n)]
                return rd(_T[t])

            self.version, nt, nkv = rd("I"), rd("Q"), rd("Q")
            self.kv = {}
            for _ in range(nkv):
                k = rstr()
                self.kv[k] = rval(rd("I"))
            self.tensors = {}
            for _ in range(nt):
                name = rstr()
                nd = rd("I")
                dims = [rd("Q") for _ in range(nd)]
                ty, off = rd("I"), rd("Q")
                self.tensors[name] = (dims, ty, off)
            align = int(self.kv.get("general.alignment", 32))
            self.data_start = (f.tell() + align - 1) // align * align

    def type_of(self, name: str) -> int:
        return self.tensors[name][1]

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> np.ndarray:
        """Plain tensor in numpy order (ggml dims reversed)."""
        dims, ty, off = self.tensors[name]
        n = int(np.prod(dims))
        a = np.memmap(self.path, dtype=_NP[ty], mode="r", offset=self.data_start + off, shape=(n,))
        return a.reshape(dims[::-1])

    def blocks(self, name: str) -> np.ndarray:
        """Block-quantized tensor as raw bytes [rows, blocks_per_row, bytes_per_block]."""
        dims, ty, off = self.tensors[name]
        per, nbytes = _BLOCK[ty]
        cols, rows = dims[0], int(np.prod(dims[1:]))
        a = np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.data_start + off,
                      shape=(rows, cols // per, nbytes))
        return a


def q8_0_dequant(raw: np.ndarray) -> np.ndarray:
    """Q8_0 bytes [rows, nb, 34] -> f32 weights (ggml: y = d * q)."""
    raw = np.ascontiguousarray(raw)
    d = raw[:, :, 0:2].copy().view(np.float16).reshape(raw.shape[0], raw.shape[1])
    q = raw[:, :, 2:].copy().view(np.int8).reshape(raw.shape[0], raw.shape[1] * 32)
    return (q.reshape(q.shape[0], -1, 32).astype(np.float32)
            * d.astype(np.float32)[:, :, None]).reshape(q.shape).astype(np.float32)


def q4_0_dequant(raw: np.ndarray) -> np.ndarray:
    """Q4_0 bytes [rows, nb, 18] -> f32 weights (ggml: y = (q - 8) * d)."""
    raw = np.ascontiguousarray(raw)
    d = raw[:, :, 0:2].copy().view(np.float16).reshape(raw.shape[0], raw.shape[1])
    qs = raw[:, :, 2:]
    q = np.empty((raw.shape[0], raw.shape[1], 32), dtype=np.int32)
    q[:, :, :16] = qs & 0x0F
    q[:, :, 16:] = qs >> 4
    x = q - 8
    return (x.astype(np.float32) * d.astype(np.float32)[:, :, None]).reshape(x.shape[0], -1).astype(np.float32)


NK, VPK, HD = 16, 3, 128
HEADS = np.array([g * VPK + r for r in range(VPK) for g in range(NK)])


def blocks(n_units: int, unit: int, first: int = 0) -> np.ndarray:
    """Index vector of the GGUF converter: gguf = hf[idx] along one axis."""
    idx = np.arange(first + len(HEADS) * unit)
    v = (HEADS[:, None] * unit + np.arange(unit)[None, :]).reshape(-1) + first
    idx[first:] = v
    assert len(idx) == n_units, (len(idx), n_units)
    return idx


def unpermute(a: np.ndarray, idx: np.ndarray, axis: int) -> np.ndarray:
    """Inverse of `a_gguf = take(a_hf, idx, axis)`: returns a_hf."""
    out = np.empty_like(a)
    sl = [slice(None)] * a.ndim
    sl[axis] = idx
    out[tuple(sl)] = a
    return out


def coded_perm(vax: str | None, ic: int, oc: int):
    """(axis name, index on 16-tiles, index on channels) for one coded projection."""
    if vax == "out_qkv":
        return "out", blocks(oc // 16, HD // 16, 2 * NK * HD // 16), blocks(oc, HD, 2 * NK * HD)
    if vax == "out":
        return "out", blocks(oc // 16, HD // 16), blocks(oc, HD)
    if vax == "in":
        return "in", blocks(ic // 16, HD // 16), blocks(ic, HD)
    return None


LIN = {"linear_attn.in_proj_qkv": ("attn_qkv", "out_qkv"), "linear_attn.in_proj_z": ("attn_gate", "out"),
       "linear_attn.out_proj": ("ssm_out", "in")}
ATT = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
       "self_attn.o_proj": "attn_output"}
MLP = {"mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
P = "model.language_model."

_ST_DT = {np.dtype(np.int8): "I8", np.dtype(np.int16): "I16", np.dtype(np.int32): "I32", np.dtype(np.uint8): "U8",
          np.dtype(np.uint32): "U32", np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
_ST_NP = {v: k for k, v in _ST_DT.items()}


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit pattern (round to nearest even), as uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype(np.uint16)


def write_safetensors(path: str, items, metadata: dict | None = None) -> int:
    """items: list of (name, dtype, shape, producer); producer() runs once, at write time."""
    header, off = {}, 0
    for name, dt, shape, _ in items:
        if dt == "BF16":
            n = int(np.prod(shape)) * 2
            hdt = "BF16"
        else:
            n = int(np.prod(shape)) * np.dtype(dt).itemsize
            hdt = _ST_DT[np.dtype(dt)]
        header[name] = {"dtype": hdt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    if metadata:
        header["__metadata__"] = metadata
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for name, dt, shape, produce in items:
            a = np.ascontiguousarray(produce())
            if dt == "BF16":
                if a.dtype != np.uint16 or tuple(a.shape) != tuple(shape):
                    raise ValueError(f"{name}: BF16 producer must return uint16 bits, got {a.dtype} {a.shape}")
            elif a.dtype != np.dtype(dt) or tuple(a.shape) != tuple(shape):
                raise ValueError(f"{name}: produced {a.dtype} {a.shape}, declared {np.dtype(dt)} {tuple(shape)}")
            f.write(memoryview(a).cast("B"))
    os.replace(tmp, path)
    return off
