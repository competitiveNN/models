"""Escha W2 codec (Apache-2.0).

Derived from EschaLabs/escha-mlx `escha_mlx/ref.py` (bit-exact NumPy reference)
and professorpalmer/Kintsugi-27B `mac/tools/kio.py`.
"""
from __future__ import annotations

import numpy as np

RS = 0.088388347648  # 1/sqrt(128), the f32 constant the format pins
M32 = 0xFFFFFFFF


def cba_lut() -> np.ndarray:
    """65536-entry fp16 LUT: 16-bit state -> decoded half (cbA codebook)."""
    x = np.arange(65536, dtype=np.uint64)
    x = (x * np.uint64(0xCBAC1FED)) & np.uint64(M32)
    x = (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    lo = (x & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = ((x >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16)
    return (lo + hi).astype(np.float16)


_LUT = cba_lut()


def _positions() -> np.ndarray:
    """Flat tile position (row * 16 + col) for value index lane * 8 + j."""
    pos = np.empty(256, dtype=np.int64)
    for lane in range(32):
        l0 = lane & ~4
        c_off = (lane >> 2) & 1
        for j in range(8):
            fi = j >> 1
            row = (lane & 3) * 2 + (j & 1) + (fi & 1) * 8
            col = 2 * ((l0 >> 3) + (4 if j >= 4 else 0)) + c_off
            pos[lane * 8 + j] = row * 16 + col
    return pos


_POS = _positions()


def _k2_lane_consts():
    i0s, i1s, shifts = [], [], []
    for lane in range(32):
        t_off = lane * 8
        i1 = t_off >> 4
        i0s.append((i1 + 15) & 15)
        i1s.append(i1)
        shifts.append(((~t_off) & 8) << 1)
    return np.array(i0s), np.array(i1s), np.array(shifts, dtype=np.uint64)


def _k3_lane_consts():
    i0s, i2s, s2s = [], [], []
    for lane in range(32):
        t_off = lane * 8
        b1 = (t_off + 257) * 3
        b0, b2 = b1 - 16, b1 + 21
        i0, i2 = b0 >> 5, (b2 - 1) >> 5
        i0s.append(i0 % 24)
        i2s.append(i2 % 24)
        s2s.append(((i2 + 1) << 5) - b2)
    return np.array(i0s), np.array(i2s), np.array(s2s, dtype=np.uint64)


_K2 = _k2_lane_consts()
_K3 = _k3_lane_consts()


def reconstruct_bare(code: np.ndarray, in_features: int, out_features: int, K: int,
                     tile_chunk: int = 65536) -> np.ndarray:
    """Packed (in/16, out/16, 16K) int16 -> (in, out) fp16 bare weight."""
    tk, tn = in_features // 16, out_features // 16
    flat = np.ascontiguousarray(code.reshape(tk * tn, 16 * K).astype(np.uint16))
    words = flat.view(np.uint32)
    out = np.empty((in_features, out_features), dtype=np.float16)
    if K == 2:
        i0s, i1s, shifts = _K2
        js = np.array([2 * (7 - j) for j in range(8)], dtype=np.uint64)
    else:
        i0s, i2s, s2s = _K3
        sh = np.array([9, 6, 3, 0], dtype=np.uint64)
    total = tk * tn
    for start in range(0, total, tile_chunk):
        end = min(start + tile_chunk, total)
        w = words[start:end]
        if K == 2:
            merged = (w[:, i0s].astype(np.uint64) << 32) | w[:, i1s].astype(np.uint64)
            v = (merged >> shifts) & np.uint64(M32)
            states = (v[:, :, None] >> js) & np.uint64(0xFFFF)
        else:
            merged = (w[:, i0s].astype(np.uint64) << 32) | w[:, i2s].astype(np.uint64)
            w7 = (merged >> s2s) & np.uint64(M32)
            w3 = (merged >> (s2s + np.uint64(12))) & np.uint64(M32)
            lo = (w3[:, :, None] >> sh) & np.uint64(0xFFFF)
            hi = (w7[:, :, None] >> sh) & np.uint64(0xFFFF)
            states = np.concatenate([lo, hi], axis=2)
        vals = _LUT[states.astype(np.uint16).reshape(end - start, 256)]
        tiles = np.zeros((end - start, 256), dtype=np.float16)
        tiles[:, _POS] = vals
        t_idx = np.arange(start, end)
        rows = (t_idx // tn)[:, None] * 16 + np.arange(16)[None, :]
        cols = (t_idx % tn)[:, None] * 16 + np.arange(16)[None, :]
        out[rows[:, :, None], cols[:, None, :]] = tiles.reshape(end - start, 16, 16)
    return out


def _hadamard128() -> np.ndarray:
    pop = np.array([bin(v).count("1") for v in range(128)], dtype=np.int32)
    inter = np.bitwise_and(np.arange(128)[:, None], np.arange(128)[None, :])
    return np.where(pop[inter] % 2 == 0, 1.0, -1.0).astype(np.float32)


_H128 = _hadamard128()


def fold_effective(bare: np.ndarray, rin: np.ndarray, rout: np.ndarray) -> np.ndarray:
    """Bare (in, out) weight + per-channel scales -> effective (out, in) fp32 weight.

    y = f16(H128(x * rin) * RS) @ bare, then f16(H128(y) * RS * rout)
    equals x @ W_eff^T with W_eff = RS^2 * diag(rout) @ H_out @ bare^T @ H_in @ diag(rin).
    """
    m = np.asarray(bare, dtype=np.float32).T
    nb_o = m.shape[0] // 128
    m = (np.matmul(_H128[None, :, :], m.reshape(nb_o, 128, -1))).reshape(m.shape)
    nb_i = m.shape[1] // 128
    m = np.matmul(m.reshape(-1, nb_i, 128), _H128[None, :, :]).reshape(m.shape)
    m *= (rout.astype(np.float32)[:, None] * rin.astype(np.float32)[None, :])
    m *= np.float32(RS * RS)
    return m
