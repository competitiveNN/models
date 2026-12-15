"""Fused EXL3 trellis dequant-GEMM for Intel XPU (Triton 3.8).

out = z @ Q(trellis)  where z is the already-Hadamard-transformed activation.

One program owns BM rows x one 16-col output tile, loops over K tile-rows,
decodes each [16,16] trellis tile and dots with the activation block.

Adapted from scratch-exl3/exl3_kernel.py (validated bit-exact on B580).
"""

import time

import torch
import triton
import triton.language as tl

from xpu_exl3 import profiling as _profiling

MUL1_MULT = tl.constexpr(0x83DCD12D)
K_INV = tl.constexpr(0.00676727294921875)
K_BIAS = tl.constexpr(-10.3828125)
TILE = 16


@triton.jit
def mul1_decode(c):
    x = c.to(tl.uint32) * MUL1_MULT
    bsum = ((x & 0xFF) + ((x >> 8) & 0xFF)
            + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF))
    h = (1024 + bsum).to(tl.float32)
    return (h * K_INV + K_BIAS).to(tl.float16)


@triton.jit
def decode_tile(w, w1):
    """w=W[g], w1=W[(g-1)%32], g=[32]. Returns W[16,16] fp16 in (r,c) order."""
    s = (w1 << 12) | (w >> 20)
    v0 = mul1_decode((s >> 8) & 0xFFFF)
    v1 = mul1_decode((s >> 4) & 0xFFFF)
    v2 = mul1_decode(s & 0xFFFF)
    v3 = mul1_decode((w >> 16) & 0xFFFF)
    v4 = mul1_decode((w >> 12) & 0xFFFF)
    v5 = mul1_decode((w >> 8) & 0xFFFF)
    v6 = mul1_decode((w >> 4) & 0xFFFF)
    v7 = mul1_decode(w & 0xFFFF)

    p01 = tl.join(v0, v1)
    p23 = tl.join(v2, v3)
    p45 = tl.join(v4, v5)
    p67 = tl.join(v6, v7)
    q0 = tl.join(p01, p23)
    q1 = tl.join(p45, p67)
    r0 = tl.join(q0, q1)    # [g, k0, k1, k2]

    t = tl.reshape(r0, [2, 2, 2, 2, 2, 2, 2, 2], can_reorder=False)
    t = tl.permute(t, (6, 3, 4, 5, 7, 0, 1, 2))
    W = tl.reshape(t, [16, 16], can_reorder=False)
    return W


@triton.jit
def exl3_gemm_kernel(
    x_ptr,        # z [M, K] fp16
    trellis_ptr,  # [TK, TN, 64] int16
    out_ptr,      # [M, N] fp16
    M, K,
    stride_xm, stride_xk,
    stride_ta2, stride_tb2,   # trellis u32 strides (TN*32, 32)
    stride_om, stride_on,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)   # output tile col (0..TN-1)
    rm = pid_m * BM + tl.arange(0, BM)          # [BM]
    r16 = tl.arange(0, 16)
    acc = tl.zeros([BM, 16], dtype=tl.float32)
    TK = K // 16
    u32p = trellis_ptr.to(tl.pointer_type(tl.uint32))
    g = tl.arange(0, 32)
    a_idx = (g + 31) % 32

    for a in range(TK):
        xoffs = rm[:, None] * stride_xm + (a * 16 + r16)[None, :] * stride_xk
        xmask = rm[:, None] < M
        zblock = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)  # [BM,16]

        base = u32p + a * stride_ta2 + pid_b * stride_tb2
        w = tl.load(base + g)
        w1 = tl.load(base + a_idx)
        W = decode_tile(w, w1)                 # [16,16] fp16

        acc = tl.dot(zblock, W, acc=acc)

    c16 = pid_b * 16 + r16
    ooffs = rm[:, None] * stride_om + c16[None, :] * stride_on
    omask = rm[:, None] < M
    tl.store(out_ptr + ooffs, acc.to(tl.float16), mask=omask)


def exl3_gemm(z: torch.Tensor, trellis: torch.Tensor) -> torch.Tensor:
    """z [M,K] fp16 transformed activations; trellis [TK,TN,64] int16.
    Returns [M, TN*16] fp16.
    """
    assert z.dtype == torch.float16
    M, K = z.shape
    TK, TN, P = trellis.shape
    bits = P // 16
    if bits != 4:
        raise NotImplementedError(
            f"xpu_exl3 kernel: only 4-bit (P=64) supported, got P={P} (bits={bits})"
        )
    assert K == TK * 16
    N = TN * 16
    out = torch.empty((M, N), dtype=torch.float16, device=z.device)
    BM = 16
    grid = (triton.cdiv(M, BM), TN)
    if _profiling.enabled:
        _t0 = time.perf_counter()
    exl3_gemm_kernel[grid](
        z, trellis, out, M, K,
        z.stride(0), z.stride(1),
        trellis.stride(0) // 2, trellis.stride(1) // 2,
        out.stride(0), out.stride(1),
        BM=BM,
    )
    if _profiling.enabled:
        _profiling.note_gemm_host((time.perf_counter() - _t0) * 1e3)
    return out
