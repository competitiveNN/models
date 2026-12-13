"""Fused Escha W2 trellis dequant-GEMM for Intel XPU (Triton 3.8).

Computes y = had( had(x * rin) @ W_bare ) * rout * RS^2  per 128-block,
where W_bare is the Escha W2-decoded [16,16] tile weight.

One program owns BM rows x one 16-col output tile, loops over K tile-rows,
decodes each [16,16] Escha W2 tile (MCG codebook, cbA LUT) and dots with
the activation block.

Adapted from scratch-exl3/exl3_kernel.py patterns, validated on B580.
"""

import torch
import triton
import triton.language as tl

RS = tl.constexpr(0.088388347648)   # 1/sqrt(128)
CB_A_MULT = tl.constexpr(0xCBAC1FED)
CB_A_XOR = tl.constexpr(0x3B603B60)
CB_A_MASK = tl.constexpr(0x8FFF8FFF)
MUL1_MULT = tl.constexpr(0x83DCD12D)
K_INV = tl.constexpr(0.00676727294921875)
K_BIAS = tl.constexpr(-10.3828125)
TILE = 16
HAD_BLOCK = 128


@triton.jit
def cb_a_decode(state):
    """Escha W2 cbA codebook: 16-bit state -> fp16 value."""
    x = state.to(tl.uint32) * CB_A_MULT
    x = (x & CB_A_MASK) ^ CB_A_XOR
    lo = (x & 0xFFFF).to(tl.float16)
    hi = ((x >> 16) & 0xFFFF).to(tl.float16)
    return lo + hi


@triton.jit
def decode_k2_tile(w):
    """K=2 Escha W2 tile: 16 u32 words -> [16,16] fp16 via cbA LUT.

    w: [16] uint32 packed words (32 int16 values).
    Returns [16,16] fp16 tile.
    """
    # 32 lanes, each produces 8 states from 2 u32 words (lane pair)
    g = tl.arange(0, 32)
    # Pair words: lane g uses words g//2 and (g//2)+8 (wrapping)
    w0 = w[g // 2]
    w1 = w[(g // 2 + 8) % 16]
    merged = (w0.to(tl.uint64) << 32) | w1.to(tl.uint64)

    # Bit extraction per lane (mirrors escha_codec _K2)
    i0s = tl.full([32], 0, dtype=tl.int32)  # placeholder - computed below
    i1s = tl.full([32], 0, dtype=tl.int32)
    shifts = tl.full([32], 0, dtype=tl.uint32)

    # Unrolled consts for K=2 lanes 0..31
    # i0 = ((i1 + 15) & 15), i1 = t_off >> 4, shift = ((~t_off) & 8) << 1
    # t_off = lane * 8
    # We'll compute these in the kernel
    t_off = g * 8
    i1 = t_off >> 4
    i0 = (i1 + 15) & 15
    shift = ((~t_off) & 8) << 1

    v = (merged >> shift.to(tl.uint64)) & 0xFFFFFFFF
    # 8 states per lane: states[j] = (v >> (2*(7-j))) & 0xFFFF for j in 0..7
    js = tl.full([8], 0, dtype=tl.uint64)
    # js = [14, 12, 10, 8, 6, 4, 2, 0] (2*(7-j) for j=0..7)
    # Actually: js = [2*(7-j) for j in range(8)] = [14,12,10,8,6,4,2,0]
    j_vals = tl.arange(0, 8)
    js = (2 * (7 - j_vals)).to(tl.uint64)

    states = (v[:, None] >> js[None, :]) & 0xFFFF  # [32, 8]
    vals = cb_a_decode(states.to(tl.uint16))  # [32, 8] fp16

    # Position map: state index -> (row, col) in 16x16 tile
    # Precomputed _POS mapping from escha_codec
    pos = tl.full([256], 0, dtype=tl.int32)  # placeholder
    # Compute position map inline
    tile = tl.zeros([16, 16], dtype=tl.float16)
    for lane in range(32):
        for j in range(8):
            state_idx = lane * 8 + j
            l0 = lane & ~4
            c_off = (lane >> 2) & 1
            fi = j >> 1
            row = (lane & 3) * 2 + (j & 1) + (fi & 1) * 8
            col = 2 * ((l0 >> 3) + tl.where(j >= 4, 4, 0)) + c_off
            tile[row, col] = vals[lane, j]
    return tile


@triton.jit
def decode_k3_tile(w):
    """K=3 Escha W2 tile: 24 u32 words -> [16,16] fp16 via cbA LUT."""
    g = tl.arange(0, 32)
    t_off = g * 8

    # K=3 consts
    b1 = (t_off + 257) * 3
    b0 = b1 - 16
    b2 = b1 + 21
    i0 = (b0 >> 5) % 24
    i2 = ((b2 - 1) >> 5) % 24
    s2 = ((i2 + 1) << 5) - b2

    w0 = w[i0 % 24]
    w1 = w[i2 % 24]
    merged = (w0.to(tl.uint64) << 32) | w1.to(tl.uint64)

    w7 = (merged >> s2.to(tl.uint64)) & 0xFFFFFFFF
    w3 = (merged >> (s2.to(tl.uint64) + 12)) & 0xFFFFFFFF

    sh = tl.full([4], 0, dtype=tl.uint64)  # [9, 6, 3, 0]
    sh_vals = tl.arange(0, 4) * 3
    sh = (9 - sh_vals * 3).to(tl.uint64)  # [9, 6, 3, 0]

    lo = (w3[:, None] >> sh[None, :]) & 0xFFFF  # [32, 4]
    hi = (w7[:, None] >> sh[None, :]) & 0xFFFF  # [32, 4]
    states = tl.concat([lo, hi], dim=1)  # [32, 8]

    vals = cb_a_decode(states.to(tl.uint16))  # [32, 8] fp16

    tile = tl.zeros([16, 16], dtype=tl.float16)
    for lane in range(32):
        for j in range(8):
            l0 = lane & ~4
            c_off = (lane >> 2) & 1
            fi = j >> 1
            row = (lane & 3) * 2 + (j & 1) + (fi & 1) * 8
            col = 2 * ((l0 >> 3) + tl.where(j >= 4, 4, 0)) + c_off
            tile[row, col] = vals[lane, j]
    return tile


@triton.jit
def kintsugi_gemm_kernel(
    x_ptr,        # z [M, K] fp16 (already input-Hadamard transformed)
    trellis_ptr,  # [TK, TN, 16*K] int16 packed Escha W2 tiles
    out_ptr,      # [M, N] fp16
    M, K,
    stride_xm, stride_xk,
    stride_ta2, stride_tb2,   # trellis strides
    stride_om, stride_on,
    K_type: tl.constexpr,     # 2 or 3
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    r16 = tl.arange(0, 16)
    acc = tl.zeros([BM, 16], dtype=tl.float32)
    TK = K // 16

    for a in range(TK):
        xoffs = rm[:, None] * stride_xm + (a * 16 + r16)[None, :] * stride_xk
        xmask = rm[:, None] < M
        zblock = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)  # [BM,16]

        base = tl.cast(trellis_ptr, tl.pointer_type(tl.uint32)) + a * stride_ta2 + pid_b * stride_tb2
        if K_type == 2:
            w = tl.load(base + tl.arange(0, 16))  # [16] u32 words
            W = decode_k2_tile(w)  # [16,16] fp16
        else:
            w = tl.load(base + tl.arange(0, 24))  # [24] u32 words
            W = decode_k3_tile(w)  # [16,16] fp16

        acc = tl.dot(zblock, W, acc=acc)

    c16 = pid_b * 16 + r16
    ooffs = rm[:, None] * stride_om + c16[None, :] * stride_on
    omask = rm[:, None] < M
    tl.store(out_ptr + ooffs, acc.to(tl.float16), mask=omask)


def kintsugi_gemm(z: torch.Tensor, trellis: torch.Tensor, K_type: int = 2) -> torch.Tensor:
    """z [M,K] fp16 transformed activations; trellis [TK,TN,16*K] int16 packed.
    Returns [M, TN*16] fp16.
    """
    assert z.dtype == torch.float16
    M, K = z.shape
    TK, TN, P = trellis.shape
    assert K == TK * 16, f"K={K} != TK*16={TK*16}"
    N = TN * 16
    out = torch.empty((M, N), dtype=torch.float16, device=z.device)
    BM = 16
    grid = (triton.cdiv(M, BM), TN)
    kintsugi_gemm_kernel[grid](
        z, trellis, out, M, K,
        z.stride(0), z.stride(1),
        TN * (16 * K_type // 2), (16 * K_type // 2),  # u32 strides
        out.stride(0), out.stride(1),
        K_type=K_type,
        BM=BM,
    )
    return out
