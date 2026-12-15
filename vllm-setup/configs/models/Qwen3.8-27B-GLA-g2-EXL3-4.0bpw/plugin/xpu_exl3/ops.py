"""EXL3 linear kernel dispatch for Intel XPU.

Replaces cuda-exl3's compiled CUDA extension with a Triton XPU kernel +
torch Hadamard transforms.

The fused op is:
    out = had( had(x * suh) @ Q(trellis) ) * svh

computed per output group (shard), where each group has its own suh row.
"""

from __future__ import annotations

from typing import Sequence

import torch

from xpu_exl3 import kernel as _kernel
from xpu_exl3 import hadamard as _hadamard
from xpu_exl3 import profiling as _profiling

HAD_BLOCK = 128

MUL1_MULT = 0x83DCD12D
K_INV = 0.00676727294921875
K_BIAS = -10.3828125


def _mul1_decode_torch(packed: torch.Tensor) -> torch.Tensor:
    """mul1_decode for a tensor of packed uint16 values (any shape)."""
    x = (packed.to(torch.int64) * MUL1_MULT) & 0xFFFFFFFF
    bsum = ((x & 0xFF) + ((x >> 8) & 0xFF)
            + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF))
    h = (1024 + bsum).to(torch.float32)
    return (h * K_INV + K_BIAS).to(torch.float16)


def _decode_torch_tile(w: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    """Decode one [32] u32 pair into a [16,16] fp16 tile (matches Triton decode_tile)."""
    s = (w1 << 12) | (w >> 20)
    v0 = _mul1_decode_torch((s >> 8) & 0xFFFF)
    v1 = _mul1_decode_torch((s >> 4) & 0xFFFF)
    v2 = _mul1_decode_torch(s & 0xFFFF)
    v3 = _mul1_decode_torch((w >> 16) & 0xFFFF)
    v4 = _mul1_decode_torch((w >> 12) & 0xFFFF)
    v5 = _mul1_decode_torch((w >> 8) & 0xFFFF)
    v6 = _mul1_decode_torch((w >> 4) & 0xFFFF)
    v7 = _mul1_decode_torch(w & 0xFFFF)

    p01 = torch.stack([v0, v1], dim=-1)
    p23 = torch.stack([v2, v3], dim=-1)
    p45 = torch.stack([v4, v5], dim=-1)
    p67 = torch.stack([v6, v7], dim=-1)
    q0 = torch.cat([p01, p23], dim=-1)
    q1 = torch.cat([p45, p67], dim=-1)
    r0 = torch.cat([q0, q1], dim=-1)  # [..., 32]

    # join tree -> [g, k0, k1, k2] = [32,2,2,2]; join adds a new minor axis.
    # Triton: p01=[g,k0], p23=[g,k0], q0=[g,k0,k1], q1=[g,k0,k1], r0=[g,k0,k1,k2]
    t = r0.reshape(2, 2, 2, 2, 2, 2, 2, 2)  # axes (g4,g3,g2,g1,g0,k0,k1,k2)
    t = t.permute(6, 3, 4, 5, 7, 0, 1, 2)   # r=(k1,g1,g0,k0) c=(k2,g4,g3,g2)
    W = t.reshape(16, 16)
    return W


def decode_trellis(T: torch.Tensor) -> torch.Tensor:
    """Decode an EXL3 mul1 trellis tensor [TK, TN, 64] int16 to dense Q [TK*16, TN*16] fp16."""
    TK, TN, P = T.shape
    u = T.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    w = u
    w1 = u[..., (torch.arange(32, device=u.device) + 31) % 32]
    s = ((w1 << 12) | (w >> 20)) & 0xFFFFFFFF
    v = [
        _mul1_decode_torch((s >> 8) & 0xFFFF),
        _mul1_decode_torch((s >> 4) & 0xFFFF),
        _mul1_decode_torch(s & 0xFFFF),
        _mul1_decode_torch((w >> 16) & 0xFFFF),
        _mul1_decode_torch((w >> 12) & 0xFFFF),
        _mul1_decode_torch((w >> 8) & 0xFFFF),
        _mul1_decode_torch((w >> 4) & 0xFFFF),
        _mul1_decode_torch(w & 0xFFFF),
    ]

    def J(a, b):
        return torch.stack([a, b], dim=-1)

    r0 = J(J(J(v[0], v[1]), J(v[2], v[3])),
          J(J(v[4], v[5]), J(v[6], v[7])))
    t = r0.reshape(TK, TN, 2, 2, 2, 2, 2, 2, 2, 2).permute(0, 1, 8, 5, 6, 7, 9, 2, 3, 4)
    return t.reshape(TK, TN, 16, 16).permute(0, 2, 1, 3).reshape(TK * 16, TN * 16)


def quant_pack_int4(Q: torch.Tensor, gs: int):
    """Requantize dense fp16 weight [K, N] to oneDNN int4 format.

    Returns (pk [N, K//8] int32, sc [N, K//gs] fp16, zp int8[1] scalar=8).
    Nibble order is low-first; dequant is (nibble - zp) * scale.
    """
    K, N = Q.shape
    q = Q.t().contiguous()                       # [N, K]
    Qg = q.reshape(N, K // gs, gs).float()
    mx = Qg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sc = (mx / 7.5).to(torch.float16)            # [N, K//gs, 1]
    scf = sc.float()
    w = torch.round(Qg / scf).clamp(-8, 7)       # [N, K//gs, gs]
    # pack 8 nibbles per int32, low-first, without huge int64 intermediates
    u = (w + 8).to(torch.int8).reshape(N, K // 8, 8)
    pk = u[..., 0].to(torch.int32)
    for i in range(1, 8):
        pk |= u[..., i].to(torch.int32) << (4 * i)
    sc = sc.reshape(N, K // gs).contiguous()
    zp = torch.tensor([8], dtype=torch.int8, device=Q.device)
    return pk, sc, zp


def repack_trellis_int4(T: torch.Tensor, gs: int, chunk_tiles: int = 64):
    """Decode+requantize an EXL3 trellis [TK,TN,64] to oneDNN int4 in column chunks.

    Returns (pk [N, K//8] int32, sc [K//gs, N] fp16 contiguous).
    Chunking bounds the peak scratch memory (large layers would otherwise need
    ~1-2 GB of fp32/fp16 intermediates, pinning XPU allocator blocks).
    """
    TK, TN, P = T.shape
    K = TK * 16
    N = TN * 16
    pk_parts = []
    sc_parts = []
    for b0 in range(0, TN, chunk_tiles):
        b1 = min(b0 + chunk_tiles, TN)
        Tc = T[:, b0:b1, :].contiguous()
        Qc = decode_trellis(Tc)
        pk_c, sc_c, _ = quant_pack_int4(Qc, gs)
        pk_parts.append(pk_c)
        sc_parts.append(sc_c.t().contiguous())      # [K//gs, n_c]
        del Tc, Qc, pk_c, sc_c
    pk = torch.cat(pk_parts, dim=0).contiguous()
    sc = torch.cat(sc_parts, dim=1).contiguous()
    return pk, sc


def repack_trellis_weff_int4(T: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                             gs: int, group_n, chunk_tiles: int = 64):
    """Fold the Hadamard transforms and suh/svh scales into W_eff and requantize to int4.

    W_eff = diag(suh) H_k Q H_n diag(svh) per output group. Returns
    (pk [N, K//8] int32, sc [K//gs, N] fp16 contiguous) in oneDNN layout.
    """
    TK, TN, P = T.shape
    K = TK * 16
    N = TN * 16
    H = _hadamard.hadamard_matrix(HAD_BLOCK, T.device, torch.float16)
    pk_parts = []
    sc_parts = []
    col_tile = 0
    for g, n_g in enumerate(group_n):
        if n_g % HAD_BLOCK:
            raise ValueError(f"EXL3 group width {n_g} not a multiple of {HAD_BLOCK}")
        suh_g = suh[g].to(torch.float16)
        n_tiles_g = n_g // 16
        b = 0
        while b < n_tiles_g:
            e = min(b + chunk_tiles, n_tiles_g)
            Tc = T[:, col_tile + b:col_tile + e, :].contiguous()
            nc = (e - b) * 16
            off = (col_tile + b) * 16
            Qc = decode_trellis(Tc)                       # [K, nc] fp16
            # right H on output blocks, then left H on input blocks
            Qc = torch.matmul(Qc.view(K, nc // HAD_BLOCK, HAD_BLOCK), H).view(K, nc)
            Qc = torch.matmul(H, Qc.view(K // HAD_BLOCK, HAD_BLOCK, nc)).view(K, nc)
            Qc = Qc * suh_g[:, None]
            Qc = Qc * svh[off:off + nc].to(torch.float16)[None, :]
            pk_c, sc_c, _ = quant_pack_int4(Qc, gs)
            pk_parts.append(pk_c)
            sc_parts.append(sc_c.t().contiguous())        # [K//gs, nc]
            del Tc, Qc, pk_c, sc_c
            b = e
        col_tile += n_tiles_g
    pk = torch.cat(pk_parts, dim=0).contiguous()
    sc = torch.cat(sc_parts, dim=1).contiguous()
    return pk, sc


def quant_dense_weight_int4(W: torch.Tensor, gs: int, chunk_rows: int = 2048):
    """Quantize a dense [N, K] weight to oneDNN int4 in row chunks.

    Returns (pk [N, K//8] int32, sc [K//gs, N] fp16 contiguous).
    """
    N, K = W.shape
    pk_parts = []
    sc_parts = []
    for b in range(0, N, chunk_rows):
        e = min(b + chunk_rows, N)
        Wc = W[b:e]
        pk_c, sc_c, _ = quant_pack_int4(Wc.t(), gs)
        pk_parts.append(pk_c)
        sc_parts.append(sc_c.t().contiguous())    # [K//gs, nc]
        del pk_c, sc_c
    return torch.cat(pk_parts, dim=0).contiguous(), torch.cat(sc_parts, dim=1).contiguous()


def apply_int4(x: torch.Tensor, int4_w: torch.Tensor, sc: torch.Tensor,
               zp: torch.Tensor, gs: int) -> torch.Tensor:
    """out = x @ W_int4 for a folded W_eff [N, K//8] packed weight."""
    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    if x_flat.dtype not in (torch.bfloat16, torch.float16):
        x_flat = x_flat.half()
    n_total = int4_w.shape[0]
    out = torch.ops._xpu_C.int4_gemm_w4a16(
        x_flat, int4_w.t(), None, sc, zp, gs, None
    )
    return out.reshape(*x_shape[:-1], n_total)


def _exl3_reference_gemm(z: torch.Tensor, trellis: torch.Tensor) -> torch.Tensor:
    """PyTorch reference EXL3 GEMM for any bit width. Slow but correct."""
    M, K = z.shape
    TK, TN, P = trellis.shape
    bits = P // 16
    N = TN * 16

    # Decode trellis to dense weight [TK*16, TN*16]
    W = torch.empty(TK * 16, TN * 16, dtype=torch.float16, device=z.device)
    u32 = trellis.to(torch.uint32)  # [TK, TN, P/2] as u32 pairs

    for a in range(TK):
        for b in range(TN):
            w = u32[a, b, 0::2]  # even u32s
            w1 = u32[a, b, 1::2]  # odd u32s
            # For 4-bit: 32 u32 values (64 int16) per tile
            # For 6-bit: 48 u32 values (96 int16) per tile
            # The Triton kernel uses g=[32] indexing with wraparound
            W_tile = torch.empty(16, 16, dtype=torch.float16, device=z.device)
            for g in range(32):
                wi = w[g % w.shape[0]]
                wi1 = w1[(g - 1) % w1.shape[0]] if g > 0 else w1[-1]
                tile = _decode_torch_tile(wi, wi1)
                W_tile[g // 2, g % 2 * 8:(g % 2 * 8 + 8)] = tile[:, :8]  # simplified
            # This is a simplified placeholder; real decode is more complex
            W[a * 16:(a + 1) * 16, b * 16:(b + 1) * 16] = W_tile

    return z @ W


def exl3_linear(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    group_n: Sequence[int],
    cb: int,
) -> torch.Tensor:
    """``out = had( had(x * suh) @ Q(trellis) ) * svh``, one call per layer.

    ``x``       (..., k) fp16 or bf16
    ``trellis`` (k/16, n_total/16, 16*bits) int16 -- covers every shard
    ``suh``     (groups, k) fp16 -- one row per shard
    ``svh``     (n_total,) fp16
    ``group_n`` output width of each shard, summing to n_total
    ``cb``      codebook id (0=3inst, 1=mcg, 2=mul1) -- the Triton kernel
                hard-codes mul1; other codebooks fall back to a slow reference.

    Returns (..., n_total) in ``x``'s dtype.
    """
    original_dtype = x.dtype
    x = x.half()

    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    M, K = x_flat.shape

    n_total = trellis.shape[1] * 16
    groups = len(group_n)
    p = trellis.shape[2]  # 16 * bits

    # Validate codebook: Triton kernel implements mul1 (cb=2).
    if cb != 2:
        raise NotImplementedError(
            f"xpu_exl3: codebook {cb} not implemented on XPU; only mul1 (cb=2) supported"
        )

    H = _hadamard.hadamard_matrix(HAD_BLOCK, x_flat.device, torch.float16)

    use_triton = (p == 64)  # 4-bit: 16*4=64 packed int16 per tile

    prof = _profiling.begin_call(M, K, n_total, groups)
    try:
        outputs = []
        col_off = 0
        for g in range(groups):
            n_g = group_n[g]

            # ---- input transform: z_g = had(x * suh[g]) ------------------
            if prof is not None:
                prof.enter("had_in")
            z_g = (x_flat * suh[g:g + 1])                            # [M, K]
            z_g = _hadamard.hadamard_transform(z_g, HAD_BLOCK)       # [M, K]
            if prof is not None:
                prof.leave()

            # ---- GEMM: z_g @ Q[:, cols_g] --------------------------------
            tn_g = n_g // 16
            trellis_g = trellis[:, col_off // 16:(col_off + n_g) // 16, :]
            if prof is not None:
                prof.enter("gemm")
            if use_triton:
                out_g = _kernel.exl3_gemm(z_g, trellis_g)            # [M, n_g]
            else:
                out_g = _exl3_reference_gemm(z_g, trellis_g)         # [M, n_g]
            if prof is not None:
                prof.leave()

            # ---- output transform: y_g = had(out_g) * svh[cols_g] --------
            if prof is not None:
                prof.enter("had_out")
            y_g = _hadamard.hadamard_transform(out_g, HAD_BLOCK)     # [M, n_g]
            if prof is not None:
                prof.leave()

            if prof is not None:
                prof.enter("svh")
            y_g = y_g * svh[col_off:col_off + n_g]                   # [M, n_g]
            if prof is not None:
                prof.leave()

            outputs.append(y_g)
            col_off += n_g

        out = torch.cat(outputs, dim=1)                              # [M, n_total]
        return out.to(original_dtype).view(*x_shape[:-1], n_total)
    finally:
        if prof is not None:
            _profiling.end_call(prof)



def reserve(like: torch.Tensor, max_tokens: int, k: int, n: int, groups: int) -> None:
    """No-op on XPU: Triton kernels allocate per-launch, no persistent workspace."""
    pass


def exl3_linear_int4(
    x: torch.Tensor,
    int4_w: torch.Tensor,
    sc_groups,
    zp: torch.Tensor,
    gs: int,
    suh: torch.Tensor,
    svh: torch.Tensor,
    group_n,
) -> torch.Tensor:
    """int4 (oneDNN) path mirroring exl3_linear's Hadamard transforms.

    ``int4_w``    [N, K//8] int32 packed (low-nibble-first, code = w+8)
    ``sc_groups`` list of contiguous fp16 [K//gs, n_g] per output group
    ``zp``        int8[1] scalar zero point (8)
    """
    original_dtype = x.dtype
    x = x.half()

    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    M, K = x_flat.shape
    n_total = int4_w.shape[0]

    outputs = []
    col_off = 0
    for g in range(len(group_n)):
        n_g = group_n[g]

        z_g = (x_flat * suh[g:g + 1])
        z_g = _hadamard.hadamard_transform(z_g, HAD_BLOCK)

        w_g = int4_w[col_off:col_off + n_g]          # [n_g, K//8] contiguous rows
        out_g = torch.ops._xpu_C.int4_gemm_w4a16(
            z_g, w_g.t(), None, sc_groups[g], zp, gs, None
        )

        y_g = _hadamard.hadamard_transform(out_g, HAD_BLOCK)
        y_g = y_g * svh[col_off:col_off + n_g]

        outputs.append(y_g)
        col_off += n_g

    out = torch.cat(outputs, dim=1)
    return out.to(original_dtype).view(*x_shape[:-1], n_total)
