"""Kintsugi Escha W2 linear kernel dispatch for Intel XPU.

Replaces the CPU/GPU dequant path with a Triton XPU kernel + torch Hadamard.

Fused op per output group:
    out = had( had(x * rin) @ W_bare(trellis) ) * rout * RS^2
"""

from __future__ import annotations

from typing import Sequence

import torch

from kintsugi_xpu import kernel as _kernel
from kintsugi_xpu import hadamard as _hadamard

HAD_BLOCK = 128
RS = 0.088388347648  # 1/sqrt(128)


def kintsugi_linear(
    x: torch.Tensor,
    trellis: torch.Tensor,
    rin: torch.Tensor,
    rout: torch.Tensor,
    group_n: Sequence[int],
    K: int,
) -> torch.Tensor:
    """out = had( had(x * rin) @ W_bare(trellis) ) * rout * RS^2, one call per layer.

    x        (..., k) fp16 or bf16
    trellis  (k/16, n_total/16, 16*K) int16 packed Escha W2 tiles
    rin      (groups, k) fp16 -- one row per shard
    rout     (n_total,) fp16 -- one value per output feature
    group_n  output width of each shard, summing to n_total
    K        Escha W2 K value (2 or 3)

    Returns (..., n_total) in x's dtype.
    """
    original_dtype = x.dtype
    x = x.half()

    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    M, K_in = x_flat.shape

    n_total = trellis.shape[1] * 16
    groups = len(group_n)

    H = _hadamard.hadamard_matrix(HAD_BLOCK, x_flat.device, torch.float16)

    outputs = []
    col_off = 0
    for g in range(groups):
        n_g = group_n[g]

        # ---- input transform: z_g = had(x * rin[g]) * RS ----
        z_g = (x_flat * rin[g:g + 1])  # [M, K]
        z_g = _hadamard.hadamard_transform(z_g, HAD_BLOCK)  # [M, K]
        z_g = z_g * RS

        # ---- GEMM: z_g @ W_bare[:, cols_g] ----
        tn_g = n_g // 16
        trellis_g = trellis[:, col_off // 16:(col_off + n_g) // 16, :]
        out_g = _kernel.kintsugi_gemm(z_g, trellis_g, K_type=K)  # [M, n_g]

        # ---- output transform: y_g = had(out_g) * RS * rout[cols_g] ----
        y_g = _hadamard.hadamard_transform(out_g, HAD_BLOCK)  # [M, n_g]
        y_g = y_g * (RS * rout[col_off:col_off + n_g])  # [M, n_g]

        outputs.append(y_g)
        col_off += n_g

    out = torch.cat(outputs, dim=1)  # [M, n_total]
    return out.to(original_dtype).view(*x_shape[:-1], n_total)
