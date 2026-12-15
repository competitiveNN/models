"""Block-diagonal Walsh-Hadamard transform for Intel XPU.

Precomputes the normalized Sylvester Hadamard matrix H (size = block, block)
with H @ H.T = I, then applies it per 128-element block via batched matmul.

EXL3 uses block-diagonal Hadamard over 128-element blocks on both the input
(x * suh) and the output of the GEMM.
"""

from __future__ import annotations

import torch

_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _sylvester(n: int) -> torch.Tensor:
    """Sylvester construction of the n×n Hadamard matrix (n must be a power of 2)."""
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def hadamard_matrix(block: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return the normalized block×block Hadamard matrix (cached per block/device/dtype)."""
    key = (block, str(device), dtype)
    if key not in _HAD_CACHE:
        H = _sylvester(block).to(dtype=torch.float32)
        H = H / (block ** 0.5)
        _HAD_CACHE[key] = H.to(device=device, dtype=dtype)
    return _HAD_CACHE[key]


def hadamard_transform(x: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Apply block-diagonal normalized Hadamard transform to the last dim of x.

    x: (..., K) where K is a multiple of ``block``.
    Returns same shape as x.
    """
    *lead, K = x.shape
    assert K % block == 0, f"hadamard_transform: last dim {K} not a multiple of {block}"
    H = hadamard_matrix(block, x.device, x.dtype)
    xb = x.view(*lead, K // block, block)          # (..., num_blocks, block)
    zb = torch.matmul(xb, H)                        # (..., num_blocks, block)
    return zb.view(*lead, K)
