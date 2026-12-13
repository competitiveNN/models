"""Block-diagonal Sylvester-Hadamard transform (128-block) for Kintsugi-27B on XPU.

Kintsugi Escha W2 uses a 128-point Sylvester-Hadamard transform on both input
and output of coded projections. Precomputes H (128x128, normalized) and applies
per block via batched matmul.
"""

from __future__ import annotations

import torch

_HAD_CACHE: dict[int, torch.Tensor] = {}


def _sylvester(n: int) -> torch.Tensor:
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def hadamard_matrix(block: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if block not in _HAD_CACHE:
        H = _sylvester(block).to(dtype=torch.float32)
        H = H / (block ** 0.5)
        _HAD_CACHE[block] = H
    return _HAD_CACHE[block].to(device=device, dtype=dtype)


def hadamard_transform(x: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Apply block-diagonal normalized Hadamard transform to last dim of x."""
    *lead, K = x.shape
    assert K % block == 0, f"hadamard_transform: last dim {K} not a multiple of {block}"
    H = hadamard_matrix(block, x.device, x.dtype)
    xb = x.view(*lead, K // block, block)
    zb = torch.matmul(xb, H)
    return zb.view(*lead, K)
