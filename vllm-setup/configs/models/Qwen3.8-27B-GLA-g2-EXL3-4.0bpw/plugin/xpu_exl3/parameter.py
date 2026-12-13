"""Parameter classes for EXL3 weights on Intel XPU.

Most EXL3 tensors map cleanly onto vLLM's stock parameter classes:

* ``trellis`` -> :class:`PackedvLLMParameter` with ``packed_dim=1,
  packed_factor=16``. Its shape is ``(in/16, out/16, 16*bits)``.
* ``svh`` -> :class:`ChannelQuantScaleParameter` (one value per output feature).
* ``suh`` -> :class:`Exl3SuhParameter` (one row per output shard).
"""

from __future__ import annotations

import torch

from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
)

__all__ = ["Exl3SuhParameter"]


class Exl3SuhParameter(PerTensorScaleParameter):
    """Per-shard input scales, shape ``(num_shards, in_features_per_partition)``."""

    def _load_into_shard_id(self, loaded_weight: torch.Tensor, shard_id, **kwargs) -> None:
        row = self.data[self._shard_id_as_int(shard_id)]
        assert row.shape == loaded_weight.shape, (
            f"suh shard {shard_id}: expected {tuple(row.shape)}, "
            f"got {tuple(loaded_weight.shape)}"
        )
        row.copy_(loaded_weight)

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        assert self.data.shape[0] == 1
        self.data[0].copy_(loaded_weight)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        assert self.data.shape[0] == 1, "row-parallel EXL3 layers are never fused"
        shard_size = self.data.shape[1]
        start = self.tp_rank * shard_size
        avail = max(0, min(shard_size, loaded_weight.shape[0] - start))
        if avail < shard_size:
            self.data[0].zero_()
        if avail > 0:
            self.data[0, :avail].copy_(loaded_weight.narrow(0, start, avail))
