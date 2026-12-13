"""Kintsugi Escha W2 linear method for vLLM on Intel XPU.

Applies y = had( had(x * rin) @ W_bare ) * rout * RS^2 per shard using a
Triton XPU kernel for the fused dequant-GEMM and torch Hadamard transforms.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    PackedvLLMParameter,
)

from kintsugi_xpu import ops
from kintsugi_xpu.config import K2, K3
from kintsugi_xpu.parameter import KintsugiRinParameter, KintsugiRoutParameter

logger = init_logger(__name__)

TILE = 16
HAD_BLOCK = 128


@register_weight_loader_v2_supported_method
class KintsugiLinearMethod(LinearMethodBase):
    """Applies y = had( had(x * rin) @ W_bare ) * rout * RS^2 per shard.

    Fused layers keep one concatenated trellis and rout; each shard has its own
    rin row because input scales differ between shards.
    """

    def __init__(self, quant_config, infos, prefix: str):
        self.quant_config = quant_config
        self.infos = infos
        self.prefix = prefix

        ks = {i.K for i in infos}
        if len(ks) != 1:
            raise ValueError(
                f"Kintsugi {prefix}: fused shards have mixed K values {sorted(ks)}"
            )
        self.K = ks.pop()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")
        is_vocab = isinstance(layer, VocabParallelEmbedding)

        k = input_size_per_partition
        n_total = sum(output_partition_sizes)
        num_shards = len(output_partition_sizes)

        if k % TILE or n_total % TILE:
            raise ValueError(
                f"Kintsugi {self.prefix}: dims must be multiples of {TILE}, got {k}x{n_total}"
            )
        if k != input_size and k % HAD_BLOCK:
            raise ValueError(
                f"Kintsugi {self.prefix}: input_size_per_partition={k} is not a multiple "
                f"of {HAD_BLOCK}; TP split would break Hadamard."
            )

        self.n_real = sum(i.out_features for i in self.infos)
        self.out_pad = 0
        if is_vocab and output_size != self.n_real:
            pad = output_size - self.n_real
            if pad < 0 or self.n_real % HAD_BLOCK or output_size % HAD_BLOCK:
                raise ValueError(
                    f"Kintsugi {self.prefix}: vocab padded {self.n_real} -> {output_size}, "
                    f"pad is not whole {HAD_BLOCK}-column blocks."
                )
            self.out_pad = pad

        def _rin_loader(param, loaded_weight, *args, **kwargs):
            dst = param.data
            if (dst.dim() == 2 and dst.shape[0] == 1
                    and tuple(loaded_weight.shape) == tuple(dst.shape[1:])):
                dst[0].copy_(loaded_weight)
                return
            return weight_loader(param, loaded_weight, *args, **kwargs)

        loaders = (
            self._vocab_loaders(layer) if is_vocab else {
                "trellis": weight_loader,
                "rin": _rin_loader,
                "rout": weight_loader,
            }
        )

        device = torch.xpu.current_device()

        trellis = PackedvLLMParameter(
            data=torch.empty(
                k // TILE, n_total // TILE, TILE * self.K,
                dtype=torch.int16, device=device,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=TILE,
            weight_loader=loaders["trellis"],
        )
        rin = KintsugiRinParameter(
            data=torch.empty(num_shards, k, dtype=torch.half, device=device),
            weight_loader=loaders["rin"],
        )
        rout = ChannelQuantScaleParameter(
            data=(torch.zeros if self.out_pad else torch.empty)(
                n_total, dtype=torch.half, device=device),
            output_dim=0,
            weight_loader=loaders["rout"],
        )

        layer.register_parameter("trellis", trellis)
        layer.register_parameter("rin", rin)
        layer.register_parameter("rout", rout)

        layer.kintsugi_K = self.K
        layer.kintsugi_k = k
        layer.kintsugi_n_total = n_total
        layer.kintsugi_shards = output_partition_sizes

    def _vocab_loaders(self, layer):
        def vocab_range():
            si = layer.shard_indices
            return si.org_vocab_start_index, si.org_vocab_end_index

        def load_trellis(param, loaded_weight):
            start, end = vocab_range()
            n = (end - start) // TILE
            param.data[:, :n].copy_(loaded_weight.narrow(1, start // TILE, n))

        def load_rout(param, loaded_weight):
            start, end = vocab_range()
            param.data[:end - start].copy_(loaded_weight.narrow(0, start, end - start))

        def load_rin(param, loaded_weight):
            param.data[0].copy_(loaded_weight)

        return {
            "trellis": load_trellis,
            "rin": load_rin,
            "rout": load_rout,
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        bounds = []
        off = 0
        for n in layer.kintsugi_shards:
            bounds.append((off, off + n))
            off += n

        rin = layer.rin.data
        groups: list[list[int]] = []
        for i in range(len(bounds)):
            if groups and torch.equal(rin[groups[-1][0]], rin[i]):
                groups[-1].append(i)
            else:
                groups.append([i])

        layer.kintsugi_group_n = [bounds[g[-1]][1] - bounds[g[0]][0] for g in groups]
        compact = rin[[g[0] for g in groups]].contiguous()
        layer.rin = torch.nn.Parameter(compact, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = ops.kintsugi_linear(
            x,
            layer.trellis.data,
            layer.rin.data,
            layer.rout.data,
            layer.kintsugi_group_n,
            layer.kintsugi_K,
        )
        if bias is not None:
            out = out + bias
        return out
