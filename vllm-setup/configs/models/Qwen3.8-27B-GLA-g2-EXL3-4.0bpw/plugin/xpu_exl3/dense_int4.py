"""Dense (unquantized) linear/int4 conversion for small excluded layers like lm_head."""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from xpu_exl3 import ops

logger = init_logger(__name__)


class DenseInt4Method(QuantizeMethodBase):
    """Loads a dense bf16/fp16 weight then repacks it to oneDNN int4 at load time."""

    requires_device_loading = True

    def __init__(self, prefix: str):
        self.prefix = prefix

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
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        UnquantizedEmbeddingMethod.create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if os.environ.get("XPU_EXL3_LMHEAD_INT4", "1").lower() in ("0", "false", "no"):
            return
        gs = int(os.environ.get("XPU_EXL3_LMHEAD_GS", "64"))
        w = layer.weight.data                     # [N, K] dense bf16/fp16
        device = w.device
        pk, sc = ops.quant_dense_weight_int4(w, gs)
        pk = pk.to(device) if pk.device != device else pk
        sc = sc.to(device) if sc.device != device else sc
        zp = torch.tensor([8], dtype=torch.int8, device=device)
        layer.exl3_int4_w = pk
        layer.exl3_int4_sc = sc
        layer.exl3_int4_zp = zp
        layer.exl3_int4_gs = gs
        # Free the dense bf16 weight.
        try:
            del layer._parameters["weight"]
        except Exception:
            pass
        try:
            delattr(layer, "weight")
        except Exception:
            pass
        logger.info("%s: repacked dense weight -> int4 (gs=%d)", self.prefix, gs)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = getattr(layer, "exl3_int4_w", None)
        if w is not None:
            out = ops.apply_int4(x, w, layer.exl3_int4_sc,
                                 layer.exl3_int4_zp, layer.exl3_int4_gs)
        else:
            out = torch.nn.functional.linear(x, layer.weight)
        if bias is not None:
            out = out + bias
        return out


class DenseInt8EmbeddingMethod(QuantizeMethodBase):
    """Loads a dense embedding weight then stores it as per-row int8 at load time."""

    requires_device_loading = True

    def __init__(self, prefix: str):
        self.prefix = prefix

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
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        UnquantizedEmbeddingMethod.create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if os.environ.get("XPU_EXL3_EMBED_INT8", "1").lower() in ("0", "false", "no"):
            return
        w = layer.weight.data                      # [N, K] dense bf16/fp16
        N, K = w.shape
        device = w.device
        q = torch.empty((N, K), dtype=torch.int8, device=device)
        sc = torch.empty((N,), dtype=torch.float16, device=device)
        chunk = 8192
        for b in range(0, N, chunk):
            e = min(b + chunk, N)
            wc = w[b:e].float()
            s = (wc.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0)
            q[b:e] = torch.round(wc / s).clamp(-127, 127).to(torch.int8)
            sc[b:e] = s.squeeze(1).to(torch.float16)
        q = q.contiguous().cpu()
        sc = sc.contiguous().cpu()
        layer.exl3_i8_q = q
        layer.exl3_i8_scale = sc
        layer.exl3_out_dtype = w.dtype
        layer.exl3_embed_device = device
        try:
            del layer._parameters["weight"]
        except Exception:
            pass
        try:
            delattr(layer, "weight")
        except Exception:
            pass
        logger.info("%s: repacked embedding -> int8 per-row", self.prefix)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, *args, **kwargs):
        raise NotImplementedError("DenseInt8EmbeddingMethod is an embedding layer")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        q = getattr(layer, "exl3_i8_q", None)
        if q is None:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                UnquantizedEmbeddingMethod,
            )
            return UnquantizedEmbeddingMethod.embedding(self, layer, input_)
        shape = input_.shape
        ids = input_.reshape(-1)
        ids_cpu = ids.cpu()
        rows = q[ids_cpu].float()
        sc = layer.exl3_i8_scale[ids_cpu].float()
        out = (rows * sc[:, None]).to(dtype=layer.exl3_out_dtype, device=layer.exl3_embed_device)
        return out.reshape(*shape, q.shape[1])
