# Verification (B580, 2026-12-13)

## Correctness (all PASS on `xpu:0`)
- INT8->FP8 (`convert_int8_to_fp8.py --verify`): 56 tensors, cos=1.0, median rel=2.15%.
- group_1 int4 (`convert_group1_int4.py`): 56 tensors, cos=1.0, median rel=10.1% (int4 bounds).
- Decode numerics / rank-1792 two-pass / FP8-KV: PASS (ranks 256/768/1792).
- `test_fi_partial_rope`: not runnable on XPU (needs flashinfer).

## Verified single-stream baseline (TP2, warm, coherent)
| model | tok/s |
|---|---|
| **AWQ-INT4 TP2** | **17.96** (repro: `_awqtp.sh`) |
| GLA-g2 TP2 (final: zero offload, group_1 int4) | **~12.8** (12.3-13.1) |
| GLA-g2 (offload 0.4 GiB) | 6.78 |
| GLA-g2 (offload 1.5 GiB, original) | 2.99 |

Quality at 12.32 tok/s (int4 group_1): "capital of Japan"->Tokyo, "17*23"->391, "2+2"->4.

## How the gap was closed (2.99 -> 12.32 = 4.1x)
CPU offload over the x4 PCIe link was the dominant cost; the model (~21.3 GiB) did not fit in
2x12 GiB. **Converted `group_1` (attention projections) FP8 -> pack-quantized int4 gs32** —
`convert_group1_int4.py`, saves ~0.85 GiB/GPU — so weights now load at **9.22 GiB/GPU with zero
offload** (util 0.92, ctx 1024, KV 12855 tokens). `lm_head` FP8 was attempted and is **unsupported**
(`ParallelLMHead` has no quantized params). Remaining 12.32 vs 17.96 (1.46x) is GLA/attention
overhead vs AWQ's standard attention; the offload/quantisation path is now exhausted.

## Attention knobs re-tested at ZERO offload (2026-12-13)
Previously masked by offload; re-ran at the final 12.8 tok/s config. Combined
`--gdn-prefill-backend sycl` + `QWEN_MLA_NUM_WARPS=8` + `QWEN_MLA_NUM_STAGES=2` +
`QWEN_MLA_ALIGN_FREE=1` + `QWEN_MLA_GDN_META_CACHE=1` = **12.3-13.1 tok/s** (vs 12.78 baseline) —
no gain. Triton emits no DPAS (`XMX_INT4/INT8/BF16=0`). So no config-level knob closes the
remaining 1.4x; it is the GLA (grouped latent attention)/GDN kernel implementation vs AWQ's FlashAttention, and a DPAS
attention kernel would have to be written (not available via Triton).
- Triton int4 GEMV (`triton_int4_gemv_bench.py`): 0.47-0.89x of native, `XMX_INT4/INT8/BF16=0`.
- MTP 0.13 tok/s; n-gram DEVICE_LOST; CUDA graphs OOM; PP2 0.63 tok/s (throughput-only).

## Additional zero-offload attempts (2026-12-13, measured)
- torch.compile (`-cc.cudagraph_mode=none`) at GPUMEM=0.92/OFFLOAD=0: **OOM** — compile buffers
  exceed the ~1.2 GiB KV headroom (weights 9.22 GiB). Not usable.
- Materialized GLA (`architectures=[Qwen3_5MLAMaterializedForCausalLM]`, would use vLLM's
  FlashAttention): **fails to load** — checkpoint has fused `in_proj_ba`, the materialized model
  expects `in_proj_baa`. Incompatible weights.
- SYCL GDN (`--gdn-prefill-backend sycl`): the `gdn_attention` op is present and sycl is resolved,
  but decode is unchanged (12.3-13.1). Triton int4 GEMV, bf16 KV, and attention knobs likewise no
  gain. The residual 1.4x is the GLA (grouped latent attention) Triton decode itself; closing it
  needs a hand-written faster attention kernel (Intel's SYCL/oneDNN kernels are already at parity).
