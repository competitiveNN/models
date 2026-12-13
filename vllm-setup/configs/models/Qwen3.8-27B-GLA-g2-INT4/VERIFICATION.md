# Verification (B580, 2026-12-13)

## Correctness (all PASS on `xpu:0`)
- INT8->FP8 (`convert_int8_to_fp8.py --verify`): 56 tensors, cos=1.0, median rel=2.15%.
- Decode numerics (`test_decode_numerics.py`): ranks 256/768/1792, heads 12/24, ~2e-3.
- Rank-1792 two-pass (`test_two_pass_1792.py`): 6 cases, 2.6e-3..3.7e-3.
- FP8-KV (`test_fp8_kv.py`): 11 cases (bf16+e4m3).
- `test_fi_partial_rope`: not runnable on XPU (needs flashinfer).

## Verified single-stream baseline (TP2, warm, coherent)
| model | tok/s | notes |
|---|---|---|
| **AWQ-INT4 TP2** | **17.96** | measured; ttft 0.19 s |
| GLA-g2 TP2 | 2.9-3.04 | this model |

AWQ PP2 hangs at checkpoint load; the earlier "TP2 hang" was a harness bug (`run.sh` uses
`podman run -d`, so `systemd-run --collect` tore down the unit cgroup and killed the detached
container mid-load). With a **foreground** launcher (`_awqtp.sh`) AWQ TP2 starts in ~68 s and
reaches **17.96 tok/s**.

## Why GLA is ~6x slower than the verified AWQ baseline
Both models select the **same** linear kernel (`XPUwNa16LinearKernel` ->
`torch.ops._xpu_C.int4_gemm_w4a16`; AWQ log "Using XPUwNa16LinearKernel for CompressedTensorsWNA16").
So the gap is **not** the int4 GEMM and not a missing quant kernel. It is the GLA-specific
attention path: MLA (Triton) + GDN linear-attention layers, plus the FP8 `group_1` projections.
`xmxmon`: `prep/XMX ~7.7x`, `XVE_ACTIVE ~1.2%` — that prep is in the GLA attention kernels,
not the int4 GEMM (which AWQ runs at 17.96 tok/s).

## Triton int4 GEMV (implemented in `triton_int4_gemv_bench.py`)
Tested the earlier "dequant-bound linear" hypothesis — wrong target given the AWQ result above.
Correct (err ~3e-4) but 0.47-0.89x of native; `XMX_INT4/INT8/BF16=0` ("XMX NOT used"). No Triton
path to int4 DPAS; not integrated.

## Remaining unresolved (untried optimization, not "irreducible")
- Speed up GLA's MLA/GDN attention Triton kernels — the actual 6x gap vs the 17.96 baseline.
- MTP 0.13 tok/s / n-gram DEVICE_LOST / graphs OOM remain as measured.

## Attention-path optimization attempts (2026-12-13, measured)
Goal: close the gap vs the 17.96 AWQ baseline by speeding GLA's MLA/GDN path.
- Edge `vllm__gdn_attn.py` patch: **incompatible** with the pinned image (`ImportError:
  FLASHINFER_GDN_CHECKPOINT_ALIGNMENT`).
- Edge `vllm__fla_fused_recurrent.py` + `vllm__fla_fused_sigmoid_gating.py` mounted: starts,
  single-stream **2.99 tok/s** (no change vs 2.9-3.04 baseline).
- Plugin knobs `QWEN_MLA_ALIGN_FREE=1` + `QWEN_MLA_GDN_META_CACHE=1`: **2.99 tok/s** (no change).
- `QWEN_MLA_DECODE_BACKEND=flashinfer`: unavailable on XPU (CUDA-only).
- Triton int4 GEMV (linear path): 0.47-0.89x, no XMX.

Conclusion: no config- or GPU-patch-level optimization moves GLA single-stream. The gap is the
MLA/GDN Triton kernels themselves (hand-tuned, ALU-bound on XPU per xmxmon). Closing it requires
new int8/int4-DPAS attention kernels — kernel engineering, not configuration. Measured, not assumed.

## Offload cost is the dominant single-stream factor (2026-12-13)
Caused by GLA (~21.3 GiB) not fitting in 2x12 GiB (AWQ ~19.6 GiB does), so MLP weights are
streamed over the x4 PCIe link every token. Measured (TP2, ctx as noted):
| OFFLOAD_GB | ctx | tok/s |
|---|---|---|
| 1.5 | 2048 | 2.99 |
| 0.7 | 1024 | 5.04 |
| 0.4 | 512 | 6.81 |
| 0.4 | 1024 | **6.78** |
Default `run.sh` now uses 0.4 GiB offload / ctx 1024 (2.3x the old default). Zero offload is not
reachable (weights ~10.49 GiB vs ~10.5 GiB free, no KV room); it needs ~0.5 GiB/GPU shaved
(group_1 FP8->int4 or lm_head FP8). GDN backend (sycl/triton), fla patches, and MLA knobs were
all measured at 2.99 with offload 1.5 — i.e. not the bottleneck.
