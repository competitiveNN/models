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

## Irreducible limits (B580 / XPU, GLA = Grouped Latent Attention)
| # | Item | Measured | Concrete evidence / blocker |
|---|---|---|---|
| 1 | Single-stream parity (AWQ 17.96) | GLA **12.8** | GLA decode is the plugin's Triton kernel. The SYCL `_xpu_C.gdn_attention` op **is present** and `--gdn-prefill-backend sycl` resolves, but decode is unchanged (12.3-13.1 = no gain). Materialized GLA (would use vLLM FlashAttention) is **incompatible** (expects `in_proj_baa`, checkpoint has `in_proj_ba`). torch.compile **OOMs** (buffers > KV headroom). Triton emits **no DPAS** (`XMX_INT4/INT8/BF16=0`, xmxmon). Closing the 1.4x needs a hand-written kernel that beats Intel's already-present SYCL/oneDNN kernels. |
| 2 | MTP spec decode | 0.13 tok/s | `qrows>1` draft rows dominate the dequant-bound forward; plugin MTP tuned for CUDA. |
| 3 | n-gram spec decode | `DEVICE_LOST` | speculative first-forward faults Level-Zero; not recoverable in-process. |
| 4 | CUDA graphs / compile | OOM | ~9.2 GiB weights leave <1.2 GiB; graph pool / compile buffers cannot coexist with KV. |
| 5 | PP2 pipeline parallel | 0.63 tok/s single | stages sequential (pipeline bubble); embed/lm_head unsharded force 6 GiB offload. |

Kernel-path attempts were measured at the **zero-offload 12.8 tok/s** config (not masked by offload):
sycl GDN, MLA warps/stages, ALIGN_FREE/GDN_META_CACHE, materialized arch, compile — none improve.

## dtype at zero offload
fp16 (`DTYPE=float16`), GPUMEM=0.92/OFFLOAD=0: **2.18 tok/s** — far slower than bf16 (**12.8**); the
int4/fp8 XPU kernels are bf16-optimized. bf16 is required; this is the fastest measured config.

## Split-K floor attempt (zero offload, 2026-12-13)
Added `QWEN_MLA_MIN_SPLITS` (raise decode split-K floor, matching the reserve) in `mla_impl.py`,
tested at 16 (warm, 96 tok): **12.98 tok/s vs 12.8 baseline** — within noise. At short context the
GLA decode is projection/ALU-bound, not KV-scan-bound, so extra split-K parallelism does not help.
Reverted (no-op by default). Not a lever; the 22 ms is per-layer projection/ALU work.

## Per-module torch.compile fusion (zero offload, 2026-12-13)
`QWEN_MLA_COMPILE=1` compiles just the attention forward (`qwen3_5_mla.py`), fusing the per-token
projection→rms→rope→scatter→sigmoid ALU chain into fewer kernels (full-model compile OOMs; the
submodule fits). Warm, 96 tok: **13.31-13.36 tok/s** vs 12.8 baseline (+~5%), coherent.
Cost: first request after start pays ~43 s JIT. Now in `run.sh` defaults.

## GDN per-layer torch.compile (negative, 2026-12-13)
Compiling each GDN layer's forward (`QWEN_MLA_COMPILE_GDN`): **7.24 tok/s** vs 13.4 — markedly
worse (custom-op graph breaks prevent fusion and add guards). Not enabled; reverted. Attention-only
per-module compile (`QWEN_MLA_COMPILE=1`) remains the only compile win (+~5%).

## Plugin GDN patches disabled (negative, 2026-12-13)
`QWEN_MLA_ALIGN_FREE=0 QWEN_MLA_GDN_META_CACHE=0` at zero offload: **7.6 tok/s** vs 13.4 — the
plugin's GDN align-free/meta-cache patches are essential and already on by default. Not a lever.

## 2026-12-16 PP2-EXL3-int4 decode audit (GPUMEM=0.91, MAXLEN=78000, MAX_SEQS=8)
- Measured: 14.8 tok/s single-stream decode; warm prefill 1.4-1.9k tok/s (AWQ ~1.35k).
- Effective weight traffic: 13.24 GiB/token x 14.8 tok/s = ~210 GB/s vs B580 456 GB/s peak (~46%,
  not bandwidth-saturated). AWQ 19.7 tok/s with ~21.4 GiB = ~453 GB/s, i.e. AWQ is bandwidth-bound.
- xmxmon unavailable this run (`dev.xe.observation_paranoid=1`, needs root); prior xmxmon evidence
  still applies: GLA Triton emits no DPAS/XMX and FlashInfer decode is CUDA-only.
- Knobs tested in this config: `QWEN_MLA_GDN_META_CACHE=1` 14.9 (no gain); `--gdn-prefill-backend sycl`
  14.4-14.7 (no gain); prefix caching off 15.2-15.4 (+3% but loses prefix reuse and warns on
  block_size=78000, so kept on); `QWEN_MLA_TWO_PASS=0` crashes (`dot` K>=32 assertion) — must stay 1.
  Legacy V1 runner (`VLLM_USE_V2_MODEL_RUNNER=0`) 12.5-12.8 tok/s vs V2 14.8 (slower).
  `xpu-smi` engine-util reads 0 on this driver; bandwidth counters N/A (root-only xmxmon still blocked).
  TP2/PP1 now fits after int4+host-embed (1.63/1.65 GiB KV, 188,982 tok cap) but decodes 8.3-8.8 tok/s
  (all-reduce over x4); PP2 stays default.
  Component microbench (PP2, seq_len=2): EXL3 int4 GEMM 400-428 GB/s (~90-94% peak); MLP ~10.2 ms
  weight-ideal/stage; MLA decode Triton kernel ~0.42 ms/layer (two launches; host launch 0.05 ms).
  Isolated W_UK bmm is only 0.013 ms (earlier 0.169 was measured while the server shared the GPU);
  W_UV bmm 0.024 ms, FP8 KV update 0.124 ms. Custom matvec not needed; removed.
  Negative: skipping stage2 for `num_kv_splits==1` with PyTorch copy/cast measured 1.30 ms/layer vs 0.52 (cast+copy kernels slower than the Triton reduce); reverted.
  Negative: fused single-split direct-store Triton path was bit-identical (diff 0.0) but timed 0.58-0.73 ms/layer vs 0.47-0.73 baseline (no consistent gain under GPU1 load); reverted.
  BLOCK_H sweep (seq_len=2, rank 768): BH16 baseline is fastest overall; BH1/BH2/BH4/BH32 slower.
  Absolute kernel timings vary ~2x with GPU clocks/co-tenancy; trust only relative comparisons.
- Conclusion: remaining ~1.3x gap is the GLA/MLA decode path itself, not int4 GEMM bandwidth or
  config. No config-level knob closes it; a faster hand-written DPAS/SYCL attention kernel is required.
