# GLA Kernel Plan — reach standard-attention parity

Goal: close the ~**22 ms/token** gap (GLA 12.8 tok/s / 78 ms → AWQ 17.96 / 55.7 ms) by making the
**16 full-attention (Grouped Latent Attention) layers** cost no more than standard attention.
The 48 GDN layers are identical to AWQ and are out of scope.

## Baseline facts (measured)
- Zero offload, bf16, `group_0`+`group_1` int4, `/models/.../GLA-g2-INT4-XPU`, TP2.
- Per token: weights ≈20 ms; 16 GLA layers ≈+22 ms vs standard attention (~1.4 ms/layer).
- `xmxmon` (zero offload): ALU-heavy / low XVE occupancy; attention is the exploit target.
- Oracles: `tests/test_decode_numerics.py` (ranks 256/768/1792, tol 5e-2), `test_two_pass_1792.py`,
  `test_fp8_kv.py`. Coherence gate: capital→Tokyo, 17*23→391, 2+2→4.

## Scope (absorbed GLA decode)
Fuse per token: latent q/kv projections, fp8 KV latent cache dequant + per-layer scales,
per-head rms, partial rope over the packed-rope window, 2 latent groups, online softmax with
split-K, fused epilogue. Separate kernels for prefill and multi-row (`qrows>1`) verify.

## Phases (each has a numeric + throughput gate)
0. **Instrument** (1–2 d): per-layer timing / xmxmon `ComputeBasic` to confirm the 16-layer split;
   freeze a 64-token, warm, 2-run benchmark harness vs the 17.96 baseline.
1. **Triton tuning** (days–weeks): split-K, `BLOCK_H/N`, warps, stages, occupancy per rank;
   fuse rms+rope+dequant; avoid the ALU-bound scalar path. Gate: ≥10 % on the 16-layer cost,
   numerics pass. (Known: `BLOCK_N=32`→0.75 tok/s, warps/stages→no change — do not repeat.)
2. **Triton restructure**: persistent kernel + `tl.dot` (BF16/FP8) so qk/pv use XMX; reduce
   per-token launches. Gate: xmxmon shows raised XMX / occupancy, closer to standard attention.
3. **SYCL/DPC++ custom kernel** (weeks–months; the real lever): DPAS (int8/fp8/bf16) operands,
   SIMD16/32 subgroups, SLM tiling, split-K, prefetch; build into `vllm_xpu_kernels`, register op,
   select via a plugin env (e.g. `GLA_DECODE_BACKEND=sycl`). Gate: beats Triton materially;
   numerics pass for ranks 256/768/1792 × 2 groups × fp8 KV × `qrows>1`.
4. **Integrate**: wire backend selection in `run.sh`/plugin; keep default = current Triton until
   parity; full numerics suite + coherence + benchmark. Update VERIFICATION/README.
5. **Harden**: prefill, MTP verify, long-context, fp8 KV scales, per-rank edge cases.

## Validation & benchmark protocol
- Numerics: `test_decode_numerics` (cos>0.999, rel ≤ 5e-2), `test_two_pass_1792`, `test_fp8_kv`,
  plus new per-rank comparisons vs the fp32 reference.
- Coherence: Tokyo / 391 / 4 via `/v1/chat/completions`.
- Throughput: warm, 64 tokens, 2 runs; **acceptance = single-stream ≥ 17.96 tok/s** (or the
  measured max with the residual documented).
- Profiling: `xmxmon` `VectorEngineProfile` (XMX per precision), `ComputeBasic` (occupancy/ALU),
  `MemoryProfile` (coalescing/bandwidth). Counters require `dev.xe.observation_paranoid=0`.

## Files
- `plugin/qwen_mla/ops/mla_decode_attention.py`, `mla_impl.py`, `qwen3_5_mla.py` (Triton path).
- New: `plugin/qwen_mla/kernels/` (SYCL/DPC++) or the `vllm_xpu_kernels` build track.
- `run.sh` env wiring; `plugin/tests/*` for new numeric gates.

## Risks / mitigations
- Triton-XPU codegen limits (no int4/fp8 `tl.dot`, weak async) → plateau; mitigate by moving to
  SYCL at phase 3.
- DPAS operand-layout complexity / correctness → gate every phase on the numeric oracles.
- Benchmark sensitivity to desktop GPU contention → warm 2-run average, note free-VRAM state.
- Effort: a competent Xe/SYCL engineer ≈ **4–10 weeks** for a GLA decode kernel that closes 22 ms;
  Triton phases may already recover 10–30 %.

## Acceptance
1. Single-stream GLA ≥ 17.96 tok/s (parity) at zero offload, int4, bf16; or documented measured max.
2. Numerics within bounds on all ranks/groups/fp8; coherence Tokyo/391/4.
3. Default launcher unchanged unless parity is reached; all experiments reversible.


---

## Session findings for implementers (2026-12-13)

### Model / checkpoint
- `Qwen3_5MLAForConditionalGeneration` = GLA (Grouped Latent Attention): 48 `linear_attention` (GDN)
  + 16 `full_attention`, hidden 5120, 64 layers. The AWQ model (`Qwen3_5ForConditionalGeneration`)
  has the same 48/16 split — GDN is identical, so the parity gap is the 16 full-attn layers.
- Per-layer `mla_ranks`: 256 (layers 3,39), 768 (most), **1792 (layer 11)**; `mla_attention_path=absorbed`,
  `mla_latent_groups=2`, partial rope, per-head rms, fp8 KV latent cache.
- `group_0` = int4 gs32 asymmetric: packed I32 weight `[out,in/8]`, packed I32 zp `[out/8,in/32]`,
  bf16 scale `[out,in/32]`. `group_1` converted int8→int4 by `convert_group1_int4.py`.
- CT int4 pack convention (validated): unpack signed `[-8,7]`; dequant `((q+8)-(zp+8))*scale`;
  `pack_to_int32` with `packed_dim=1` (weight) / `0` (zp); bf16 scale; tensors `.contiguous()`;
  rebuild index from shard headers (aux `weight_scale/shape` may live in another shard).
- `lm_head` is `ParallelLMHead` with no quantized params → cannot be quantized.

### Plugin (absorbed decode)
- `qwen_mla/ops/mla_decode_attention.py`: `decode_attention_fwd`, `_decode_grouped_att_m_fwd`;
  two-pass when `Lv>=1536 and _small_smem`. Knobs: `QWEN_MLA_BLOCK_H/_BLOCK_N/_NUM_WARPS/_NUM_STAGES/
  _TWO_PASS/_GROUPED_VERIFY/_SPLITK_SCRATCH_MB/_PAGE_ALIGNED/_RELOAD_V`.
- `_small_smem` returns True for xpu/cpu (fixed; was `torch.cuda` only).
- `qwen3_5_mla.py` (prefix-only `_ABSORBED_MAPPER`), `mla_impl.py` (`QwenMLATritonBackend`,
  `_build_decode(..., max_query_len)`).
- `qwen3_5_mla_materialized.py` incompatible (expects `in_proj_baa`, model has fused `in_proj_ba`).
- XPU ops: `fp4_gemm, fp8_gemm, fp8_gemm_w8a16, int4_gemm_w4a16` (dequants to BF16 internally,
  XMX_INT4=0), `int4_gemm_w4a8, gdn_attention`. `--gdn-prefill-backend sycl` = no gain vs Triton.
- Numeric oracles (run with `QWEN_MLA_TEST_DEVICE=xpu:0`): `tests/test_decode_numerics.py`,
  `test_two_pass_1792.py`, `test_fp8_kv.py` PASS; `test_fi_partial_rope.py` needs flashinfer (CUDA-only).

### Measured decomposition & negatives
- AWQ TP2 17.96; GLA 12.8 tok/s (int4, zero offload) = 78 ms/token; weights ~20 ms;
  **~22 ms = the 16 GLA layers over standard attention (~1.4 ms/layer)**.
- xmxmon: decode ALU-bound, low XVE occupancy, XMX_BF16 active, XMX_INT4=0.
- Do not repeat (measured worse/no-op): `BLOCK_N=32`→0.75; warps8/stages2 no change; SYCL GDN no change;
  fp16 2.18; torch.compile OOM; Triton int4 GEMV 0.47–0.89×; MTP 0.13; n-gram DEVICE_LOST; graphs OOM; PP2 0.63.
- Gate: single-stream ≥17.96 tok/s, numerics cos>0.999 / rel≤5e-2, coherence Tokyo/391/4.

### Profiling with xmxmon (meatposes/xmxmon)
- Purpose: per-precision XMX counters (INT2/INT4/INT8/FP16/BF16) + occupancy/ALU/L3/bandwidth, sampled
  device-wide via Level Zero metric streamers without wrapping the workload. Ideal for judging whether a
  decode kernel is using matrix engines or is ALU-bound.
- Build: `g++ -O2 -o xmxmon xmxmon.cpp -lze_loader` (needs `libze-dev`); counters require
  `sysctl dev.xe.observation_paranoid=0`.
- Sample while the server decodes: `xmxmon --device N --group VectorEngineProfile --period-ms 100
  --duration 60 --out run.csv` (or `ComputeBasic` / `MemoryProfile`), then `xmx-summary.py --detailed run.csv`.
  One streamer per device; a capture just tees samples.
- Read: `XVE_INST_EXECUTED_XMX_INT4/INT8/BF16` (which precision is used), `prep work / XMX` (operand-prep
  tax; dense matmul floor ≈0.03), `XVE_ACTIVE`, occupancy, `L3 hit rate`, VRAM GB/s, dispatch overhead.
- Prior finding (12.8 tok/s): decode is ALU-bound with low XVE occupancy; `XMX_BF16` active, `XMX_INT4=0`.
  Use this as the before/after baseline for each kernel phase.

### First concrete steps
1. Profile the 16-vs-48 layer split at zero offload to confirm the 22 ms.
2. Triton split-K/tile tuning of `_decode_grouped_att_m_fwd` (fuse rms+rope+dequant), per rank.
3. If Triton plateaus → SYCL/DPC++ DPAS GLA-decode kernel via `vllm_xpu_kernels`, env-selected.

### SYCL build path (verified)
The image ships oneAPI DPC++ (`/opt/intel/oneapi/compiler/2026.1/bin/icpx`, `dpcpp`), `sycl/sycl.hpp`,
and `libsycl.so`. A minimal `-fsycl` kernel compiled and ran on the B580 (device name + correct
output). Build/run recipe inside the vllm image:
```
export PATH=/opt/intel/oneapi/compiler/2026.1/bin:$PATH
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.1/lib:$LD_LIBRARY_PATH
icpx -fsycl -O2 -o /tmp/k kernel.cpp        # run with --device /dev/dri
```
So phase 3 is buildable here; the remaining work is the kernel itself (absorbed GLA decode: q·k with
per-head rms + partial rope + grouped-latent slots + fp8-KV dequant → softmax → p·v), validated
against `test_decode_numerics.py` and benchmarked vs the Triton decode.
