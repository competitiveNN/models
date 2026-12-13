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
