# Plan: custom fused XPU MLA decode kernel

## Objective
Cut per-token full-attention overhead enough to move GLA-EXL3 decode from ~14.8 tok/s toward
the ~20 tok/s AWQ-INT4 target while preserving current context/prefill behavior.

Baseline (PP2/V2, FP8 KV, seq_len=2):
- MLA decode Triton stage 1 + stage 2: ~0.42-0.52 ms/layer
- `W_UK` absorbed bmm: ~0.169 ms/layer
- `W_UV` bmm: ~0.024 ms/layer
- FP8 KV-cache update: ~0.124 ms/layer
- int4 GEMM: 400-428 GB/s (~90-94% peak); MLP near weight-ideal.

Target: <=0.20 ms/layer for the fused attention path, saving ~5-8 ms/token.

## Phase 0: reproducible baseline
1. Add `plugin/tests/bench_mla_decode.py`:
   - Synthetic FP8 paged cache with real block sizes (832/1664/3328 per rank).
   - Ranks 256/768/1792; seq lengths 2/512/2048/32k; batch 1 and 8.
   - Measure stage1, stage2, combined; report host launch vs XPU event time.
   - Assert numerical agreement against current kernel.
2. Env-gate any instrumentation; disabled by default.

## Phase 1: fused single-launch decode kernel (short context first)
Create `plugin/qwen_mla/ops/mla_decode_fused.py` containing a Triton XPU kernel replacing the
two-launch path for single-split decode.

Inputs:
- `q` `[B, H, kv_lora_rank + declared_rope]` bf16
- FP8 paged `kv_cache`, block table, seq_lens, k/v scales
- compile-time constants per layer `kv_lora_rank`, `rms_offset`, `rms_log8`, `page_size`

Design:
- Grid over `(batch, head tiles, splits)`.
- Load `q_nope` and `q_pe` once per program.
- Loop over KV tiles with online softmax; fuse:
  - FP8 load/dequant
  - latent + rope dot products
  - log8 RMS divide
  - second dot using cached latent as value
- If `num_kv_splits == 1`, write `o` and `lse` directly and skip stage 2.
- Initially keep existing stage1/stage2 for multi-split/long-context.

Constraints:
- Keep `tl.dot` shapes at `M>=16, N>=16, K>=32` (avoid the XPU `BLOCK_N=16` K trap).
- Tune `BLOCK_H=16/32`, `BLOCK_N=32`, `num_warps=4/8` per rank; retain shared-memory fallback.
- Preserve PAGE_ALIGNED path and per-rank layouts.

Integration:
- Dispatch from `QwenMLATritonImpl.forward_mqa()` under `QWEN_MLA_FUSED_DECODE=1`.
- Keep current kernels as fallback; enable only after correctness validation.
- Support `qrows=1` first; leave MTP/spec-verify on the old path.

## Phase 2: fuse absorbed projections and KV update
1. Per-head Triton matvec for measured `q_nope @ W_UK_T` (~0.169 ms/layer) and
   `attn_latent @ W_UV` (~0.024 ms/layer). Target <=0.03-0.05 ms/layer.
2. Fuse FP8 cache encode + log8 RMS write (currently ~0.124 ms/layer) into one kernel; optionally
   fuse into decode attention for single-token decode.

## Phase 3: long-context split-K path
- Extend fused kernel to multi-split decode, or optimize stage2 reduction.
- Preserve `QWEN_MLA_TWO_PASS=1`; `TWO_PASS=0` crashes on XPU.
- Validate workspace against `QWEN_MLA_SPLITK_SCRATCH_MB=512`.

## Correctness acceptance
- Fused vs reference: ranks 256/768/1792; batch 1/8; seq lengths 1/2/15/16/17/511/512/513/4096.
- Run existing tests: `test_decode_numerics.py`, `test_fp8_kv.py`, `test_two_pass_1792.py`,
  `test_mrope.py`.
- End-to-end: `OK`, `Tokyo`, `4371`, `BLUE-42`, plus long-context coherence.
- Require <=1-2 BF16 ULP vs current kernel and identical greedy outputs on quality prompts.

## Performance acceptance
- Microbench: <=0.20 ms/layer at short context; no regression at 4k+ context.
- End-to-end PP2/V2 target ~18-20 tok/s while preserving:
  - 78k context / ~80k-token KV capacity,
  - warm prefill 1.4-1.9k tok/s,
  - startup warmup behavior,
  - `QWEN_MLA_TWO_PASS=1`.
- Compare against AWQ-INT4 19.7 tok/s under the same prompt/context conditions.

## Rollout
- Default off (`QWEN_MLA_FUSED_DECODE=0`) during development.
- Validate standalone in-container first; restart live server only after passing tests.
- Update `VERIFICATION.md` and `RUNBOOK.md` with measurements/fallbacks.
- Commit each phase atomically; stage only task files, never unrelated logs/artifacts.
