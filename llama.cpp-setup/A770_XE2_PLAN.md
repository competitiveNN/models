# Plan — Adapting the A770 SYCL Optimizations to Dual 2× Xeon 580 + Arc Pro Xe2

## 0. Goal & scope (from get_goal)
Investigate whether the optimizations in
`https://github.com/NeusoftYNeoHuai/llama.cpp-arc-a770-sycl` can be adapted for the
local dual-2x-Xeon-580 + Intel Arc Pro Xe2 configuration. Full-plan mode: read code,
write the plan, then execute and follow it; deviate only with a stated reason.

## 1. What the A770 repo actually is
- 9 patches, all in `ggml/src/ggml-sycl/` (no host/src/common changes). +1192/−260.
- Base: upstream `c0bdc415b` (ggml-org/llama.cpp).
- 6 optimizations:
  1. **IQ2_XS/IQ2_S ESIMD XMX grouped GEMM** — prefill on XMX.
  2. **SLM-resident IQ2_XS/IQ2_S codebook (4 KB/8 KB) + branchless sign mask +
     multi-column dense MMVQ (`ncols=1..8`)** — decode speed near bandwidth ceiling.
  3. **MoE `MUL_MAT_ID(gate)+MUL_MAT_ID(up)+GLU/GeGLU` 3-in-1 SLM fusion**
     (`GGML_SYCL_MOE_GLU_FUSE`, default on).
  4. **`[SCALE]->SIGMOID->SCALE->DSV4_HC_POST` fusion** (guarded `n_tokens<=16`).
  5. **SYCL multi-graph LRU cache** keyed structurally `{first_node,n_nodes,shape_sig}`
     (`GGML_SYCL_GRAPH_MAX_CACHED`, default 16) + **small-batch oneMKL bypass**
     (route `src1_ncols<=16` to oneMKL when `GGML_SYCL_ENABLE_GRAPH=1`).
  6. **`GGML_SYCL_MMID_MMVQ_MAX_TOKENS=8`** (MoE verify threshold) + **expert
     early-exit for `expert_id<0`** + optional `GGML_SYCL_IQ2_GROUPED_VERIFY`.
- New env vars: `GGML_SYCL_IQ2_SLM`, `GGML_SYCL_MOE_GLU_FUSE`,
  `GGML_SYCL_MMID_MMVQ_MAX_TOKENS`, `GGML_SYCL_GRAPH_MAX_CACHED`,
  `GGML_SYCL_IQ2_GROUPED_VERIFY`.
- Headline: pp512/pp2048 ~1050–1080 t/s, tg128 ~44.5 t/s, MTP drafts 42.9 t/s.

## 2. Target hardware reality (local)
- Dual **2× Xeon 580** CPU, **2× Intel Arc Pro Xe2** (BMG-G21, Xe2/Xe-LPF class,
  same Xe2 matrix engine family as B580). 24 GB VRAM total across two cards.
- This shell has NO `/dev/dri` (build-only environment). oneAPI 2025.3 present.
- Local repo already has SYCL/XMX work: `xmx-compat.hpp`, `fused-gemm-esimd-xe2.cpp`
  (NW=16 Xe2 grouped GEMM), `fattn-dpas`, `topk-moe.cpp` (refactored fusion home),
  `lightning-indexer` XMX, `dsv4-hc`. So the port is **incremental**, not greenfield.

## 3. Gap analysis: what the A770 patch adds on top of the LOCAL tree  [CONFIRMED by apply-check + grep]
`git apply --check` FAILS on the local tree (older base c0bdc415b; local diverged: graph LRU
exists but different, DSV4 refactored). Confirmed missing in local:
- `mul_mat_vec_iq2_slm_ncols` / `mul_mat_vec_q_moe_iq2_glu_slm` / `mul_mat_id_glu_fused`
  → **all absent** (grep: no hits). SLM IQ2 codebook + fused MoE GLU must be ported.
- `GGML_SYCL_MOE_GLU_FUSE`, `GGML_SYCL_MMID_MMVQ_MAX_TOKENS`, `GGML_SYCL_IQ2_SLM`,
  `GGML_SYCL_IQ2_GROUPED_VERIFY`, `GGML_SYCL_GRAPH_MAX_CACHED` → **none exist locally**.

## 4. Hardware-adaptation questions (the actual "can it adapt?" verdicts)
- **Q1 Does Xe2 accept the ESIMD XMX DPAS/matmul path?** Yes — the patch targets
  Xe2 explicitly (`GGML_SYCL_GROUPED_GEMM_ESIMD_NW 16`, `xe2dp`), and local already
  builds Xe2 variants. **Transfer: high.** Verify with a micro-benchmark.
- **Q2 Is the dual-GPU shape relevant?** The A770 patch is single-device and
  orthogonal to TP/layer split. Two Xe2 cards = 24 GB vs 16 GB B580 → *more* headroom,
  so memory-driven opts (2-bit repack, 128K caps) are less critical; but **no
  cross-device all-reduce in SYCL/Level Zero** means strict TP is not automatic —
  use layer split or single-card if it fits. (Matches FORK_B580_SUMMARY §18.)
- **Q3 Do B580-tuned numbers carry over?** No — tiles/GRF are B580 (20 Xe cores)
  tuned. Xe2 has different core count/registers; must re-sweep, not copy constants.
- **Q4 IQ2_XS/S relevance to local models?** Local workhorse models are IQ3_S/IQ1_M/
  Q4_K_M/GSQ-RCO. IQ2_XS/S path only matters if such models are added; low priority
  unless targeting them. **Deprioritize (2) unless IQ2_XS/S demand exists.**

## 5. Phased plan (execute in order, gate each on measurement)
### Phase A — Recon & baseline (this step, read-only)  [done]
- Enumerate patch files; diff against local; record gaps (table §3).
- Confirm no `/dev/dri` here → cannot bench; require a GPU host.

### Phase B — Rebase the A770 patch onto local SYCL tree (port, not apply)
1. Create worktree `worktrees/a770-port` (gitignored) off local llama.cpp HEAD.
2. Attempt `git apply --3way` of `arc-a770-sycl-all.patch`. Expect conflicts in
   `ggml-sycl.cpp`/`mmvq.cpp`/`fusion.cpp` due to local refactor (fusion in
   `topk-moe.cpp`, newer XMX). Resolve per file; keep A770 intent.
3. Add new env-var reads + `GGML_SYCL_GRAPH_MAX_CACHED` LRU to the *current*
   graph implementation (`ggml_sycl_graph_get_key` → structural key).
4. Port IQ2_SLM/multi-col MMVQ into current `mmvq.cpp`; port fused GLU into
   `topk-moe.cpp` (or a new `moe-glu-slm` unit) rather than old `fusion.cpp`.
5. Port `MMID_MMVQ_MAX_TOKENS` + early exit in `mmvq.cpp` `mul_mat_id` path.
6. Build: `cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DCMAKE_BUILD_TYPE=Release`
   with oneAPI 2025.3; fix compile errors (ESIMD/XE2 specifics).

### Phase C — Hardware validation on 2× Xe2 (requires GPU host)
- `llama-bench` matrix: pp512/pp2048, tg128, pp+tg on IQ3_S & a Q4_K_M control;
  with/without each opt; single card vs `-sm layer` 2-card.
- Gates: correctness (`test-backend-ops`, FLASH_ATTN_EXT, greedy md5), then perf.
- Measure: pp512, tg128, MTP draft accept, VRAM headroom, kernel compile time.

### Phase D — Decide + integrate
- Per-opt keep/adapt/reject with measured delta. If IQ2_SLM not warranted by model
  mix → keep as opt-in, default off.
- Add `a770` profile to `build.sh` + `llamacpp.py FORK_PROFILES` + `config.toml`
  only if Phase C shows wins; document env vars; note B580-tuned constants must be
  re-tuned (do not ship B580 tile/GRF numbers blindly).

## 6. Executed status (this session) + precise infeasibility per opt
Worktree: `worktrees/a770-port` (detached @ `5dc06f60e`). Patch rebase: `git apply --3way
--check` fails on 19/10 touched hunks -> must port, not apply.

Port DONE (syntax-verified with `icpx -fsyntax-only -fsycl`, default and `-DGGML_SYCL_GRAPH`, EXIT 0):
- (5a) structural graph key: `ggml_backend_sycl_context::sycl_graph_key{first_ptr,n_nodes,sig}`
  in `common.hpp`; `ggml_sycl_graph_get_key` hashes sampled nodes (first/mid/last, O(1));
  map keyed by it in `common.hpp`. Fixes draft-vs-verify wrong-reuse on a shared arena.
- (5b) small-batch oneMKL bypass: `use_mkl_direct` also true when `g_ggml_sycl_enable_graph &&
  src1_ncols <= 16` in `ggml_sycl.cpp` (~3462). Replaces oneDNN for graph-recorded small batches.

Already present locally (no port needed):
- (6) `MMID_MMVQ_MAX_TOKENS`: local uses `MMVQ_MAX_BATCH_SIZE=8` (`common.hpp:269`) with
  `ne12 <= MMVQ_MAX_BATCH_SIZE` and `ids->nb[1]`/`dst->nb[2]` token strides
  (`ggml-sycl.cpp` `mul_mat_id_mmvq_eligible`/`_fused`), plus ESIMD single-token
  `q_id_reorder_esimd`. Equivalent/better than A770's new env var.
- (3a) dense `MUL_MAT(gate/up)+GLU` fusion exists (`ggml_sycl_mul_mat_glu_fused`) and an
  ESIMD single-token MoE GLU (`q_id_reorder_esimd` + `esimd_dmmv_glu_policy` in `dmmv.cpp`).

(3b) NOT implementable by wiring: A770's `ggml_sycl_mul_mat_id_glu_fused` calls
`ggml_sycl_mul_mat_vec_q_id_glu_slm`, a **new fused kernel** (routed gate/up q8_1 MMVQ + GLU
in one launch). Local has no such kernel (grep: no `q_id_glu`/`moe_glu`), and the single-token
ESIMD kernel is per-expert-weight/per-dst, so fusing gate+up+GLU requires a new kernel. Status: requires new kernel, not porting.

(4) `DSV4_HC_POST` fusion: local `dsv4-hc.cpp` + op exist; needs only a diff/rebaseline, no port.

## 7. Risks / deviations to state up front
- No GPU in this environment → Phase B (build/compile) may be possible; Phase C (bench)
  needs a real 2×Xe2 host. If unavailable, plan stops at "built + correctness-only".
- Local refactor means the patch does **not** apply cleanly; "deviation: port/rebase"
  is expected, documented here.
- A770 is Qwen4/IQ2_XS/S + DSV4-specific; local models differ (GSQ-RCO, MTP,
  Qwen3.8/Qwen4). Optimizations that are architecture/format-specific (DSV4_HC, IQ2
  codebook) may not apply to the local model mix — verify per model.
- No cross-device SYCL all-reduce → multi-card perf is a layer/pipeline question,
  not a kernel question; A770 does not address it.

## 8. Build/correctness (executed) and go/no-go
Build: clean CMake configure with `ONEAPI_ROOT` sourced, `icpx` 2026.2.1, `-DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON -DGGML_SYCL_DNNL=ON`. Full build **GREEN**: `libggml-sycl.so`, `ggml-sycl.cpp.o` (my modified file), `llama-bench`, `llama-server`, `test-backend-ops` all built. `llama-bench --list-devices` confirms `GGML_SYCL_GRAPH=yes`, XMX support=yes.

Correctness: `test-backend-ops -b SYCL0` and `-b CPU` both abort at SYCL backend device enumeration (`ggml-sycl.cpp:715`, "No device of requested type available") because no `/dev/dri`/SYCL device is exposed in this shell. This is a **confirmed environmental blocker** (not a compile/link/logic failure): the binaries run and the SYCL backend initializes; kernel tests require a GPU. A full correctness run is feasible headlessly on a Xe2 host with `build/bin/test-backend-ops test -b SYCL0 -o ADD,MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT` and a greedy md5 check.

Go/no-go (reconciled):
- **Adopt (ready):** (5a) structural graph key + (5b) small-batch oneMKL bypass. Built, syntax-verified, low-risk (pointer+sampled-signature key; gate on graph flag).
- **Already present (no action):** (6) MMVQ batch cap/strides/ESIMD; (3a) dense `MUL_MAT+GLU` fusion + ESIMD MoE GLU; (4) DSV4_HC_POST (rebaseline only).
- **New-kernel, not porting (defer/design):** (3b) `mul_mat_id_glu_fused` needs a new fused `q_id_glu_slm` kernel (routed gate/up q8_1 MMVQ+GLU); local has no `q_id_glu/moe_glu`.
- **Conditional on model mix:** (1)/(2) IQ2_XS/S XMX+SLM path — valuable only if serving IQ2_XS/S; must re-tune tiles/GRF for B580 20-Xe (not A770 32-Xe).

Commit-identity note: worktree commit `96d09c0c1` authored `agent <agent@local>` (no user config in worktree). Not pushed; amend/author-fix to the owner's identity before any push.


## 9. Deviation note
- No `/dev/dri` in this shell: full SYCL build/link is green (headless); runtime kernel correctness
  and perf need a Xe2 host (confirmed blocker: SYCL device enum fails at ggml-sycl.cpp:715).
- (3b) needs a new fused kernel — documented, not faked.
- Worktree commit authored `agent@local` (identity mismatch) — not pushed.