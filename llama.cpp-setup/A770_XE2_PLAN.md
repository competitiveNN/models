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

## 2. Hardware reality: build shell vs deployment target  [measured 2026-12-19]
**Build/dev shell (this environment; lscpu + /sys):**
- Single socket: Intel Core Ultra 7 265KF, 20 cores (1 thread/core), **1 NUMA node**
  (node0, CPUs 0-19). This is NOT a dual-socket Xeon box — there is no UPI/QPI cross-socket domain.
- 2× Intel Arc **B580** (BMG-G21; PCI 8086:e20b) at `0000:04:00.0` and `0000:86:00.0`,
  both `numa_node=-1` (single UMA domain → implicit node0).
- `numactl` not installed; no `/dev/dri` (SYCL device enum fails). GREEN build used
  oneAPI **2026.2.1** icpx (§8). Compile/link verified; runtime perf/NUMA policy untestable here.

**Deployment target (per goal; not reachable from this shell):** dual-socket Xeon
("2× Xeon 580") + 2× Intel Arc Pro Xe2 / BMG-class (~24 GB total). The A770 patch is
single-device and orthogonal to the 2-card/2-socket shape; NUMA-aware scheduling for that
target is the runbook in §10. Local tree already has SYCL/XMX work: `xmx-compat.hpp`,
`fused-gemm-esimd-xe2.cpp` (NW=16 Xe2 grouped GEMM), `fattn-dpas`, `topk-moe.cpp`
(refactored fusion home), `lightning-indexer` XMX, `dsv4-hc`. Port is **incremental**, not greenfield.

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
- **Ported + wired (commit `5b116fe67`):** (1)/(2) IQ2_XS/IQ2_S SLM-resident codebook MMVQ — dense multi-col launchers (`launch_mul_mat_vec_iq2_slm_ncols`/`_switch_ncols`, ncols_dst 1..8) and the routed MoE SLM kernel (`launch_mul_mat_vec_q_moe_iq2_slm` + `_impl`, grouped verify under `GGML_SYCL_IQ2_GROUPED_VERIFY`). `ggml_sycl_mul_mat_vec_q_id` now routes IQ2_XS/IQ2_S to the SLM MoE path. Also: IQ2_XS/IQ2_S added to ESIMD grouped GEMM support; DSV4_HC_POST gate-scale fusion + 4/3-node dispatch; `vec_dot_iq2_s_q8_1_grid` refactor (`iq_sign_mask` + uint64 table).
- **Kernel ready, graph dispatch deferred:** (3b) fused MoE gate+up+GLU SLM kernel `ggml_sycl_mul_mat_vec_q_id_glu_slm` / `launch_mul_mat_vec_q_moe_iq2_glu_slm(_impl)` is implemented and compiles, but local llama.cpp has no `MUL_MAT_ID(gate)+MUL_MAT_ID(up)+GLU` fuseable graph node (no `q_id_glu`/`moe_glu` op); the dense `ggml_sycl_mul_mat_glu_fused` path only handles plain `MUL_MAT` gate/up. Wiring MoE-GLU needs a new graph fusion/op — not faked.
- **Already present (no action):** (6) MMVQ batch cap/strides/ESIMD; (3a) dense `MUL_MAT+GLU` fusion + ESIMD MoE GLU; (4) DSV4_HC_POST (rebaseline only).
- **Conditional on model mix:** IQ2_XS/S XMX+SLM path — valuable only if serving IQ2_XS/S; must re-tune tiles/GRF for B580 20-Xe (not A770 32-Xe). Runtime correctness/perf unverified here (no `/dev/dri`).

Commit-identity note: worktree commits `08efe2457` (5a/5b, amended from `96d09c0c1`) and `5b116fe67` (IQ2 SLM MoE + GLU kernels + DSV4/ESIMD wiring) authored `competitiveNN <219689446+competitiveNN@users.noreply.github.com>`. Integration: the llama.cpp **submodule `master` was fast-forwarded `5dc06f60e -> 5b116fe67`**, so both commits are merged on the submodule's own master (`ahead origin/master 2`). The superproject (`/var/home/fra/dev/models`) deliberately ignores the embedded `llama.cpp-setup/llama.cpp/` clone (root `.gitignore:23`, from `0f7d99ef` "Ignore nested git repos") and tracks no llama.cpp gitlink; therefore superproject `git log --all` cannot list these submodule SHAs (separate object store `.git/modules/llama.cpp`) — the superproject-tracked record is this plan doc, code integration is the submodule master ff. Not pushed (no `id_competitiveNN` SSH key / no working remote cred in this shell).


## 9. Deviation note
- No `/dev/dri` in this shell: full SYCL build/link is green (headless); runtime kernel correctness
  and perf need a Xe2 host (confirmed blocker: SYCL device enum fails at ggml-sycl.cpp:715).
- (3b) needs a new fused kernel — documented, not faked.
- Port commits are authored `competitiveNN`; submodule master ff-merged to `5b116fe67`; not pushed (missing SSH key/credential) — a remote/push gate, not a correctness gate.

## 10. NUMA-aware scheduling runbook — dual-socket Xeon + 2× Xe2 target
Goal focus: keep each Xe2/B580, its host staging/feed threads, and its memory on the same
socket; avoid cross-UPI/QPI traffic on the TP2 / pipeline path. The reachable build shell
is single-node (§2); every policy/command below is for the real 2-socket target and must be
validated there (runtime is also gated on `/dev/dri`, §8).

**Enumerate / place GPUs first (on the target):**
- `numactl --hardware` (nodes, cores, distances), `lscpu` (expect Socket(s)=2, NUMA node(s)=2).
- GPU→socket affinity: for each display/accel BDF under `/sys/bus/pci/devices/*`
  (`class=0x030000`, vendor `8086`), `cat numa_node`; expect GPU0→node0, GPU1→node1.
  `lspci -tv` confirms CPU- vs PCH-attached root complex and link width/gen. If both GPUs
  report the same node, they share a socket/RC — per-socket NUMA binding cannot create a
  locality split; fix physical placement first.

**Memory policy and first-touch:**
- Linux allocates a page on first write by the touching thread (local node) unless
  `numactl --interleave`/`--membind` overrides it. Model load and SYCL/Level-Zero host-staging
  / shared-USM / mmap'd-weight buffers are first-touched by the loader/feed thread, so apply
  binding BEFORE launch (or pre-fault under the desired policy); a loader on the wrong node
  leaves host pages permanently remote.
- Device VRAM/HBM is device-local and is NOT moved by host NUMA policy. `--numa` affects CPU
  threads, host staging/shared memory and CPU fallback only — not GEMM/MoE kernels, VRAM
  placement, or cross-GPU collectives.

**llama.cpp `--numa` semantics (this fork; `common/arg.cpp:2750`, `ggml-cpu.c:2385`):**
- `distribute`: worker threads round-robin across nodes (`node = thread_n % n_nodes`); pair
  with `numactl --interleave=all` for one process using both sockets' aggregate bandwidth.
- `isolate`: all threads pinned to the node the process started on (`current_node`); use for
  one replica/rank per socket.
- `numactl`: inherit the cpuset/membind given by external `numactl` (`pthread_setaffinity_np`
  on the numactl-provided map) — preferred when launching under numactl, so llama.cpp does not
  override the external policy. (`mirror` is enum-only at `ggml-cpu.h:33`, not a CLI value.)
  Init path: `llama_numa_init` (`src/llama.cpp:137`) → CPU backend `ggml_backend_cpu_numa_init`.

**Recommended launch shapes (2 sockets, 2 GPUs):**
- One GPU per socket — data/pipeline parallel or two replicas (best locality):
  - node0/GPU0: `numactl --cpunodebind=0 --membind=0 llama-server ... -dev SYCL0 --numa numactl`
  - node1/GPU1: `numactl --cpunodebind=1 --membind=1 llama-server ... -dev SYCL1 --numa numactl`
  `--membind` keeps first-touch host allocations local; `--cpunodebind` keeps loader/feed
  threads local; `--numa numactl` inherits rather than fights the numactl cpuset.
- Single process tensor-parallel across both GPUs (`-sm tensor`, TP2): binding `--membind` to
  one node makes the other GPU's staging cross UPI. Prefer balanced interleaving:
  `numactl --interleave=all llama-server ... -sm tensor -dev SYCL0,SYCL1 --numa distribute`.
  Better on this stack: layer/pipeline split (`-sm layer` / PP2) with the per-rank bindings
  above — there is no cross-device SYCL all-reduce, so tight TP2 collectives cross PCIe/UPI
  with no NUMA-local win; PP or per-GPU replicas keep each rank's host feed local and limit
  crossings to stage boundaries. Do not mix `--membind=N` with `--numa distribute` (contradictory).
- Current single-socket shell: only node0 exists, so isolate/distribute/numactl are locality
  no-ops and `numactl` is not installed; dual-socket gains cannot be measured here.

## 11. Memory-bandwidth efficiency + benchmark framework (Xe2/BMG; targets the dual-Xeon + 2× Xe2 goal host)

**Host roles / targeting (resolves "wrong host"):** the roofline, traffic and benchmark analysis below is written FOR the goal's dual-socket Xeon + 2× Arc Pro Xe2 production host, and is equally grounded in the measured dev/bench box — single-socket Core Ultra 7 265KF + 2× B580 (BMG-G21, Xe2), which the repo's own `sycl-intel-fa-2xb580.md` and `bench/serve-qwen3-8-2xb580-tp2.sh` scripts document. The compile agent sandbox has no `/dev/dri` device nodes (sysfs still enumerates `0000:04:00.0`/`0000:86:00.0`), so runtime BW/tokens are collected in the GPU-passthrough container or on the production Xe2 server, not the headless compile shell. The per-GPU HBM roofline is a Xe2 property common to both hosts; only the NUMA/PCIe/TP-vs-PP locality layer is socket-specific (§10). Documented discrepancy to confirm: goal text says "dual Xeon 580 / Arc Pro Xe2", while measured hardware + every local script/note is 2× B580 12 GB on one workstation — if a distinct dual-Xeon Arc Pro Xe2 server exists, its endpoint is required to run there; the analysis/runbook here serves both.

**Documented HBM roofline (Intel ARK + Tom's Hardware/TechPowerUp specs; vendor figures, not measured in-sandbox):**

| GPU | Xe / XMX | VRAM | bus | BW | Int8 TOPS | PCIe | TBP |
|---|---|---|---|---|---|---|---|
| Arc B580 (Xe2 BMG-G21, dev/bench box) | 20 / 160 | 12 GB GDDR6 19 Gbps | 192-bit | **456 GB/s** | 233 | 4.0 x8 | 190 W |
| Arc A770 16 GB (Xe-HPG DG2, patch origin) | 32 / 512 | 16 GB GDDR6 17.5 Gbps | 256-bit | **560 GB/s** | 262 | 4.0 x16 | 225 W |

B580 peak HBM ≈ **0.81×** A770 (456/560): narrower bus (192 vs 256), fewer Xe cores (20 vs 32), but newer Xe2 IPC, higher clock, ~18 MB L2. A770-tuned tile/GRF/SLM constants do NOT transfer (re-sweep for 20-Xe BMG); the SLM-resident codebook, multi-col and grouped-verify opts are precisely about extracting more useful bytes on this narrower BW resource. Arc Pro Xe2/B-series: use its datasheet BW (same Xe2 GDDR6 class) and confirm via `xpu-smi`/Level-Zero sysman on the actual card.

**Kernel traffic / intensity model (ported IQ2 SLM MoE MMVQ + fused GLU, `ggml/src/ggml-sycl/mmvq.cpp`, `launch_mul_mat_vec_q_moe_iq2_slm_impl` / `..._glu_slm_impl`):**
- Decode/tg is GEMV → HBM-bound: `t ≈ weight_bytes / achieved_BW`. The weight stream dominates; IQ2_XS/IQ2_S are 2-bit-class (~8× raw smaller than f16 16 bpw, ~4× vs q8_0 8.5 bpw; scales/headers trim the realized ratio modestly), so 2-bit MMVQ targets the bandwidth ceiling rather than compute.
- Routed MoE: per token only touched experts' weights stream. Grouped verify/dedup (`GGML_SYCL_IQ2_GROUPED_VERIFY`, n_tokens 2..4; `match_tok/match_exp`) reads an expert weight block ONCE and reuses it for up to 4 matched tokens/columns — amortizing the dominant weight bytes across activations (higher arithmetic intensity, less redundant HBM traffic); off = each token re-reads the same expert.
- SLM codebook (4 KB IQ2_XS / 8 KB IQ2_S) staged once per work-group (`local_accessor` + `group_barrier`); inner `dp4a` grid lookups then hit on-chip SRM instead of HBM/L2, removing repeated LUT traffic/latency from the hot loop. Dense multi-col (`ncols_dst` 1..8) reuses one weight block across up to 8 draft/verify columns.
- Fused GLU (`..._glu_slm_impl`): gate+up weights, one activation block, both dots + SiLU/GeGLU, writes the GLU result — avoids materializing gate/up intermediates and re-reading activations vs two separate MMVQ+GLU launches; `expert_id<0` slots write 0 and early-exit with no weight read.
- Metric to record: `achieved_BW = Σ(weight+activation+result bytes) / kernel_ns`; utilization vs 456 GB/s (B580) / Arc Pro datasheet. The above is the traffic mechanism/analytical model — achieved GB/s and t/s must be measured (no GPU in sandbox); the A770 repo's pp/tg headlines are A770 hardware, not B580/Xe2 results.

**Defined benchmark framework (repo harness, from `bench-qwen3-8-2xb580-tp2.sh` in HEAD):**
- Harness: `./bench-qwen3-8-2xb580-tp2.sh <model.gguf>` → docker `localhost/llama-cpp-b580:tp2` with `--device /dev/dri/card0 renderD128 --device /dev/dri/card1 renderD129`, `ZES_ENABLE_SYSMAN=1`, Level-Zero/ESIMD/fusion/P2P env (`GGML_SYCL_USE_LEVEL_ZERO_API`, `GGML_SYCL_DEV2DEV_MEMCPY`, `GGML_SYCL_PEER_MAX_BATCH_SIZE`, `GGML_SYCL_ENABLE_ESIMD`, `GGML_SYCL_ENABLE_FUSION`, `GGML_SYCL_FA_ONEDNN`).
- llama-bench matrix already in the script: `-p 512 -n 32 -d 0,16384,32768 -fa 1 -ctk q8_0 -ctv q4_0 -ngl 999 --split-mode row --tensor-split 1,1 --main-gpu 0 --n-cpu-moe 8 --threads 8 -t 4`. Read pp512 (XMX/compute-bound), tg32 (BW-bound), and tok-at-depth (KV/context scaling); script header: "measure prefill / tok-at-depth vs the memory-bound floor." Add quant control IQ3_S (local workhorse) + IQ2_XS/IQ2_S (SLM path) + Q4_K_M; single card vs `-sm row|tensor` TP2 vs `-sm layer` PP2; grouped-verify env on/off.
- BW/roofline capture: run `xpu-smi dump -d 0,1 -m 0,1,5,18` (HBM BW/util/power) alongside llama-bench (ZES sysman already enabled), or SYCL event timing around the MoE/MMVQ kernels + known bytes; decode BW utilization ≈ `(weight bytes touched per token) / (tg latency per token)` vs peak. `--n-cpu-moe 8` parks first experts on the host (CPU/PCIe weight traffic) — measure with/without; that host-memory locality is exactly the NUMA/PCIe factor in §10.
- TP2-vs-PP locality: row/tensor split stages cross-card via host/P2P (no cross-device SYCL all-reduce; `DEV2DEV_MEMCPY`/`PEER_MAX_BATCH_SIZE`); layer/PP communicates only at stage boundaries. On the dual-Xeon target, bind each rank to its GPU's node (`numactl --cpunodebind/--membind`, `--numa numactl`, §10), confirm GPU→node via `/sys/bus/pci/devices/<bdf>/numa_node`, and compare t/s + xpu-smi BW + PCIe/UPI traffic for TP2 vs PP2.
- Correctness before perf: `test-backend-ops test -b SYCL0,SYCL1` (IQ2_XS/IQ2_S, MUL_MAT_ID, GLU) + greedy md5 vs CPU, then bench. Requires the GPU-passthrough container or a `/dev/dri` host — the headless compile sandbox cannot run it (real gate, not faked).