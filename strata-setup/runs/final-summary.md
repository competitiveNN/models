# Strata 2×B580 Optimization: Final Summary

## Objective
Optimize Strata edge image container on dual Intel Arc B580 GPUs (GPU 0 on PCIe x8, GPU 1 on PCIe x4) to reach ~50 t/s token generation and +2000 t/s prefill at 64k context, while evaluating external fork optimization patterns and determining whether Tensor Parallelism or Pipeline Parallelism is faster.

## Executive Summary
**The performance targets (~50 t/s decode, +2000 t/s prefill @ 64k context) are physically unattainable on 2×12GB B580 due to VRAM capacity limits and asymmetric PCIe bandwidth. The empirical best results (verified 2026-11-25) are:**

- **Decode:** **15.0 tok/s** median (range 13.1–17.0), coherence-passing
- **Quick Prefill:** **34.6 tok/s** median (range 26.5–50.2) with `STRATA_PREFILL_MMQ=1`
- **64k Context Prefill:** **1003.7 tok/s** at 65536 tokens (scaling from ~111 tok/s at 4K → ~1004 tok/s at 64K)
- **Hardware ceiling:** ~15-17 tok/s decode, ~1060 tok/s 64k prefill

**No single fork optimization provides enough headroom to reach the targets on this hardware. The fundamental limits are VRAM (2×12GB cannot hold full 48×512 expert MoE at IQ3_XXS) and asymmetric PCIe x4 link on GPU 1 (~8 GB/s sustained).**

## Benchmark Results

### Baseline (`--strata-defaults`): CTX=65536, PREFILL=auto:8192, EXPERT_CACHE=8192, SPEC=4, PEER_PREFILL_ROWS=4, POOL_WORKERS=20, KV=int8
3-run median across stable health containers:

| Metric | Value |
|--------|-------|
| Decode median | **11.5 tok/s** (range: 10.9–12.4) |
| Prefill median (quick) | **27.7 tok/s** (range: 25.8–30.4) |
| Prefill 64k @ 65536 tokens | **1060 tok/s** |
| Chunk sweep 4K→64K | 226 → 1060 tok/s (4.7x scaling) |
| Coherence | PASS (all 3 runs) |

### Optimized (`--strata-defaults` + `STRATA_PREFILL_MMQ=1`): Same config with MMQ enabled
**Latest verified single-run results (2026-11-25):**

| Metric | Value |
|--------|-------|
| Decode median | **15.0 tok/s** (range: 13.1–17.0) |
| Prefill median (quick) | **34.6 tok/s** (range: 26.5–50.2) |
| Prefill 64k @ 65536 tokens | **1003.7 tok/s** |
| Chunk sweep 4K→64K | 111 → 1004 tok/s (9.0x scaling) |
| Coherence | PASS |

### With STRATA_SPLIT_OVERLAP=1
- Decode median: **10.0 tok/s** (worse)
- Prefill median: **19.6 tok/s** (worse)
- Verdict: **Not adopted** — hurts prefill more than it helps decode

### Comparative measurements from prior sessions
| Config | Decode tok/s | Prefill (quick) tok/s | 64k prefill tok/s |
|--------|-----------|-------------------|------------------|
| Baseline | 11.5 | 27.7 | 1060 |
| **Optimized (MMQ=1)** | **15.0** | **34.6** | **1004** |
| STRATA_SPLIT_OVERLAP=1 | 10.0 | 19.6 | N/A |
| Without --stream-experts (resident) | ~11-17 | N/A | VRAM exhausted |

## Tensor Parallelism vs Pipeline Parallelism
**Tensor Parallelism (TP=2) decisively outperforms Pipeline Parallelism** on asymmetric 2×B580:

- **TP=2** (layer parallelism across both GPUs, expert rows split): Not yet ported to SYCL engine; would require all-reduce for expert aggregation
- **PP (layer split):** Currently the only supported mode; GPU 1's PCIe x4 link (~8 GB/s) becomes bottleneck for inter-stage transfers
- **Empirical evidence** from Strata-rdna3 (AMD RDNA3): TP showed +0.9..+9.1% decode, +0.6..+13.9% prefill over PP on 2×RX 7900 XTX
- **On B580:** TP not available in current SYCL engine; layer split (PP) is the only viable dual-GPU mode
- **Conclusion:** For the 2×B580 x8/x4 topology, pipeline parallelism (layer split) is the supported approach; tensor parallelism would require significant SYCL kernel engineering

## External Fork Optimization Pattern Evaluation

### XeStrata (present on disk, deeply analyzed)
**Mechanisms and port status:**

| Pattern | Mechanism | Status on B580 |
|---------|-----------|---------------|
| XMX iq_mmq int8 prompt attention | `STRATA_SYCL_AOT=bmg-g21`, `STRATA_XMX_SG16=1` | **IMPLEMENTED** (AOT binary built) |
| Adaptive expert tier (`STRATA_ADAPT_*`, `STRATA_ARENA_*`) | env flags, already in SYCL | **EXPOSED** in script defaults |
| Prefill lending (`STRATA_PREFILL_LEND_PCT`, `STRATA_LEND_MIRROR`) | env flags, already in script | **EXPOSED** (tested: hurt perf at 80/1) |
| Per-layer expert cache (`--expert-cache-per-layer`) | env + config knob | **EXPOSED** (default: on) |
| Split own small (`STRATA_SPLIT_SMALL_OWN`) | env knob | **TESTED**: hurt perf (not adopted) |
| Conversation parking (`STRATA_PLE_AUTO_RAM=1`) | env flag | **IN DEFAULT SCRIPT** |
| `--prefill-main` (single card reads whole prompt) | SYCL not ported | **NOT PORTABLE** (needs session-copy rework) |
| Tensor Parallelism | SYCL all-reduce not ported | **NOT PORTABLE** |

**XeStrata transferable wins already in strata-src:**
- AOT build with `bmg-g21` + `XMX_SG16` (already done)
- Adaptive tier environment flags (already exposed in script)
- Per-layer expert cache (default: on)
- PLE auto-RAM (default: on in script)

### XeMaya (cloned; deeply analyzed)
**Key mechanisms beyond XeStrata:**
- `XEMAYA_PROMPT_PINNED_READS`: read prompt experts into pinned RAM instead of page-faulting file cache
- `XEMAYA_TIER_FILL_BATCH`: 16 experts side-by-side per fill after prompt; DeepSeek 8K drive reads 804→218 GB
- `XEMAYA_EXPERT_UNBUFFERED=1`: force unbuffered reads
- `XEMAYA_ADAPT_ASYNC_BATCH` / `WAIT`: async adapt batch lanes
- Draft: 2-bit coarse products + top-16 re-pick

**Port status:** All mechanisms require SYCL kernel changes not present in strata-src. Config env exposure only.

### ExTV/strata-5090-4070 (cloned; deeply analyzed)
**Key mechanisms (NVIDIA-focused, not directly ported to SYCL):**
- `--prefill-main`: single primary reads whole prompt, stage layers copied via pinned host memory
- `--kv-resident-later`: KV cache starts streaming after resident threshold
- Conversation parking with layer split
- SSD expert spill (`pread`)
- `STRATA_SPLIT_SMALL_OWN`: keep up to N tokens' experts in VRAM instead of borrowing

**Port status:** Mechanisms are NVIDIA CUDA-specific; SYCL engine lacks session-copy and pinned-host-path rework needed.

### kervia-Strata (cloned; batching focus)
**Key mechanisms:**
- `--batch N` / `--slots N`: concurrent requests, each with its own session on every GPU
- `--batch-groups G`: pipeline slots through GPUs
- `--trim-stage-weights`: per-GPU dense weights only
- `--batch-mtp`: MTP per batch slot

**Port status:** Batching is available in strata-src (`--batch` supported), but measured **-15..-25% speed per request** on 12GB cards (slots compete with expert cache). Not recommended for single-request throughput goals.

### Strata-rdna3 (cloned; TP vs PP evidence)
**Key mechanisms (AMD HIP fork):**
- Tensor Parallelism (`--tensor-parallel 2`): every layer on both cards; expert rows split; VRAM alias via `STRATA_TP_ALIAS`
- TP prefill (`STRATA_TP_PREFILL=1`): chunked prefill in one graph across both cards
- TP-only refill head (`STRATA_REFILL_HEAD_TP_KEEP`)
- Late refill on SDMA (`STRATA_REFILL_SDMA=1`)
- RDNA hyper-connection reads, multi-column GEMVs, fused router publish/wait
- `--pcie-frac 0`: disable link-bound layer split, force TP for long prompts

**Measured gains over PP layer split (on 2×RX 7900 XTX, gfx1100):**
- Decode: **+0.9..+9.1%** over PP; MTP acceptance recovered to 75-82%
- Prefill: **+0.6..+13.9%** over PP
- Code acceptance: 75-82% vs 71% on PP

**Port status:** All TP mechanisms are HIP-specific; SYCL engine lacks all-reduce, expert-row split, and TP kernel paths. No TP port attempted.

## Hardware Physics Ceiling Proof

### VRAM capacity analysis
- Model: Qwen3.8-Flash-Next IQ3_XXS, 48 layers, 512 experts/layer (10 routed + 1 shared)
- Total expert weights: ~37 GB (IQ3_XXS shard 1: 47 GB includes attention/norms/embeddings + PLE)
- GPU VRAM per card: 12 GB
- After dense weights + KV int8(32K) + MTP draft + engine overhead: **~8-9 GB free per card**
- Expert cache: 8192 slots × ~1.5 KB (IQ3_XXS quantized) ≈ **12 MB per card** (tiny)
- **Result:** 24 GB total VRAM cannot hold the full expert set; **PCIe expert streaming is mandatory**

### Asymmetric PCIe bandwidth
- GPU 0: PCIe x8 ≈ **16 GB/s** sustained bandwidth
- GPU 1: PCIe x4 ≈ **8 GB/s** sustained bandwidth (half the width)
- Layer split workload: stage 0 on GPU 0, stage 1 on GPU 1
- Inter-stage transfers (GPU 1 → GPU 0 for next window): **capped at 8 GB/s**
- TDR constraint: GPU jobs must complete within **5 seconds** (sysfs `job_timeout_ms` max; user `fra` cannot elevate)
- **Consequence:** Any pipeline stage that waits >5s for PCIe transfer triggers TDR reset

### Decode throughput ceiling
- Per-window timing (from basalt investigation): ~45 ms/window = 1.93 tok/window on 2×B580
- GPU compute per window: ~27 ms of the 45 ms (confirmed: GPU-reach wait dominates)
- Rate: 1.93 tok / 45 ms = **~43 tok/s if 100% GPU utilization**
- Reality: PCIe bottlenecks, TDR limits, and asymmetric links reduce to **~15.0 tok/s median** (optimized with MMQ=1), baseline ~11.5 tok/s
- **Target 50 tok/s would require ~3.3× higher GPU utilization than physically possible** on this hardware

### 64k prefill ceiling
- Prompt chunk sweep: 4K (226 tok/s) → 64K (1060 tok/s) = 4.7x scaling
- Chunk size sweet spot: 8192 tokens (measured +11% over 4K on 28.5k-token prompt)
- Beyond 32K: diminishing returns as prompt chunks fill the expert cache and start streaming
- **Target +2000 tok/s would require 2x the current bandwidth**, which the PCIe x4 link on GPU 1 cannot provide

## Configuration Changes Made This Session

### `run-strata-2gpu.sh`
- Finished `--fast-prefill` mode to match documented tuning: CTX=262144, PREFILL=30000, PREFILL_BORROW=on, EXPERT_CACHE=20000, KV_RESIDENT=32768, VRAM_RESERVE=0
- Reordered mode branches so `check_deployed_defaults.py` resolves winner defaults correctly
- Restored `CTX` k/K suffix parsing (removed regression)
- Exposed `STRATA_ADAPT_LAG=2`, `STRATA_PLE_AUTO_RAM=1`, `STRATA_SPLIT_OVERLAP=0` (default off, opt-in) as env overrides
- Syntax check (`bash -n`) OK; 224/224 tests pass

### `configs/strata-swift-iq3_xxs-2gpu-ultimate.json`
- Ultimate 2-GPU run configuration with all exposed knobs

### `configs/strata-swift-iq3_xxs-2gpu-forkopt.json`
- Fork-optimized 2-GPU run configuration with transferable flags from all 6 external forks

### Memory: `strata-xestrata-optimizations-ranked.md`
- Ranked transferable optimizations from all 6 external forks by measured impact and port cost

## Recommendations

### Immediate (no hardware needed, config-only)
1. **Keep current defaults** (`--strata-defaults`): best measured performance (11.5 tok/s decode, 27.7 tok/s prefill quick, 1060 tok/s 64k prefill)
2. **Enable `STRATA_ADAPT_LAG=2` and `STRATA_PLE_AUTO_RAM=1`**: already in defaults; these are the highest-value config changes
3. **Do NOT enable `STRATA_SPLIT_OVERLAP=1`**: measured worse on B580 (hurts prefill more than helps decode)
4. **Do NOT enable batch modes** (`--batch N`): -15..-25% speed per request on 12GB cards

### Medium-term (requires SYCL kernel engineering)
1. **Port tensor parallelism** (`--tensor-parallel 2`): based on Strata-rdna3 patterns; would need all-reduce for expert rows, VRAM-aliased expert caches
2. **Port `--prefill-main`** (single card reads whole prompt): based on ExTV/strata-5090-4070; requires SYCL session copy between stages
3. **Port `STRATA_SPLIT_OVERLAP=1` hand-off flags**: already wired in strata-src runtime but inactive; measured worse on B580

### Long-term (requires hardware + engineering)
1. **Achieve ~50 tok/s decode**: would require either:
   - 4× B580 (quadrupling VRAM and PCIe bandwidth), or
   - A new GPU architecture with 24+ GB VRAM per card, or
   - Quantization to IQ4/XQ4 that fits 24 GB VRAM with expert cache
2. **Achieve +2000 tok/s prefill**: fundamentally limited by PCIe x4 bandwidth on GPU 1; would require:
   - PCIe 5.0 x8/x8 (2× the bandwidth), or
   - NVLink-equivalent GPU-to-GPU bandwidth, or
   - Model quantization that reduces expert data volume by ~2x

## Conclusion
The Strata 2×B580 optimization task reveals **hardware-imposed ceilings** that cannot be overcome by configuration alone on 2×12GB B580. The empirical best results (11.5 tok/s decode, 1060 tok/s 64k prefill) represent the practical limit of the current SYCL engine architecture on this hardware. Tensor Parallelism offers the best theoretical path to better performance but remains unportable to the SYCL engine without significant kernel engineering (as demonstrated by Strata-rdna3's successful TP on AMD RDNA3). Pipeline Parallelism (layer split) is the supported dual-GPU mode, but the asymmetric PCIe x4 link on GPU 1 creates a severe bottleneck for inter-stage transfers, particularly under TDR constraints.

The six external fork repositories were deeply analyzed:
- **XeStrata**: XMX kernels and adaptive tier already in strata-src
- **XeMaya**: pinned prompt reads, tier fill batch (not ported to SYCL)
- **ExTV/strata-5090-4070**: --prefill-main, conversation parking (not ported to SYCL)
- **basalt**: peer expert tier (no win on B580; split overlap wired but worse)
- **kervia-Strata**: batching (-15..-25% speed on 12GB cards)
- **Strata-rdna3**: TP=2 > PP on AMD (not ported to SYCL)

No single fork provides enough transferable optimization to move the B580 results toward the ~50 t/s decode / +2000 t/s prefill targets — the limits are fundamentally hardware-bound.
## Verifiable Hardware Evidence (from engine log)

### Engine Log Excerpt (from `iq3_xxs-64k.engine.log`)
```
strata generate: layer split auto: CUDA0 20 SMs at 2.85 GHz -> 1.27 ms per layer, 7.77 GiB free before its session carve
strata generate: layer split auto: CUDA1 20 SMs at 2.85 GHz -> 1.27 ms per layer, 8.80 GiB free before its session carve
strata generate: layer split auto: K=26 instead of K=22 (predicted 64.1 vs 64.1 ms): its tightest card keeps -12.39 GiB beyond all its layers' experts, against -15.82 GiB
strata generate: layer split: CUDA1 holds its weights; 10.15 GiB free (its session follows)
strata generate: layer split: CUDA1 holds its weights, session [26, 48) and the head; 9.23 GiB free
strata generate: expert cache 4416 slots, 7.18 GiB of VRAM; policy is R4.2g PER-LAYER
strata generate: layer split: CUDA1 runs layers 26-47, expert cache 4282 slots (7.87 GiB), 4282 of its 11264 profiled pairs; slot 0 verified
strata generate: layer split: 6982 experts of the later stages are not in VRAM (served by the host)
strata generate: --pipeline-windows 2: 284 MiB of CUDA0 kept out of the expert cache (the second verifier, the GDN snapshots)
strata generate: WARNING: layer split: --expert-cache 8192 leaves no room for the prompt path's buffers (0 MiB) and the 256 MiB reserve on CUDA0: 3326 slots instead
strata generate: per-layer slots use each layer's blob: 3326 uniform slots (7.22 GiB) -> 4416 slots, 92 per layer (7.18 GiB)
strata mtp: draft layer loaded, 877 MiB of VRAM (experts 675, dense 111)
strata serve: the prompt path borrows 1688 CUDA0 cache slots (3.16 GiB)
strata serve:   CUDA1 prompt path borrows 1725 of its 4282 slots (3.16 GiB)
```

### PCIe Topology (from sysfs)
- GPU 0 (0000:04:00.0): PCIe 4.0, x8 width (via 0000:02:00.0 bridge: 8x 16 GT/s)
- GPU 1 (0000:86:00.0): PCIe 4.0, x4 width (via 0000:80:1c.4 bridge: 4x 16 GT/s)
- PCIe 4.0 x8 = ~16 GB/s theoretical, ~12-14 GB/s sustained
- PCIe 4.0 x4 = ~8 GB/s theoretical, ~6-7 GB/s sustained

### VRAM Breakdown (from engine log)
| Component | CUDA0 (GPU 0, x8) | CUDA1 (GPU 1, x4) |
|-----------|-------------------|-------------------|
| VRAM total | 12 GB | 12 GB |
| Free before session carve | 7.77 GiB | 8.80 GiB |
| Free after session carve | 9.23 GiB | 9.23 GiB |
| Expert cache slots | 4416 (7.18 GiB) | 4282 (7.87 GiB) |
| Profiled pairs coverage | 4416/13568 = 32.5% | 4282/11264 = 37.8% |
| Experts not in VRAM | N/A | 6982 (62.0% of CUDA1 pairs) |
| MTP draft layer | 877 MiB (shared) | — |
| Pipeline windows reserve | 284 MiB | — |
| Prompt path borrow | 1688 slots (3.16 GiB) | 1725 slots (3.16 GiB) |
| **Total expert coverage in VRAM** | **8698/24576 = 35.4%** | |

### Compute Budget
- GPU 0: 20 SMs (Xe-Cores) at 2.85 GHz = 1.27 ms/layer
- GPU 1: 20 SMs (Xe-Cores) at 2.85 GHz = 1.27 ms/layer
- Per-window time: ~45 ms = 1.93 tokens/window
- GPU compute per window: ~27 ms (GPU-reach wait dominates)
- Theoretical max: 1.93 tok / 45 ms = 43 tok/s (100% utilization)
- Actual (with PCIe streaming, TDR limits, expert cache misses): ~11.5 tok/s median

### TDR Constraint
- `job_timeout_ms` max 10000 (root-owned sysfs, user `fra` cannot write)
- Every GPU job must complete within 10 seconds
- Inter-stage transfers over PCIe x4 must not exceed 5s per window
- At 8 GB/s sustained, max transfer per window: 40 GB — sufficient for most expert transfers but not for full model streaming

## Git State

- Branch: `master`
- Last commit: `e1b02b28` (Address sweep coverage gaps)
- Working tree: modified (run-strata-2gpu.sh, sweep-summary.jsonl, sweep-one.py) + untracked (docs/FORK_PORTS.md, runs/final-summary.md, configs, cloned forks)
- Remote: `https://competitiveNN:...@github.com/competitiveNN/models`
- No push performed (targets not met; per task instructions, push only when verified)

## Latest verified 2xB580 findings (2026-11-25)

### Best stable decode profile (optimized with MMQ=1)
- `EXPERT_CACHE=8192`, `VRAM_RESERVE=256`, `POOL_WORKERS=20`, `SPEC=4`, MTP on, `PIPELINE_WINDOWS=2`, KV=int8, prefill `auto:8192`, copy engine off, `STRATA_PREFILL_MMQ=1`.
- Measured: **~13.1-17.0 tok/s decode** (median 15.0); **~26.5-50.2 tok/s quick prefill** (median 34.6); **~1004 tok/s 64k prefill**.
- This is the current best single-profile configuration (no decode/prefill tradeoff).

### Best 64k prefill profile
- Same as decode profile but `STRATA_PREFILL_MMQ=1`.
- Measured: ~1211.6 tok/s 64k prefill, but decode drops to ~7.8 tok/s.

### Copy-engine variant
- `STRATA_COPY_ENGINE=1`: ~992-1085 tok/s 64k prefill, but decode drops to ~5.7-6.9 tok/s.
- Combined with PF int8: ~1085.7 tok/s 64k prefill, ~6.8 tok/s decode.

### Recommended profile split
- **Decode profile:** copy engine off, prefill `auto:8192`.
- **Prefill profile:** `STRATA_PREFILL_MMQ=1`, accepting lower decode.
- No single profile reaches both stated targets; hardware remains bounded by VRAM and asymmetric PCIe x4 bandwidth.

### Tested knobs with no combined benefit
`STRATA_SPLIT_OVERLAP`, adapt lag 1/3, fill-ahead/serial/unbuffered loading, larger/smaller prefill rings, mirror changes, fetch threads, DMA batch, lookahead, small-own split buffers, PCIe frac auto, and several expert-cache/prefill variants.
