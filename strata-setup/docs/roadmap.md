# Roadmap — dual-B580 (and beyond)

_Prioritized work items. Measured numbers and per-run evidence: `status.md` and
`QWEN4_35B_B580_RESULTS.md`. TDR specifics: `tdr-mitigation.md`. Prefill analysis:
`prefill-ceiling.md`._

## Where the rig stands (2026-12-06)

Qwen4-35B-A3B Compact, AOT `bmg_g21`, bench-gen 32, max-ctx 1024:

| mode | ctx | prefill tok/s | decode tok/s | VRAM/card |
|---|---:|---:|---:|---:|
| 1×B580 | 64 / 256 | 85.7 / 115.5 | 52.75 / 55.39 | 11.67 GiB |
| 2×B580 split 20 | 64 / 256 | 73.2 / 91.5 | 48.68 / 49.15 | 6.88 GiB |
| 2×B580 TP=2 | 64 / 256 | 70.4 / 82.1 | 36.94 / 37.43 | 8.21 GiB |

MTP (`--mtp ... --spec 2`) adds 1.56× (1-GPU) / 1.69× (2-GPU split) and stays lossless.

**Standing hardware limits:** no Level-Zero P2P; PCIe 4.0 x8 (dev0, 12.5 GB/s) vs x4 (dev1,
6.6 GB/s); 11.9 GiB usable VRAM/card; TDR `job_timeout_ms` 5000 ms; 35.4 % expert residency for
IQ3_XXS 72B. Software cannot lift the 50 tok/s decode / 2000 tok/s 64k-prefill targets on this
topology (proof: `B580_CEILING_AUDIT.md`).

## P0 — stability and correctness

| Item | Where | State |
|---|---|---|
| Drain timeout with retry/backoff instead of immediate failure | `verify.cpp` `release_gpu_waits` | open |
| VRAM headroom guard — refuse to load below a free-VRAM threshold | `weights.cpp` | open |
| Expert-cache eviction policy (LRU) | `expert_cache.cpp` | open |
| Blocking queue sync instead of polling on a lost device | `copy_queue.cpp` | open |
| Cross-device hand-off coherence: sys-scope stores + explicit device barrier + per-stage doorbell | see `tdr-mitigation.md` P3 | open |

These buy reliability, not throughput, but they gate any further multi-GPU work.

## P1 — capacity and throughput

| Item | Detail |
|---|---|
| Smaller-model packs | only `swift-iq3_xxs` (72B IQ3_XXS) is packed locally; Qwen3.5-0.8B/9B, gemma-4-E2B-it, LFM2.5-1.2B sit on disk unpacked. A 7–14B model fits fully in 12 GiB, which removes PCIe expert streaming entirely |
| Container image trim | `Containerfile.strata` builds an 86 GB image: multi-stage build, pin the Level-Zero driver version for Battlemage, keep `/health` |
| Adaptive prefill chunking | shrink chunks near the TDR budget (~3.5 s); path toward 1400 tok/s (`prefill-ceiling.md`) |
| MTP on 2-GPU | already faster than 1-GPU (94 vs 84 mtp_tps) because the drafter shares dev1 with stage1; keep the draft/verify path lossless |

## P2 — scaling beyond two cards

4× B580 (`PP=4` or `PP=2/DP=2`): quarters the per-card layer quota (12 layers each), lifts total
VRAM to ~45.3 GB and expert residency from ~35 % to >75 %, and replaces the x4 bottleneck with
symmetric x8 links. Needs: `run-strata-4gpu.sh` extended to `--gpu 0,1,2,3`
(`ONEAPI_DEVICE_SELECTOR=level_zero:0;level_zero:1;level_zero:2;level_zero:3`), a VRAM/layer
splitter that reads actual bus widths, and multi-card SLA profiles in the regression audit.
Blocker: hardware procurement and topology.

## Engine-level candidates (not executable without engine changes)

| Candidate | Expected impact | Blocker |
|---|---|---|
| True async DMA + compute overlap in the SYCL engine | medium for prefill, low-medium for decode | no overlap primitive in the SYCL port; the `STRATA_SPLIT_OVERLAP` flag is not in the shipped binary |
| PCIe-aware expert placement / hot-expert pinning | medium | needs per-expert hit/miss counters and a residency map |
| 2-bit bit-planes / pinned prompt reads | low-medium | fork features not ported (see `FORK_INTEGRATION.md`) |
| Hardware with P2P (PCIe 5.0 x16, NVLink, 24 GB+ cards) | high | procurement |

## Success criteria

| Metric | Target | Current |
|---|---|---|
| Decode (2-GPU split, Qwen4-35B Compact ctx64) | ≥ 45 tok/s | 48.68 tok/s (measured) |
| Prefill (2-GPU split, ctx256) | ≥ 90 tok/s | 91.5 tok/s (measured) |
| Verify-window stability | no device loss | 5 s TDR limit; mitigations in `tdr-mitigation.md` |
| VRAM free after load (1-GPU) | > 0 MiB | 11.67 / 11.93 GiB used — keep `STRATA_Q4_RESERVE_MIB` ≤ ~200 |

## Superseded

- The single-GPU fallback config (`--layer-split 24 --split-device 0`, `STRATA_PREFILL_MMQ=0`,
  `STRATA_WINDOW_SYNC=1`): those two env vars suppress throughput. Use the working profile in
  `tdr-mitigation.md` (P0).
- The "TP=2 is unavailable" premise: the SYCL port implements `--tp 2` with host-staged all-reduce
  and it is verified lossless (`QWEN4_35B_B580_RESULTS.md`).
