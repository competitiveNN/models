# Fork integration — disposition and portability

_Scope: the six requested community forks plus `nicejunjie/Strata-rdna3` (origin of the
"5000+ tok/s prefill / 80+ tok/s decode" claim, measured on 2× AMD RX 7900 XTX — see
`PERFORMANCE_CLAIM_VERIFICATION.md`). Method: README/docs/benchmark inspection at `main`,
cross-checked against the local SYCL port (`strata-src/engine/src/q4lite/sycl/port`) and this
host's limits (2× B580 12 GiB, PCIe 4.0 x8/x4, no Level-Zero P2P, TDR 5000 ms)._

## Disposition

| Fork | Candidate | Disposition | Reason |
|---|---|---|---|
| XeStrata | `STRATA_PREFILL_MMQ=1` int8 XMX expert path; `IGC_EnableGEPSimplification=0`; `--prefill auto:8192`; `--pipeline-windows 2` | **Integrated** in `scripts/prod/deploy.sh` | exact-output; measured +12–21 % prefill on B70; already in the local engine |
| XeStrata | `XESTRATA_HANDOFF_PIPE=1` (8-piece split handoff) | deferred | needs engine-side support absent from the SYCL port |
| XeMaya | pinned prompt reads, tier-fill batching, prompt-keep slots | deferred (design) | CUDA file-cache hooks (`cudaHostRegister`) have no Level-Zero equivalent; host-side concept noted for expert streaming |
| Xolotl | prompt-tail/checkpoint-tail conversation caching; K-miss tier admission; n-gram draft chain | deferred (design) | portable host-side logic, but needs engine changes; no local model support for the n-gram chain |
| Basalt | pool-worker autotune; host-snapshot warm resume; `--kv-resident` | partially integrated (`--pool-workers 20`, `--kv int8` + resident window) | warm resume needs server-side snapshot support |
| Basalt | per-layer split overlap (`STRATA_SPLIT_OVERLAP`) | **tested, rejected** | measured worse decode (8.4 vs 10.2 tok/s): Level-Zero queue sync overhead on Battlemage; flag not present in the shipped binary |
| Strata-HotRod | conversation-cache reuse / co-prefill | already present (`--conversation-cache-*`) | exact-output |
| pancake-strata | ECAP (`STRATA_VERIFY_ECAP`) | **rejected** | lossy (−3 pts task gate); needs token-forcing + task gates first |
| pancake-strata | arena + `STRATA_ADAPT_OVERLAP=1` | **rejected on this rig** | overlap regresses on non-P2P `xe` (sync storms); arena THP unsupported by the SYCL USM path |
| kervia-Strata | multi-request batching (`--batch N`, `--slots N`) | tested, rejected for single-stream | aggregate scales (~119 tok/s at `--parallel 8`), but per-request decode regresses 15–25 % from expert-cache eviction contention |
| Strata-rdna3 | TP=2 (`--tensor-parallel`, `STRATA_TP_PREFILL`) | **reference only as source code; the pattern is implemented locally** | its kernels are CUDA/HIP, but expert-sharded TP with host-staged all-reduce is implemented in the local SYCL port (`--tp 2 --device2 1`) and verified lossless |
| strata-5090-4070 | `--prefill-main` (single card ingests the whole prompt via host staging) | **not portable** | needs session-copy/pinned host-path rework; on 2× B580 without P2P it saturates one bus and triggers the TDR watchdog |

## TP=2 vs layer split on this rig (verified 2026-12-06)

Qwen4-35B-A3B Compact, AOT `bmg_g21`, bench-gen 32, max-ctx 1024 (`QWEN4_35B_B580_RESULTS.md`):

| mode | ctx | prefill tok/s | decode tok/s | VRAM/card | note |
|---|---:|---:|---:|---:|---|
| 1×B580 | 64 / 256 | 85.7 / 115.5 | 52.75 / 55.39 | 11.67 GiB | fastest |
| 2×B580 split 20 | 64 / 256 | 73.2 / 91.5 | 48.68 / 49.15 | 6.88 GiB | sequential pipeline; best 2-GPU throughput |
| 2×B580 TP=2 | 64 / 256 | 70.4 / 82.1 | 36.94 / 37.43 | 8.21 GiB | lossless, host-staged all-reduce; VRAM-capacity mode |

TP=2 is ~30 % slower than 1-GPU and ~25 % slower than the layer split: there is no P2P, so the
per-layer `I.ye` all-reduce (320 KiB/layer at decode) crosses PCIe via a pinned host buffer and is
pinned by the x4 card. The layer split moves only `h` (32 KiB/token), i.e. ~5 µs/token — negligible.
Both 2-GPU modes are **VRAM-capacity features, not throughput features** on this rig.

## Hardware limits behind the disposition

| limit | verification | value |
|---|---|---|
| PCIe dev0 | sysfs bridge | PCIe 4.0 x8 — 12.49 GB/s H2D / 12.54 GB/s D2H |
| PCIe dev1 | sysfs bridge | PCIe 4.0 x4 — 6.55 / 6.56 GB/s |
| cross-device exchange | host-staged | 8.68 GB/s effective (pinned by the x4 card) |
| peer access | `zeDeviceCanAccessPeer()` | **NO** (both directions) |
| TDR | `job_timeout_ms` | 5000 ms |
| expert residency (IQ3_XXS 72B) | engine log | 8698/24576 = 35.4 % |

## License note

XeStrata/XeMaya are LGPL-3.0-or-later; Strata upstream is MIT. Any code extraction (not just
flags) needs file-level provenance review. This integration is **configuration only** — no code copied.

## Verification

`tests/test_prod_deployment.py` asserts the deployed config contains the integrated flags and
excludes ECAP/overlap. Benchmarks live under `runs/prod/`. Engine-level results and constraints:
`QWEN4_35B_B580_RESULTS.md`.
