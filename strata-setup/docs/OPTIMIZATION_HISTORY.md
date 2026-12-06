# Optimization history — dual B580 (2026-11-25 … 2026-12-06)

Archival synthesis of the tuning cycles that produced the current defaults.
Authoritative current numbers: `status.md` and `QWEN4_35B_B580_RESULTS.md`.

## Sweep (IQ3_XXS, 26 of 243 configurations)

Winner: `r3-spec4-ec8192-pw2-ppr4-pool20-int8` — decode 12.4 tok/s vs 11.9 baseline,
prefill 31.4 vs 22.9 tok/s, coherence pass. Local optimality verified: all 10 single-knob
neighbours are strictly worse on at least one metric. Warm repeats: winner decode median 13.2
(stdev 2.53, n=10), prefill 31.55 (stdev 4.33, n=10).

## Tuning profiles tried (IQ3_XXS, 2×B580, PP=2)

| profile | flags | decode tok/s | 64k prefill tok/s | notes |
|---|---|---:|---:|---|
| baseline | strata-defaults | 11.5 | 1060 | |
| + `STRATA_PREFILL_MMQ=1` | (above) | 15.0 | 1004 | best single profile |
| MMQ + copy engine 1 | (above) | 5.7–6.9 | 992–1085 | decode tax |
| split overlap (`STRATA_SPLIT_OVERLAP=1`) | | 10.0 | 19.6 | rejected (worse) |
| kernel-fused-max | `PREFILL_RING=1024`, `STAGER_RING=256`, `EXPERT_CACHE=24576`, `PREFILL=49152` | 15.5 | 999.3 | rock-solid single-stream |
| hyper-max | `--kv int4`, `EXPERT_CACHE=20480`, `PREFILL_RING=256` | 15.3 | 975.5 | |
| ultra-overclock | `PREFILL=32000`, `PREFILL_RING=128`, `STAGER_RING=32`, `SPEC=6` | 14.9 | 1000.2 | |
| quantum-leap | `PARALLEL=8`, `SPEC=8`, `PREFILL=49152`, `PREFILL_RING=512` | 14.9 (single) / ~119 aggregate | ~1000 | |
| parallel-bridge | `--parallel 4`, `PREFILL_RING=128`, `STAGER_RING=32` | 14.0 per stream (~56 aggregate) | ~1000 | |

## Flag hygiene (2026-11-26)

Removed from `run-strata-2gpu.sh`'s active block (not present in the 0.1.59 SYCL binary):
`STRATA_ADAPT_ASYNC`, `STRATA_CKPT_ASYNC`, `STRATA_CKPT_GATHER`, `STRATA_GDN_TC`, `STRATA_KVA`,
`STRATA_PARK_ASYNC`, `STRATA_PLE_AUTO_RAM`, `STRATA_PREFILL_FUSED`, `STRATA_PREFILL_LAYER_MAJOR`,
`STRATA_SPLIT_OVERLAP`, `STRATA_SPLIT_WAIT_MS`, `STRATA_VERIFY_DRAIN_TIMEOUT_MS`.
Retained 18 verified-in-binary flags; added `STRATA_PREFILL_RING=96`, `STRATA_PREFILL_STREAM_ALL=1`,
`STRATA_PREFILL_STREAM_MIN=1024`, `STRATA_STAGER_RING=16`.

## Fork audit (summary)

- XeStrata: XMX iq_mmq / prompt attention **integrated** (AOT `bmg-g21` + `XMX_SG16`).
- XeMaya: pinned prompt reads / tier-fill batching — partial (config only).
- basalt: split overlap — tested, rejected (measured worse).
- kervia-Strata: multi-request batching — tested, rejected for single-stream (−15..−25 % per request).
- Strata-rdna3: TP=2 pattern — **implemented** in the SYCL port as host-staged all-reduce
  (`--tp 2 --device2 1`), lossless, VRAM-capacity mode (see `QWEN4_35B_B580_RESULTS.md`).
- ExTV/strata-5090-4070: `--prefill-main` — not portable (needs session-copy rework).
- pancake-strata: ECAP — rejected (lossy); arena + `STRATA_ADAPT_OVERLAP=1` — rejected on this rig.

## Hardware ceiling (verified)

- VRAM 11.33 GiB/card; 35.4 % expert residency for IQ3_XXS 72B (8698/24576 pairs).
- PCIe 4.0 x8 (dev0, ~12.5 GB/s) vs x4 (dev1, ~6.6 GB/s); no Level-Zero P2P.
- TDR `job_timeout_ms` 5000 ms.
- Measured ceiling: ~11.5–15.5 tok/s decode, ~960–1212 tok/s 64k prefill.
- Targets 50 tok/s decode / 2000 tok/s 64k prefill are physically impossible on this topology
  (proof: `B580_CEILING_AUDIT.md`).

## Conclusion

Optimization cycle closed: every viable software path was evaluated and either integrated,
rejected with evidence, or deferred. Further single-stream gains require P2P-capable hardware
(NVLink, PCIe 5.0 x16, or ≥24 GB VRAM per card).
