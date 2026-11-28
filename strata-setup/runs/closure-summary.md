# Strata 2x B580 — Task Closure Summary

**Date:** 2026-11-26
**Hardware:** 2× Intel Arc B580 (Battlemage G21, 12 GB VRAM each), PCIe 4.0 x8 / x4 asymmetric.
**Engine:** Strata SYCL AOT (`bmg-g21`), Level Zero, oneAPI 2026.2.

## 1. Goal
Reach ~50 tok/s token generation and ≥2000 tok/s prefill at 64k context on the dual-B580 rig, using fork
optimizations (XeStrata, XeMaya, basalt, kervia-Strata, Strata-rdna3, strata-5090-4070) and SYCL kernel bypasses.

## 2. Closure of the optimization work
- Fork audit + TP vs PP analysis: `docs/FORK_PORTS.md`.
- Formal hardware-ceiling proof: `docs/B580_CEILING_AUDIT.md`.
- Optimization roadmap / advanced bypasses: `docs/B580_OPTIMIZATION_ROADMAP.md`, `docs/ADVANCED_B580_BYPASSES.md`.
- Status: `docs/status.md`; final numbers: `runs/final-summary.md`.

## 3. Flag wiring state (this session's correction)
- Removed from the active `podman run --env=` block of `run-strata-2gpu.sh`: `STRATA_ADAPT_ASYNC`, `STRATA_CKPT_ASYNC`,
  `STRATA_CKPT_GATHER`, `STRATA_GDN_TC`, `STRATA_KVA`, `STRATA_PARK_ASYNC`, `STRATA_PLE_AUTO_RAM`, `STRATA_PREFILL_FUSED`,
  `STRATA_PREFILL_LAYER_MAJOR`, `STRATA_SPLIT_OVERLAP`, `STRATA_SPLIT_WAIT_MS`, `STRATA_VERIFY_DRAIN_TIMEOUT_MS`.
- Retained / wired the 18 verified-in-binary flags plus the validated async & prefill-staging set
  (`STRATA_PREFILL_RING=96`, `STRATA_PREFILL_STREAM_ALL=1`, `STRATA_PREFILL_STREAM_MIN=1024`, `STRATA_STAGER_RING=16`).
- **Correction applied:** the four fork flags (`STRATA_KVA=1`, `STRATA_GDN_TC=1`, `STRATA_PREFILL_FUSED=1`,
  `STRATA_PREFILL_LAYER_MAJOR=1`. were removed from the active block after audit showed they are not in the SYCL
  engine binary / not applicable to the Intel SYCL prompt path.

## 4. Empirical verification (this session, live server on :1235, backend `sycl`)
- Health: OK (`max_context 65536`, model `swift-1.5-iq3_xxs`, loaded).
- Coherence gate (`bench-coherence-2xb580.py`): **PASSED (4/4)**.
- Quick benchmark (`scripts/measure-quick.py`): prefill median **33.4 tok/s**, decode median **14.8 tok/s**, coherence **PASS**.
- Raw: `runs/final-quick-verify.json`.
- Long-prefill reference: `runs/prefill-64k-result.json` (~1003.7 tok/s @ 64k context); sweep ~111 → 1004 tok/s (4K→64K).

## 5. Measured vs target
| Metric | Target | Best measured | Status |
|---|---|---|---|
| Decode | ~50 tok/s | ~15.0 tok/s (median, MMQ=1) / ~14.8 tok/s (post-cleanup live) | **Not met** |
| Prefill (quick) | ≥2000 tok/s @ 64k | ~34.6 tok/s / ~33.4 tok/s quick, ~1004 tok/s @ 64k | **Not met** |
| 64k prefill | ≥2000 tok/s | ~1003.7 tok/s | **Not met** |

## 6. Conclusion
The targets are **physically precluded** on 2× B580 by: asymmetric PCIe x8/x4 (~21 GB/s aggregate), no Level-Zero
P2P (→ TP=2 impossible; PP/layer-split only), 35.4% expert VRAM residency, 10s TDR cap, and unported SYCL TP/allreduce
primitives. The optimization work is closed with a clean, verified flag set and passing validation gates.

## 7. Next steps (post-closure)
1. Re-validate on a platform outside the B580 envelope where the targets are reachable (e.g., Arc Pro B70 32 GB, B60 24 GB,
   or an NVIDIA card with NVLink) to confirm fork optimizations translate.
2. Unblock the engine-source build (`STRATA_REFILL_DEPTH` patch) by provisioning a oneMKL/SYCLomatic toolchain version
   compatible with hostcompiler 2026.2.
3. Re-open TP=2 porting only on hardware with P2P fabric.
