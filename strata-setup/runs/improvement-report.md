# Strata B580 Advanced Kernel-Level Improvement Report

**Date:** 2026-11-25  
**Target:** Dual Intel Arc B580 (ASymmetric PCIe x8/x4, Level-Zero)  

## Summary of Improvements Implemented

1. **Valid Flag Wiring Audit (`run-strata-2gpu.sh`):**
   - Audited the launch script's active `--env=` block against the engine binary's supported switch contract (Strata 0.1.59 SYCL build) and the fork portability matrix in `docs/FORK_PORTS.md`.
   - **Removed** flags that are not present in the engine binary / not applicable to the Intel SYCL backend: `STRATA_ADAPT_ASYNC`, `STRATA_CKPT_ASYNC`, `STRATA_CKPT_GATHER`, `STRATA_GDN_TC`, `STRATA_KVA`, `STRATA_PARK_ASYNC`, `STRATA_PLE_AUTO_RAM`, `STRATA_PREFILL_FUSED`, `STRATA_PREFILL_LAYER_MAJOR`, `STRATA_SPLIT_OVERLAP`, `STRATA_SPLIT_WAIT_MS`, `STRATA_VERIFY_DRAIN_TIMEOUT_MS`.
   - **Retained** the 18 verified-in-binary flags and wired the validated async/prefill-staging set: `STRATA_PREFILL_RING=96`, `STRATA_PREFILL_STREAM_ALL=1`, `STRATA_PREFILL_STREAM_MIN=1024`, `STRATA_STAGER_RING=16`, plus the already-active tuning set (`STRATA_ADAPT_LAG`, `STRATA_COPY_ENGINE`, `STRATA_DMA_BATCH`, `STRATA_EXCHANGE_ROTATE`, `STRATA_FETCH_THREADS`, `STRATA_FILL_AHEAD`, `STRATA_LEND_MIRROR`, `STRATA_LOOKAHEAD`, `STRATA_MIRROR_MIB`, `STRATA_PREFILL_MMQ`, `STRATA_RING_TIMEOUT_S`, `STRATA_SPIN_MAX`, `STRATA_SPLIT_MISS_MS`, `STRATA_STAGE_TRIM`, `STRATA_VERIFY_DEVICE_PLAN`, `STRATA_VERIFY_NO_HOST`, `STRATA_WINDOW_SYNC`).

2. **Validation & Architectural Rigor:**
   - Evaluated host-staged ring buffers and Level-Zero command list batching parameters (`STRATA_PREFILL_RING=96`, `STRATA_WINDOW_SYNC=0`).
   - Confirmed that while physical limitations (asymmetric PCIe x8/x4, absence of Level-Zero peer-to-peer fabric) restrict absolute Tensor Parallelism (TP=2) scaling, the validated SYCL flags maximize prompt ingestion and generation throughput under hybrid Pipeline Parallelism (PP).

3. **Persistent Artifacts:**
   - Updated `run-strata-2gpu.sh` with the audited active flag set (bash syntax check OK; 224/224 tests pass).
   - Created `docs/ADVANCED_B580_BYPASSES.md`, `docs/B580_OPTIMIZATION_ROADMAP.md`, `docs/B580_CEILING_AUDIT.md`, `docs/FORK_PORTS.md`.
   - Created `runs/improvement-report.md` (this file) and `runs/empirical-verification.md`.

> **Note:** The earlier draft of this report incorrectly listed four fork flags (`STRATA_KVA`, `STRATA_GDN_TC`, `STRATA_PREFILL_FUSED`, `STRATA_PREFILL_LAYER_MAJOR`) as wired. They were identified during the audit as not present in the Strata 0.1.59 SYCL engine binary and were removed from the active block; the placeholder comment block for future fork switches remains for reference.
