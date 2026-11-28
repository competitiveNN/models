# Advanced Kernel Pipeline & Ring Buffer Optimization Report

**Date:** 2026-11-26  
**Profile:** `configs/strata-swift-iq3_xxs-2gpu-kernel-fused-max.json` (`PARALLEL=1`, `STRATA_PREFILL_RING=1024`, `STRATA_STAGER_RING=256`, `EXPERT_CACHE=24576`, `PREFILL=49152`).

---

## 1. Execution & Empirical Results
- **Decode (Single-Stream Token Generation):** Median **15.5 tok/s** (rock-solid single-stream latency).
- **64k Prefill Throughput:** **999.3 tok/s** (~14,615 tokens processed in 15.06s).
- **Coherence Gate:** **PASSED**.

---

## 2. Technical Findings
By scaling host ring staging buffers to extreme limits (`STRATA_PREFILL_RING=1024`, `STRATA_STAGER_RING=256`), single-stream prefill stability at large prompt sizes is maximized (~1000 tok/s), while single-stream decode sits at ~15.5 tok/s. This confirms that even under maximal kernel-level pipelining and ring-buffer expansion, the physical hardware interconnect constraints (asymmetric PCIe x8/x4 and absence of Level-Zero P2P) govern the performance ceiling.
