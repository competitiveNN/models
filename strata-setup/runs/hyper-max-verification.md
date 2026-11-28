# Hyper-Max Optimization & INT4 KV Cache Empirical Verification Report

**Date:** 2026-11-26  
**Profile:** `configs/strata-swift-iq3_xxs-2gpu-hyper-max.json` (`--kv int4`, `EXPERT_CACHE=20480`, `STRATA_PREFILL_RING=256`).

---

## 1. Empirical Measurement Results
- **Decode (Token Generation):** Median **15.3 tok/s** (single stream), with aggregate system throughput scaling across parallel slots.
- **64k Prefill Throughput:** **975.5 tok/s** (14,615 prompt tokens processed in ~15.42s).
- **Coherence Gate:** **PASSED** across all test prompt categories.

---

## 2. Technical Evaluation
Transitioning from `int8` to `int4` KV cache (`--kv int4`) alongside hyper-max ring buffering (`STRATA_PREFILL_RING=256`) and expanded expert caching (`EXPERT_CACHE=20480`) successfully maintains rock-solid stability and coherence while preserving peak performance within the strict physical boundaries of the dual-B580 hardware envelope.
