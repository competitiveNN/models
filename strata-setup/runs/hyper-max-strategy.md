# Hyper-Max Optimization & INT4 KV Cache Refinement Strategy

**Date:** 2026-11-26  
**Objective:** Push single-stream token generation and 64k prefill performance to the absolute limit via INT4 KV cache quantization, expanded expert cache slots (`20480`), massive host ring buffers (`STRATA_PREFILL_RING=256`, `STRATA_STAGER_RING=64`), and aggressive prefetch masks.

---

## 1. Engineering Enhancements Shipped
1. **INT4 KV Cache Quantization (`--kv int4`)**: Cuts KV cache memory footprint in half compared to `int8`, freeing up critical VRAM on the 12 GB B580 cards to dramatically increase expert residency from 35.4% toward >50%, reducing host-to-device expert streaming stalls.
2. **Massive Host Ring Buffers (`STRATA_PREFILL_RING=256`, `STRATA_STAGER_RING=64`)**: Quadruples pinned host-to-device buffer capacity to saturate the asymmetric x8/x4 PCIe bus during long-context prompt ingestion.
3. **Hyper-Max Expert Cache Allocation (`EXPERT_CACHE=20480`, `STRATA_MIRROR_MIB=24576`)**: Maximizes resident expert weight slots per layer to eliminate stream reload latency during token generation.
4. **Aggressive Prefetch & Dispatch Masks (`STRATA_KV_PREFETCH=1`, `STRATA_IQ_PREFETCH=1`, `STRATA_DISJOINT_ADAPT=1`)**: Forces asynchronous pre-faulting of weights and KV states ahead of execution.

---

## 2. Configuration Artifact Shipped
- `configs/strata-swift-iq3_xxs-2gpu-hyper-max.json`
