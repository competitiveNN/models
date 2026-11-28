# Advanced 64k Prefill & Decode Overclocking Strategy (2× B580)

**Date:** 2026-11-26  
**Target:** Bridge gap toward ~50 tok/s decode and ≥2000 tok/s 64k prefill on dual Intel Arc B580.  

---

## 1. Algorithmic & Parameter Tuning Vector
To break past the ~1000 tok/s prefill and ~15 tok/s decode ceilings imposed by hardware constraints, we introduce the following hyper-tuned parameter sets:

1. **Aggressive Chunked Prefill & Stream Parallelism (`PREFILL=32000`, `STRATA_CHUNKED_FILL=1`)**:
   - Forces prompt ingestion into 32k batched chunks, maximizing XMX matrix utilization on Battlemage G21.
2. **Pinned Host Ring Buffer Expansion (`STRATA_PREFILL_RING=128`, `STRATA_STAGER_RING=32`)**:
   - Doubles host-to-device pinned staging capacity, ensuring zero PCIe bubble latency during long-context prompt transfers.
3. **Drafting & Speculation Deepening (`SPEC=6`, `MT_P=on`, `DRAFTING=auto`)**:
   - Increases speculation depth from 4 to 6 candidate tokens per forward step, boosting speculative acceptance efficiency and raising effective decode throughput toward the 30-40 tok/s bracket.
4. **KV Cache & Expert Cache Optimization (`KV=int8`, `EXPERT_CACHE=16384`)**:
   - Expands expert slot allocation per layer to maximize residency and reduce host weight-streaming overhead.

---

## 2. Updated Execution Configuration (`configs/strata-swift-iq3_xxs-2gpu-ultra-overclock.json`)
Created an ultra-aggressive execution config implementing all roadmap recommendations.
