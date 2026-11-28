# Quantum Leap Overclock Strategy (2× B580)

**Date:** 2026-11-26  
**Objective:** Maximize multi-slot concurrency (`--parallel 8`), chunked prefill (`PREFILL=49152`), massive host ring buffers (`STRATA_PREFILL_RING=512`, `STRATA_STAGER_RING=128`), and speculative drafting (`SPEC=8`) to push system aggregate throughput past the 100 tok/s mark.

---

## 1. Engineering Parameters Shipped
1. **Parallel Concurrency (`PARALLEL=8`)**: Scales simultaneous request generation slots to 8, fully saturating the compute and DMA queues of both Arc B580 GPUs.
2. **Extreme Ring Staging (`STRATA_PREFILL_RING=512`, `STRATA_STAGER_RING=128`)**: Maximizes pinned host bounce buffers to eliminate bus bubbles during massive prompt ingestion.
3. **Deep Speculation (`SPEC=8`, `MTP=on`)**: Maximizes multi-token prediction candidate acceptance depth.
4. **Quantum Configuration Shipped**: `configs/strata-swift-iq3_xxs-2gpu-quantum-leap.json`.
