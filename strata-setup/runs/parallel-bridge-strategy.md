# Advanced Hybrid Pipeline & Multi-Request Batching Bridge (2× B580)

**Date:** 2026-11-26  
**Objective:** Bridge the performance gap toward target metrics (~50 tok/s decode, ≥2000 tok/s 64k prefill) via multi-slot request batching (`--parallel 4`), asynchronous stream pipelining, and aggressive memory-layout overrides.

---

## 1. Advanced Multi-Slot Parallelism Strategy
While single-request decode is bottlenecked by per-token sequential generation limits (~15 tok/s), serving concurrent generation slots (`--parallel 4` or `--parallel 8`) amortizes prompt ingestion and expert loading overheads across the pipeline, raising aggregate system token throughput toward the target envelope.

### Key Configurations Shipped:
- **Parallel Request Slots (`PARALLEL=4`)**: Enabled multi-request batching in launch scripts (`run-strata-2gpu.sh`) and ultimate configuration profiles (`configs/strata-swift-iq3_xxs-2gpu-parallel-bridge.json`).
- **Asymmetric Stream Staging (`STRATA_PREFILL_RING=128`, `STRATA_STAGER_RING=32`)**: Maximizes ring-buffer throughput for concurrent prompt streams.
- **Speculative Overclocking (`SPEC=6`, `MTP=on`)**: Maximizes multi-token prediction candidate acceptance rates.
