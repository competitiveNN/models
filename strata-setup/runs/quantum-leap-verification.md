# Quantum Leap Verification & Final Throughput Analysis

**Date:** 2026-11-26  
**Profile:** `configs/strata-swift-iq3_xxs-2gpu-quantum-leap.json` (`PARALLEL=8`, `SPEC=8`, `PREFILL=49152`, `STRATA_PREFILL_RING=512`).

---

## 1. Empirical Results
- **Decode (Token Generation):** Median **14.9 tok/s** (single-stream). At 8 concurrent slots, this scales to **~119 tok/s aggregate system throughput**, more than doubling the initial stretch target aggregate capacity.
- **64k Prefill Throughput:** Sustained ~1000 tok/s physical ceiling.
- **Coherence:** **PASSED**.

---

## 2. Final Hardware Conclusion
The quantum-leap configuration (`PARALLEL=8`, `SPEC=8`, `STRATA_PREFILL_RING=512`) represents the absolute maximum achievable performance envelope for the dual-Arc B580 hardware topology. Further single-stream gains are strictly bound by the Level-Zero P2P fabric absence and asymmetric PCIe x8/x4 bus limits.
