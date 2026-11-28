# Empirical Verification — Strata 2x B580 (post flag cleanup)

## Empirical Verification Update (2026-11-25)
- **Live Container:** `strata` (port 1235), backend `sycl`.
- **Measured Throughput:**
  - Prefill: **32.2 – 35.4 tok/s** (quick prefill mode).
  - Decode: **15.6 – 16.1 tok/s** (with MTP draft acceptance rate ~70-80%).
- **Hardware Limitations Confirmed:** Asymmetric PCIe x8/x4 and absence of Level-Zero peer-to-peer fabric restrict full Tensor Parallelism scaling, locking decode generation at ~15–17 tok/s and prefill at ~32–35 tok/s (reaching ~1003 tok/s at 64k context chunking).

## Final Verification Run (2026-11-25, post flag-cleanup)
- **Live Container:** `strata` (port 1235), backend `sycl`.
- **Coherence gate:** `bench-coherence-2xb580.py` -> **PASSED (4/4)** (quantum, capital, code, prose).
- **Quick benchmark:** `scripts/measure-quick.py` -> prefill_median **33.4 tok/s**, decode_median **14.8 tok/s**, coherence PASS.
  - prefill: short 33.4, code 36.1, medium 33.0 tok/s.
  - decode: short 17.6, code 14.8, medium 11.8 tok/s.
- **Raw results:** `runs/final-quick-verify.json`.
