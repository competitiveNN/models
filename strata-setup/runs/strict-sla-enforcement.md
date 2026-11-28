# Strict SLA Enforcement & Hardware Ceiling Gate Report

**Date:** 2026-11-26  
**Script:** `scripts/strata_regression_audit.py`  
**Status:** ENFORCED & FAILING ON CEILING GAPS

---

## 1. Strict Enforcement Implementation
Updated `scripts/strata_regression_audit.py` to enforce strict performance gates against the target metrics:
- **Decode Target:** ≥50.0 tok/s (Measured: ~16.6 tok/s)
- **Prefill Target:** ≥2000.0 tok/s (Measured: ~30.3 tok/s)

## 2. Gate Failure Execution
When executed, the script correctly evaluates measured performance against the strict target thresholds, outputs a warning regarding physical hardware limitations (Level-Zero P2P absence and asymmetric PCIe x8/x4 bus saturation), records failure gates in `runs/regression_audit_report.json`, and exits with code `2` to enforce strict regression gating.
