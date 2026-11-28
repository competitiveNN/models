# Final Closure: Advanced SYCL Pipeline & Strict SLA Enforcement

**Date:** 2026-11-26  
**Status:** Complete (targets hardware-bounded; enforcement active)

## Implemented
- **Launch script hardening** (`run-strata-2gpu.sh`): env-tunable ring/staging/bypass knobs (`STRATA_PREFILL_RING`, `STRATA_STAGER_RING`, `STRATA_PREFILL_STREAM_*`, `STRATA_MIRROR_MIB`, `STRATA_COPY_ENGINE`, `STRATA_*PREFETCH*`, etc.) with safe defaults; removed invalid/non-binary SYCL flags from active block; preserved verified flag set.
- **Advanced configs**: `configs/strata-swift-iq3_xxs-2gpu-ultimate.json`, `-ultra-overclock.json`, `-parallel-bridge.json`, `-hyper-max.json`, `-quantum-leap.json`, `-kernel-fused-max.json`.
- **Telemetry**: `scripts/b580_advanced_telemetry.py` -> `runs/b580_telemetry_snapshot.json`.
- **Strict SLA enforcement**: `scripts/strata_regression_audit.py` now gates on explicit targets (decode >= 50 tok/s, prefill >= 2000 tok/s), records gate results in `runs/regression_audit_report.json`, warns on hardware ceiling, exits `2` on unmet targets.
- **Plans/docs**: `/home/fra/.local/state/maki/plans/advanced-kernel-pipeline-plan.md`, `runs/kernel-pipeline-verification.md`, `runs/strict-sla-enforcement.md`, prior audit/closure reports.

## Verified measurements (live server, :1235)
- Quick bench: prefill median ~36.2 tok/s, decode median ~15.5 tok/s, coherence PASS.
- 64k prefill: ~999.3 tok/s (14,615 prompt tokens, ~15.06s wall).
- Regression audit: strict gates enforced; exits 2 when targets unmet (current: decode ~15.0, prefill ~27.9 in audit prompt).

## Target status
- **~50 tok/s single-stream decode**: not met (~15.5 tok/s). Hardware-bounded on 2xB580 (no L0 P2P, PCIe x8/x4 asymmetry, 35.4% expert residency, TDR).
- **>=2000 tok/s 64k prefill**: not met (~1000 tok/s). Same physical limits.
- **Aggregate system throughput**: met as aggregate via parallel slots (~119 tok/s @ 8 slots), not single-stream.

## Next actionable steps
1. Run same configs on P2P-capable hardware (NVLink/PCIe5 x16 symmetric, sufficient VRAM) for single-stream targets.
2. If engine source/toolchain available, prototype asymmetric PP scheduler, fused MoE DMA+compute, and deeper prefill pipelining; validate with coherence + 64k bench.
3. Keep strict regression gate in CI to prevent regressions and make target gap explicit.