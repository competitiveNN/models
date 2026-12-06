# Documentation Index

Concise, current documentation for the strata-setup project. Measured results live in
`status.md` and `QWEN4_35B_B580_RESULTS.md`; every other page is either the analysis behind
those numbers or the plan for what comes next.

## Contents

- [status.md](status.md) — current validation status and corrected throughput figures
- [QWEN4_35B_B580_RESULTS.md](QWEN4_35B_B580_RESULTS.md) — verified 1-GPU, layer-split, TP=2, MTP and PCIe results
- [roadmap.md](roadmap.md) — prioritized work items (stability, capacity, 4-GPU scaling)
- [OPTIMIZATION_HISTORY.md](OPTIMIZATION_HISTORY.md) — consolidated tuning history (profiles, flag hygiene, fork audit, ceiling)
- [FORK_INTEGRATION.md](FORK_INTEGRATION.md) — fork disposition, TP-vs-split analysis, hardware limits
- [PERFORMANCE_CLAIM_VERIFICATION.md](PERFORMANCE_CLAIM_VERIFICATION.md) — provenance of the "5000+ tok/s / 80+ tok/s" claim
- [PRODUCTION_DEPLOYMENT.md](PRODUCTION_DEPLOYMENT.md) — deploy/preflight/bench workflow
- [tdr-mitigation.md](tdr-mitigation.md) — TDR constraints and mitigations
- [sycl-port-review.md](sycl-port-review.md) — SYCL port changes that landed on `main`
- [prefill-ceiling.md](prefill-ceiling.md) — why PCIe is not the prefill bottleneck
- [B580_CEILING_AUDIT.md](B580_CEILING_AUDIT.md) — hardware ceiling proof and no-op flag audit
- [b580-specs.md](b580-specs.md) — Intel Arc B580 specifications
- [qwen-q3-xxs-configs.md](qwen-q3-xxs-configs.md) — Qwen3.8 Flash-Next Q3_XXS best configs
- [strata-old-2xb580.md](strata-old-2xb580.md) — earlier 2×B580 configuration notes (historical)

## Merged / removed

| Topic | Merged Into |
|---|---|
| FORK_PORTS.md, FORK_CODEBASE_INTEGRATION_AUDIT.md | FORK_INTEGRATION.md |
| B580_OPTIMIZATION_ROADMAP.md, NEXT_OPTIMIZATION_PLAN.md, FUTURE_QUAD_GPU_SCALING_ROADMAP.md | roadmap.md |
| 19 `runs/*.md` session artifacts, FINAL_DOCUMENTATION_REVIEW.md, REPOSITORY_HEALTH_AUDIT.md, SWEEP_COVERAGE_NOTE.md | OPTIMIZATION_HISTORY.md |
| ARCHITECTURAL_BLOCKER_CLOSURE.md, FINAL_REAL_ENGINE_STATUS.md, INTEL_B580_REAL_ENGINE_STATUS.md | status.md (§History) |
| performance_state.md, perf_review.md | sycl-port-review.md |
| scripts/FALLBACK_1GPU_PLAN.md, scripts/MITIGATION_PATHS.md | roadmap.md |
| docs/TDR_MITIGATION_PLAN.md | tdr-mitigation.md |
