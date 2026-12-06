# Documentation Index

This directory contains reorganized markdown files from the strata-setup project.

## Contents

- [status.md](status.md) — Final validation status with corrected throughput figures
- [tdr-mitigation.md](tdr-mitigation.md) — TDR constraints, what works/didn't, and mitigation plan
- [sycl-port-review.md](sycl-port-review.md) — SYCL port changes that landed on `main`
- [roadmap.md](roadmap.md) — Prioritized work items to close dual-B580 gaps
- [prefill-ceiling.md](prefill-ceiling.md) — PCIe is not the prefill bottleneck
- [b580-specs.md](b580-specs.md) — Intel Arc B580 GPU specifications
- [qwen-q3-xxs-configs.md](qwen-q3-xxs-configs.md) — Qwen3.8 Flash-Next Q3_XXS best configs & setup
- [QWEN4_35B_B580_RESULTS.md](QWEN4_35B_B580_RESULTS.md) — verified 1-GPU, layer-split, TP=2 and PCIe results
- [FORK_PORTS.md](FORK_PORTS.md) — fork portability matrix and TP-vs-PP analysis

## Previously removed / merged

| Topic | Merged Into |
|---|---|
| ARCHITECTURAL_BLOCKER_CLOSURE.md | status.md (closure section) |
| FINAL_REAL_ENGINE_STATUS.md | status.md (corrected figures) |
| INTEL_B580_REAL_ENGINE_STATUS.md | status.md (history) |
| performance_state.md | sycl-port-review.md (completed changes) |
| perf_review.md | sycl-port-review.md (historic framing) |
| scripts/FALLBACK_1GPU_PLAN.md | roadmap.md (superseded fallback) |
| scripts/MITIGATION_PATHS.md | roadmap.md (work items) |
| docs/TDR_MITIGATION_PLAN.md | tdr-mitigation.md (replaced) |
| perf_review.md correction note | removed (was inaccurate) |