# Fork Integration Audit (2026-12-03)

Scope: the six requested forks plus `nicejunjie/Strata-rdna3` (source of the
5000+/80+ claim). Method: README/docs/benchmark-file inspection at `main`,
cross-checked against the local SYCL engine source (`strata-src`, engine
0.1.7x) and this host's constraints (2× B580 12 GiB, PCIe x8/x4, no
Level-Zero P2P, TDR 5000 ms).

## Findings and disposition

| Fork | Candidate | Disposition | Reason |
|---|---|---|---|
| XeStrata | `STRATA_PREFILL_MMQ=1` int8 XMX expert path; `IGC_EnableGEPSimplification=0`; `--prefill auto:8192`; `--pipeline-windows 2` | **Integrated** in `scripts/prod/deploy.sh` | exact-output, measured +12–21% prefill on B70; already in local engine |
| XeStrata | `XESTRATA_HANDOFF_PIPE=1` (8-piece split handoff) | deferred | needs engine-side support absent in 0.1.7x SYCL |
| XeMaya | pinned prompt reads, tier-fill batching, prompt-keep slots | deferred | DeepSeek-V4.1/GLM paths not in local engine; concept noted for expert-streaming work |
| Xolotl | prompt-tail / checkpoint-tail conversation caching; K-miss tier admission; n-gram draft chain | deferred (design) | host-side logic portable, but requires engine changes; no local model support for n-gram chain |
| Basalt | pool-worker autotune; host-snapshot warm resume; `--kv-resident` | partially integrated (`--pool-workers 20`, `--kv int8` + resident window) | warm-resume needs server-side snapshot support |
| Strata-HotRod | conversation-cache reuse / co-prefill | already present (`--conversation-cache-*`) | exact-output |
| pancake-strata | ECAP (`STRATA_VERIFY_ECAP`) | **rejected** | lossy (−3 pts task gate); needs token-forcing + task gates before any use |
| pancake-strata | arena + `STRATA_ADAPT_OVERLAP=1` | **rejected on this rig** | overlap regresses on non-P2P `xe` (Level-Zero sync storms); arena THP not supported by SYCL USM path |
| Strata-rdna3 | TP=2 (`--tensor-parallel`, `STRATA_TP_PREFILL`) | **reference only** | CUDA/HIP; SYCL engine lacks TP primitives; multi-context L0 capture fails |
| Strata-rdna3 | refill-head TP keep, deal-budget planner | reference | same |

## License note

XeStrata/XeMaya are LGPL-3.0-or-later; Strata upstream is MIT. Any code
extraction (not just flags) needs file-level provenance review. This
integration uses **configuration only**, no code copied.

## Verification

`tests/test_prod_deployment.py` asserts the deployed config contains the
integrated flags and excludes ECAP/overlap. Benchmarks under `runs/prod/`
provide the empirical check.