# G3 status & push blocker (2026-12-19) — goal NOT met, no completion claim

## Headline targets: UNMET
- Prefill ~548 tok/s (ws3072) vs 4000. Roofline: experts ~3.6 TFLOP/s vs ~80 TFLOP/s roof (~20x gap); int4 packing ~4x compute. Needs 7-9x kernel/representation change.
- Decode ~54 tok/s vs 100. NOT expert-bound: XMX(53.55)==scalar(54.11) at decode. Latency-bound (xmxmon ~5% DRAM BW). Needs launch fusion / attention-decode / GDN-scan optimization (no config knob; PLE mlock unavailable — ulimit -l not permitted in container).
- PP2/TP2 lossless parity, 4-card >=1.6x scaling, G3 10-min soak: NOT demonstrated.

## 4096 cliff: RESOLVED (workspace-driven, mitigated)
ws>=4096 -> XMX gu 2.11x. Falsified: grid, N=4096 batch, one_pass, GRF, route, act, scalar. Mitigate: ws/chunk<=3072 (530-548 vs 431 tok/s).

## Push blocker (external, documented)
origin=ssh://git@github-competitiveNN/competitiveNN/models.git. id_rsa authenticates as defnlnotme but READ-ONLY on repo (push denied); id_competitiveNN/id_defnlnotme/etc rejected. Committer=competitiveNN. Needs write key for competitiveNN account or repo grant. All commits safe locally.

## Committed this session
3fd46d8f run-qwen4: busy-port guard + --config-only-on-busy. Earlier: 896581f0 (attribution), b0154ea5 (pin submodule + cliff), 201fdaa5/503b0584/2ea6ed2a/3a382a6c/fce5dd38/a36c2359/c368a655 (G0). Working tree clean (tracked mods to .gitignore/hf.py/run-qwen4 are outside strata-src or pre-existing). strata-src clean (pinned 170bc95d06).

## NOT done (needs substantial kernel/engine work, not unverified refactors)
Prefill 4000 (XMX expert tile 16->32 / weight-reuse / occupancy), decode 100 (launch fusion via command buffers/graphs), PP2/TP2 parity, 4-card scaling, soak. Plan says report max+required change, don't relax metric.