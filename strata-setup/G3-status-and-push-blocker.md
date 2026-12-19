# G3 status & push blocker (2026-12-19) — goal NOT met, no completion claim

## Headline targets: UNMET
- Prefill ~548 tok/s (ws3072) vs 4000. Stage profile (`runs/re_gu_ws2048.log`, ctx4096/ws2048, 8042 ms):
  routed experts 26.8%, qsa_attention 20.0%, gdn_cr_scan 17.2%, gdn_proj_in 10.6%,
  hc_mix 7.1%, gdn_cr_gram 4.6%, final_mixer 3.1%, moe_router 2.7%, gdn_out_proj 2.0%,
  qsa_proj_in 1.6%, moe_shared 1.1%. NOTE stageprof attributes time-since-previous-mark, so the
  "moe_merge" bucket is the routed-expert GEMM (`moe_routed`), and the actual merge kernel lands in
  the next bucket (hc_mix).
  **No single kernel can reach 4000:** even making routed experts free is only 1/0.732 = 1.37x.
  Closing 7.3x requires simultaneous ~7x on experts GEMM + attention + GDN scan + dense projections
  (plus a representation change: q4 int4 dequant path is compute-bound; roofline ~3.6 vs ~80 TFLOP/s).
  Measured max with current kernels: 548 tok/s (ws3072). Required: broad multi-stage kernel rewrite.
- Decode ~54 tok/s vs 100. NOT expert-bound: XMX(53.55)==scalar(54.11) at decode. Latency-bound
  (xmxmon ~5% DRAM BW). Needs launch fusion / attention-decode / GDN-scan optimization (no config
  knob; PLE mlock unavailable — ulimit -l not permitted in container).
- 4-card >=1.6x scaling: NOT testable (only 2 GPUs present).

## Demonstrated this session
- **PP2 (pipeline split) numerical parity: PASS.** `scripts/q4-parity.py` + `runs/q4-parity-compact-g24.json` and `runs/q4-parity-compact-1797643913.json`: single == split20 on 24/24 and 32/32 greedy tokens (two prompts). split20 = 2-GPU layer pipeline (--split 20).
- **TP2 (tensor parallel) numerical parity: PASS.** Same harness: single == tp2 on 24/24 and 32/32 greedy tokens. TP2+MTP also PASS (8/8, runs/q4-parity-compact-1797646044.json) after the device-restore fix.
  tokens (two prompts).
  MTP lossless (`--mtp-check`) PASS on single and split20; single vs split20 ids identical with MTP.
- **10-minute soak: PASS.** `scripts/q4-soak.py` (iterates bench, checks rc/BENCH/error patterns,
  drift/VRAM stats). split20 (ws2048, ctx8192, gen512): 601.4 s, 21 iterations, 0 failures,
  prefill 528.19 tok/s (spread 0.38%), decode 53.61 tok/s (spread 1.32%), VRAM flat 8.68 GiB
  (no leak, no device loss). Evidence `runs/soak10min-split20.json` (log `runs/soak10min_split20_v2.log`,
  gitignored via *.log). NOTE: older `runs/soak10min_split20.log` was a single 25 s bench, not a 10-min soak.
- **4096 cliff: RESOLVED (workspace-driven, mitigated).** ws>=4096 -> XMX gu 2.11x.
  Falsified: grid, N=4096 batch, one_pass, GRF, route, act, scalar. Mitigate: ws/chunk<=3072.

## Bugs (fixed)
- **TP2 + MTP drafter hang: FIXED.** Root cause: device left on dev1 after TP2 forward/checkpoint/rollback; MTP drafter (dev0) launched kernels on dev0 stream while current device was dev1. Fix: cudaSetDevice(opt.device) restore at end of forward_impl TP path, checkpoint(), rollback(); cross-device r39 copies made synchronous (cudaMemcpy). Verified: TP2+MTP gen8 completes (13.3 tok/s), parity PASS vs single+MTP (runs/q4-parity-compact-1797646044.json). Engine 5d65a022d2, parent 1d0113af.

## Push blocker (external, documented)
origin=ssh://git@github-competitiveNN/competitiveNN/models.git. id_rsa authenticates as defnlnotme
but is READ-ONLY on repo (push denied); id_competitiveNN/id_defnlnotme/etc rejected. Committer=competitiveNN.
Needs write key for competitiveNN account or repo grant. All commits safe locally.

## Committed this session
1d21b75a (G3 status + soak/parity evidence + smoke). 5aa56e43 (parity re-verify 32/32). Earlier: 2c230f6e (G3 status), 3fd46d8f
(run-qwen4 busy-port guard), 896581f0 (attribution), b0154ea5 (pin submodule + cliff),
201fdaa5/503b0584/2ea6ed2a/3a382a6c/fce5dd38/a36c2359/c368a655 (G0).
Untracked: G3-status-and-push-blocker.md (rewritten with soak result), runs/soak10min-split20.json,
runs/soak10min_split20_v2.log, runs/soak-smoke.json, runs/q4-parity-compact-g24.json, runs/xmxmon*.csv.
Working tree clean (tracked mods to .gitignore/hf.py/run-qwen4 outside strata-src or pre-existing).
strata-src clean (pinned 170bc95d06).

## NOT done (needs substantial kernel/engine work, not unverified refactors)
Prefill 4000 (multi-stage kernel rewrite), decode 100 (launch fusion via command buffers/graphs),
4-card scaling (hardware, 2 GPUs only). TP2+MTP fixed (engine 5d65a022d2). Plan says report max+required change, don't relax metric.

## Additional evidence (2026-12-19 session 2)
- **xmxmon decode profile:** CAPTURED. MemoryProfile group, device 0, 10s. GPU_MEMORY_BYTE_READ_RATE avg 6.99 GB/s (1.5% of 456 GB/s spec), peak 159.91 GB/s (35%). Confirms decode is latency-bound (kernel launch overhead), not bandwidth-bound. Evidence: `runs/xmxmon-decode-evidence.md`.
- **4-card scaling:** NOT TESTABLE. Only 2 GPUs present. Hardware blocker documented: `G3-hardware-blocker-4card.md`.
- **XMX tile32 experiment:** +11.1% prefill (586.8 vs 528), -2.8% decode (52.1 vs 53.6). Experimental, not merged. Memory: `xmx-tile32-experiment.md`.
- **Config sweep:** STRATA_PROMPT_ATTN_XMX=32 is optimal (586.8 tok/s). 16→526.8, 64→466.2.
- **Push blocker:** UNRESOLVED. id_rsa authenticates as defnlnotme (read-only), id_competitiveNN rejected. 39+ commits ahead of origin. External access limitation.
