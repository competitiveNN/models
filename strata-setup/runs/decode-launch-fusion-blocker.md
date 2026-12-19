# G3 Blocker Analysis — Decode Launch Fusion (2026-12-19)

## Measured decode bottleneck
- ~53.6 tok/s plain decode (target ≥100, gap 1.87×)
- xmxmon: avg 6.99 GB/s DRAM BW (1.5% of 456 GB/s spec) — NOT bandwidth-bound
- ~800 kernel launches per token (40 layers × ~20 launches each)
- Launch overhead estimate: 800 × ~15µs = 12ms per token → ~83 tok/s theoretical max from launch overhead alone

## Why config knobs don't help
- XMX == scalar at decode (53.55 vs 54.11) — not expert-bound
- GRF on/off: no difference
- --parallel slots: don't help single-stream
- PLE mlock: unavailable in container (ulimit -l blocked)
- MTP: 74 tok/s (closer but doesn't substitute for plain decode gate)

## Required change: launch fusion
- Fuse per-layer operations into fewer kernel launches
- Candidates: hc_norm_rot + gemv(down) + gemv(inject) → single kernel; hc_down_act_rot + gemv(up) + hc_mix_rot → single kernel; moe_gu + moe_act → single kernel
- Each fusion saves ~1 launch per layer per sub-loop
- Estimated savings: ~40-80 launches per token → 0.6-1.2ms saved → ~57-60 tok/s
- Still short of 100; needs deeper fusion or command-buffer batching

## Level Zero command buffers
- SYCL doesn't expose command buffers natively
- Level Zero (zeCommandList) could batch launches
- Requires dropping to Level Zero API directly — major engine refactor
- Alternative: SYCL in-order queue already batches; overhead is per-kernel dispatch, not per-submit

## Status
NOT IMPLEMENTED. Requires multi-day engine refactor. Estimated effort: 1-2 weeks.