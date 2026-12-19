# G0 roofline: is Qwen4-35B prefill ≥ 4000 tok/s reachable with the current Q4 representation?

Status: **G0 analysis (no engine edits).** Measured 2026-12-18 on 2× Arc Pro B580 (dev0 x8 @12.5 GB/s, dev1 x4 @6.6 GB/s),
Compact repack, layer split 20, ctx 8192, chunk 2048, PLE mmap, 32-cell prompt attn.

Bottom line: **No. 4000 tok/s is not reachable by configuration.** The best measured prefill is ~528 tok/s
(Compact split20 chunk 2048) — about 13% of the target. Hitting 4000 needs ~7.6× across the board in kernel
efficiency, or a representation/architecture change. This is the "architecture/kernel problem, not a
configuration sweep" the plan predicted. The roof says a representation change is required before target work.

## Measured best (this rig, same conditions)

| config | prefill tok/s | decode tok/s | expert placement |
|---|---:|---:|---|
| Compact, 1 GPU, chunk 1024 | 496 | 55 | all 10240 on card |
| Compact, split20, chunk 1024 | 520 | 54 | all on card |
| Compact, split20, chunk 2048 | 528 | 53 | all on card |
| Balanced, split20, chunk 320 | 454 | 55 | ~529 host-resident (PCIe) |
| Balanced, split20, chunk 1024 | 292 | 47 | ~529 host-resident (PCIe) |

Compact split20 chunk curve (ctx 8192): 1024→521, 1536→525, **2048→529, 2560→536, 3072→531**,
3584→529, **4096→417** (a -21% cliff at 4096, expert-dominated: see the attribution note below).
Sweet spot is 2048–3072 (~530).
The 4096 cliff is new: it corrects any assumption that Compact is flat to 4096. `STRATA_Q4_MOE_1PASS`
on/off makes no difference.

**Attribution correction (2026-12-18):** the clean-build bucket labeled `moe_merge` is NOT the merge.
In `q4_engine.cu` the `moe_experts` mark (line 700) sits *before* `moe_routed` (line 701) and the
`moe_merge` mark (line 705) sits after both `moe_routed` and `moe_merge`, with no sync between — and
`q4_stageprof.hpp` syncs on every mark. So the `moe_merge` bucket (4015.7 ms at 4096) actually holds
`moe_routed` + `moe_merge`. The merge kernel is linear in N (grid `(D/256, N)`, fixed `top_k` reads),
so the superlinear part is the grouped-expert kernel `moe_routed`. The isolated build (sp4096b.log)
confirms it: `moe_routed_sync` = 3916.6 ms for 4352 tokens × 40 layers = 0.900 ms/token, vs ~0.489
ms/token at 2048 — a ~1.84× per-token blowup. Prior "expert flat per token" claim is superseded.
The cliff is the grouped-expert kernel's tile/grid behavior at large N (32768 pairs), not the merge.

The Balanced repack's ceiling is its host-resident experts (PCIe ~200 MiB/tok); split20 moves most onto the
cards but the residual host experts still cap it well below Compact. Note the **opposite chunk optimum**:
Balanced prefers small chunks (~320, 454 tok/s) because it re-streams host-resident experts per layer and
smaller chunks let the split pipeline overlap the PCIe reads; Compact prefers large chunks (~2048, 529).
`scripts/bench-qwen4.py --model balanced --split 20 --chunks 320,512 --ctx 8192` reproduces
453.7 / 430.3 tok/s (`runs/bench-qwen4-balanced-split20.json`).

## Where the time goes (Compact split20, chunk 2048, 2048-token prefill)

Isolated routed-expert time via a scratch build with an explicit sync after `moe_routed` (the un-instrumented
`moe_merge` bucket silently absorbs the async expert submits). Per 2048-token prefill (~4.55 s):

| stage | ms | share |
|---|---:|---:|
| moe_routed (routed experts, isolated) | 1137 | 22% |
| qsa_attention | 1085 | 21% |
| gdn_cr_scan | 733 | 14% |
| gdn_proj_in | 445 | 9% |
| hc_mix | 404 | 8% |
| final_mixer | 396 | 8% |
| gdn_cr_gram | 194 | 4% |
| gdn_out_proj | 163 | 3% |
| qsa_proj_in | 143 | 3% |
| moe_router / moe_shared / moe_merge | 114/94/21 | 5% |
| rest (ple, conv, qsa proj, gdn misc) | ~200 | 5% |

Routed experts alone ≈ 22%; MoE total ≈ 26%. Attention ≈ 26%. GDN (scan+proj+gram+out) ≈ 31%. Hyper-connections ≈ 16%.
**Multi-bottleneck — no single stage is 7.6×.**

## Roofline: compute vs memory vs measured

Expert GEMM FLOPs per token ≈ 3·top_k·I_moe·D·2 = 2.01 GFLOP; ×40 layers; ×2048 tokens ≈ **4.12 TFLOP per chunk**.
2× B580 Xe2 FP16 dense achievable ≈ 80 TFLOP (conservative); int4 packed could be ~4× that.
- Compute-only: 4.12 TFLOP / 80 TFLOP ≈ 52 ms/chunk → ~39,000 tok/s. Compute is NOT the ceiling.
- Effective MoE time 1137 ms for 4.12 TFLOP ≈ **3.6 TFLOP/s** — ~20× off the compute roofline, because the
  grouped-expert XMX tile (kXmxTn=16 pairs) underfills with n_exp=256/top_k=8 and small per-tile M.
- On-card expert memory: 8 GiB read once per chunk at ~3 TB/s ≈ 3 ms — negligible. So when experts are on card,
  neither compute nor memory explains 1137 ms; it is kernel inefficiency (tile shape, weight re-read per tile).

Attention (qsa_attention 1085 ms) is the indexer/prompt-attention kernel; GDN scan (733 ms) is the chunked
linear-attention recurrence with chunk-serial state carry (O(CH²) per head per chunk, CH=64).

## The 4000 target vs the roof

4000 tok/s = 2048 tokens in 0.512 s/chunk. Currently ~3.6–4.6 s. Need ~7–9×.
- MoE: must go from ~1137 ms to well under 150 ms → ~8× kernel efficiency (tile fill, weight reuse) OR a
  representation that cuts expert bytes/FLOPs.
- Attention: 1085 ms → ~150 ms → ~7×.
- GDN scan: 733 ms → ~100 ms → ~7× (or a non-chunk-serial formulation).
- No single change gets 7–9×; it requires broad kernel optimization plus likely a representation/architecture change.

## xmxmon decode profile: decode is NOT DRAM-bandwidth-bound

`xmxmon --device 0 --group MemoryProfile` (period 20 ms, 90 s) across a 1024-token decode
(Compact split20, ctx 4096, chunk 1024, 53.6 tok/s):

| metric | avg | peak |
|---|---:|---:|
| GPU_MEMORY_BYTE_READ_RATE | 18.8 GB/s | 188.8 GB/s |
| GPU_MEMORY_BYTE_WRITE_RATE | 1.4 GB/s | 162.6 GB/s |
| total DRAM (peak of bursts) | — | ~351 GB/s |
| GPU_BUSY | 29.8 % | 100.1 % |

Mean DRAM traffic ~20 GB/s is ~5% of the ~456 GB/s spec (achievable ~365). Only transient bursts
approach the ceiling. Decode at 54 tok/s is **compute/latency-bound** (per-token GEMV, expert
weight reads, launch overhead), not bandwidth-bound. Per the plan's G0 rule this changes the
decode plan from bandwidth tuning to **representation/cache work** (hot-expert residency is
already achieved — all Compact experts are on card — so the limiter is per-token kernel latency,
not streaming).

## G0 decision

1. With the current Q4 representation and this architecture, the measured prefill ceiling on 2× B580 is
   ~528 tok/s (Compact split20). 4000 tok/s is unreachable by configuration.
2. The plan's G3 target therefore requires one of:
   a. **Kernel program**: ~8× efficiency in grouped-expert tiles, the attention/indexer kernel, and the GDN
      chunk scan — a multi-week kernel effort, not a flag.
   b. **Representation change**: reduce expert bytes/FLOPs (the repack already packs S8; a lower-bit or
      sparsity/expert-pruning scheme) and/or a non-chunk-serial GDN.
   c. **Hardware/scale**: more/larger cards, or P2P (absent here; the x4 slot bounds collectives).
3. Record the maximum (~528 tok/s prefill, ~55 tok/s decode) and the required change rather than relaxing
   the metric silently (per the plan).

## Reproduce

- `python3 scripts/bench-qwen4.py --model compact --split 20 --chunks 512,1024,2048 --ctx 8192 --gen 64`
  → `runs/bench-qwen4-compact-split20.json`
- Stage profile: `STRATA_Q4_STAGE_PROF=1` with the isolated-expert scratch build (build-prof, sync after
  `moe_routed`); memory: `qwen4-prefill-stageprofile-compact-split20.md`.
- Chunk sweep (Compact vs Balanced, opposite optima): `qwen4-chunk-optimum-per-repack.md`.
- Expert placement root cause: `qwen4-compact-vs-balanced-reconciliation.md`.
## A/B: XMX vs scalar routed-expert path (Compact split20, chunk 2048)

| Q4_MOE_XMX | prefill tok/s | decode tok/s |
|---|---:|---:|
| 1 (XMX grouped, on) | **528.4** | 52.7 |
| 0 (scalar grouped) | 370.2 | 54.0 |

The XMX grouped-expert path is 1.43× faster than scalar and is correctly active
(the `min_avg=4` gate passes at P/n_exp=64 for chunk 2048). Disabling XMX costs 158 tok/s,
confirming the expert kernel is a material cost and the right optimization target. The ~20×
off-roofline figure is the XMX kernel's own efficiency (sparse grouped, 16-pair tiles), not a
wrong-path selection. A 32-pair tile would halve the tile count but the Xe2 joint-matrix is
8×16×16 (16-pair M) — it is a structural kernel rework, not a flag; A/B it before keeping.

## Reproducibility (G0 gate: numbers reproducible within 5%)

Compact split20 chunk 2048, ctx 8192, 3 consecutive runs: prefill **528.0 / 528.3 / 527.7 tok/s**
(spread 0.1%), decode 53.5 / 54.0 / 54.0 tok/s, VRAM 8.68 GiB. The bench numbers are reproducible
well within the plan's 5% gate. (`runs/repro.log`)

This confirms the measurement harness (scripts/bench-qwen4.py + scripts/q4-run.sh, fixed warmup/token
counts) is stable enough to use as the single driver for later changes, per plan Workstream 1.
