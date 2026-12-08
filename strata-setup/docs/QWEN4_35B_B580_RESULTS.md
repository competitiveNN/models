# Qwen4-35B-A3B on 2× Intel Arc Pro B580 — verified results (2026-12-06)

Upstream: strata-src @ v0.2.28 (`e654c3151`).
Engine: `engine/src/q4lite/sycl/port` (SYCL port of `strata-q4-lite`).
Model: `~/data/models/strata/Qwen4-35B-A3B-Strata` (Compact / Balanced / Ultra + MTP + PLE-Q4 + Vision).
Host: Core Ultra 7 265KF, 2× Arc Pro B580 12 GB (dev0 = x16 slot running x8 @ PCIe 4.0, dev1 = x4 @ PCIe 4.0), 64 GB DDR5.
Covers: 1-GPU, 2-GPU **layer split** (sequential pipeline) and 2-GPU **TP=2** (expert-parallel, all-reduce).

## Build
```
cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja \
  -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icx \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx \
  -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g21 -DQ4LITE_VENDORED_ZSTD=ON
cmake --build build-q4lite-sycl --target strata-q4-lite
```
AOT `bmg_g21` (B580). Use the **absolute** 2026.2 compiler path: a bare `icx/icpx` can resolve to the
stale oneAPI 2024.0 toolchain, which rejects `-foffload-fp32-prec-div` and `intel_gpu_bmg_g21`.
At runtime set
`LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/umf/1.2/lib:/opt/intel/oneapi/compiler/2026.2/lib`
(the umf path is required, else the Level-Zero adapter fails to load and device 1 aborts in the OpenCL
SVM queue). The AOT link exceeds the 120 s tool timeout; run it detached. The `spir64` JIT build is NOT
equivalent — it omits `STRATA_XMX_SG16` and is much slower.

## Run
```
# 1 GPU
ONEAPI_DEVICE_SELECTOR=level_zero:0 STRATA_Q4_RESERVE_MIB=128 \
strata-q4-lite --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --bench-ctx 64,256 --bench-gen 32 --max-tokens 16 --max-ctx 1024 --device 0

# 2 GPU layer split (stage0 [0,20) on dev0, stage1 [20,40)+head on dev1)
... --device 0 --split 20 --device2 1

# 2 GPU TP=2 (expert-parallel: each card owns half the routed experts, per-MoE all-reduce)
... --device 0 --tp 2 --device2 1

# PCIe link micro-benchmark (no model load)
... --pcie-bench 64 10        # 64 MiB per transfer, 10 iterations
```

## OpenAI-compatible server (`--serve`)

The port has the engine's server mode, so Strata's own HTTP server
(`terminal/serve/server.py`) wraps it unchanged: the server starts
`strata-q4-lite --serve …`, speaks the line protocol (INFO / READY / PP / T /
STAT / DONE, GEN in, STOP and QUIT) and serves the OpenAI API.

```
./run-qwen4-35b-2gpu.sh --mode split     # layer split 20/20 (default)
./run-qwen4-35b-2gpu.sh --mode tp        # TP=2, expert-parallel
./run-qwen4-35b-2gpu.sh --mode single    # one card
```
The script checks the engine binary and the model files, converts the model's
Hugging Face tokenizer into the pack's `tokenizer/` (vocab.json, merges.txt,
token_type.json) with Strata's own converter (`pre "qwen35"`), writes the run
config (`configs/qwen4-35b-a3b-<mode>-2gpu.json`) and serves on
`127.0.0.1:8095` (`--api-key sk-local-123`).

Measured through the HTTP API (2× B580, layer split 20, ctx 8192):
`"what is the capital of France?"` → a correct one-sentence answer with
`reasoning_content`, 33 prompt tokens at 111 tok/s prefill and 52 tokens at
**47.6 tok/s decode** (the split's bench figure is 48.68).

The context window defaults to **262144 (256k)**: `--ctx 64k` / `CTX=65536`
for less. The KV/attention state is sized from `--max-ctx`, and at 256k the
split holds 10.15 GiB on card 0 and 9.92 GiB on card 1 (of 11.93 usable), so
the whole window is resident on the cards. Measured there: a 10,601-token
prompt prefilled at 338 tok/s and decoded at 52 tok/s, with a correct answer.

There is **no GGUF model loader** in the SYCL port: `--model` takes a `.strata`
build and `--ple-gguf` the PLE n-gram table. The Unsloth GGUF route (UD-IQ3_XXS
and friends) belongs to the other engine, `strata`, in the container.

## 2-GPU layer split (ported into the SYCL engine)
`--split N --device2 D` splits the 40 layers: stage0 runs `[0,N)` on `--device`, stage1 runs
`[N,40)` + head on `--device2`. The boundary hidden state `h` (and PLE conv history) is staged
through a pinned host buffer (the SYCL `cudaMemcpy` shim binds the current device's queue, so a
direct cross-device copy is not used). Each stage loads only its own layers' Section-4 experts
(per-expert USM allocation; Section 4 is expert-major so a layer range is strided).

The split is a **sequential pipeline, not overlapped**: the two GPUs never compute at the same
time (stage1 waits for stage0's output). It is therefore a **VRAM-capacity feature, not a
throughput feature** for single-stream decode/prefill.

## Verified numbers — Compact, AOT, PLE, no MTP (bench-gen 32, max-ctx 1024, `STRATA_Q4_RESERVE_MIB=128`)
| config | ctx | prefill tok/s | decode tok/s | VRAM/card |
|---|---:|---:|---:|---:|
| 1×B580 | 64 | 85.7 | 52.75 | 11.67 GiB |
| 1×B580 | 256 | 115.5 | 55.39 | 11.67 GiB |
| 2×B580 split20 | 64 | 73.2 | 48.68 | 6.88 GiB (5.17 free) |
| 2×B580 split20 | 256 | 91.5 | 49.15 | 6.88 GiB |

Decode is slightly slower on 2 GPUs (sequential split + boundary transfer, no overlap). Prefill is
slower still. The split's only benefit is cutting per-card VRAM (11.67 → 6.88 GiB), leaving headroom
for KV cache / larger contexts. (Packing is off by default now — see the packed-S8 note below; the
table was re-measured with packing disabled.)

## TP=2 — expert-parallel tensor parallelism (`--tp 2 --device2 1`)
Both GPUs run **every** layer. The dense trunk (attention, shared expert, norms) is replicated; the
**routed experts are sharded** — dev0 owns experts `[0, n_exp/2)`, dev1 owns `[n_exp/2, n_exp)`.
Non-owned Section-4 slabs stay null and the MoE kernels skip them. Each layer the per-MoE routed
output `I.ye` `[N, top_k, D]` is **all-reduced** (summed) across the two cards so both hold the full
routed result before `moe_merge`. There is no P2P, so the exchange is **host-staged** through a pinned
buffer (D2H dev0 → host add → H2D dev1/dev0); `I.h` is broadcast the same way so dev1 runs the MoE on
identical activations. Result: **lossless** — 16-token greedy decode matches 1-GPU exactly
(`39 33431 1958 55 78 42 58 1435 349 60 266 859 3793 58 14472 588`).

Verified numbers — Compact, AOT, PLE, no MTP (bench-gen 32, max-ctx 1024, `STRATA_Q4_RESERVE_MIB=128`):
| config | ctx | prefill tok/s | decode tok/s | VRAM/card |
|---|---:|---:|---:|---:|
| 1×B580 | 64 | 85.7 | 52.75 | 11.67 GiB |
| 1×B580 | 256 | 115.5 | 55.39 | 11.67 GiB |
| 2×B580 TP=2 | 64 | 70.4 | 36.94 | 8.21 GiB (3.88 free) |
| 2×B580 TP=2 | 256 | 82.1 | 37.43 | 8.21 GiB (3.88 free) |

TP=2 is **slower** than 1-GPU (decode −30 %, prefill −29 %) and slower than the layer split
(36.9 vs 48.7 decode tok/s). The two cards never compute at the same time: the per-layer dependency
chain is `dev0 layer → sync → h broadcast → dev1 MoE → sync → all-reduce → post`, and the host-staged
exchange is bound by the **x4** card. Measured pure PCIe cost (`TPTIMING`, per forward, prefill chunk
N=16 vs decode N=1):
| ctx | all-reduce ms/fwd | h-broadcast ms/fwd | bytes/layer (decode) |
|---|---:|---:|---|
| 64 | 5.09 (decode ≈1.9, prefill ≈30) | 1.48 (decode ≈0.55, prefill ≈8.7) | 320 KiB |
| 256 | 9.41 (decode ≈1.5, prefill ≈24) | 2.43 (decode ≈0.40, prefill ≈6.4) | 320 KiB |

So TP=2 is a **VRAM-capacity feature, not a throughput feature** on this rig: it frees ~3.5 GiB/card
(11.67 → 8.21 GiB) at the cost of ~1/3 of the decode speed. It would only pay off if the routed-expert
weight reads dominated decode time — they do not here (8 of 256 experts ≈ 256 MiB/token, ~0.3 ms at
800 GB/s vs an 18 ms/token budget).

## MTP (speculative, `--mtp ... --spec 2`)
| config | plain tps | mtp tps | speedup | acc1 | acc2 | tok/verify | lossless |
|---|---:|---:|---:|---:|---:|---:|---|
| 1×B580 | 53.83 | 84.24 | 1.56× | 1.000 | 0.900 | 2.82 | PASS |
| 2×B580 split | 55.76 | 94.00 | 1.69× | 1.000 | 1.000 | 2.82 | PASS |

2-GPU MTP is slightly faster than 1-GPU MTP (94 vs 84 mtp_tps): the drafter runs on dev1 while
stage1 of the main model also runs on dev1, keeping the logits→drafter handoff on one device and
halving per-GPU weight-bandwidth pressure. Both configs are lossless (final tokens match plain greedy).

## Tiers that fit
- **Compact (10.96 GB):** fits on 1×B580 (11.88/11.93 GiB used) and comfortably on 2×B580 split.
- **Balanced (21.59 GB):** does NOT fit on 1×B580 (needs 21601 MiB, 11076 free). Does NOT fit on
  2×B580 split either: split 20/20 needs ~11.5 GiB/card (experts ~9.3 + trunk ~1.4 + head), which
  exceeds the 11.93 GiB usable; stage1 OOMs at expert allocation. Does NOT fit on TP=2 either:
  ~5.2 GiB trunk + ~8.2 GiB half-experts ≈ 13.4 GiB/card.
- **Ultra (26.78 GB):** too large for 1, 2 (split or TP) B580.

## PCIe x8-vs-x4 asymmetry (measured, `--pcie-bench 64 10`)
| link | root port | H2D | D2H |
|---|---|---:|---:|
| dev0 (x8) | 0000:00:06.0, PCIe 4.0 x8 | 12.49 GB/s | 12.54 GB/s |
| dev1 (x4) | 0000:80:1c.4, PCIe 4.0 x4 | 6.55 GB/s | 6.56 GB/s |
| dev0→dev1 exchange | host-staged D2H+H2D | **8.68 GB/s effective** (14.4 ms per 64 MiB) | |

The asymmetry is a clean ~2× (x8 vs x4) and the cross-device exchange is pinned by the **x4** card.
For the **layer split** the only cross-GPU traffic is `h` = `N·HD·4` bytes (32 KB/token decode,
512 KB/chunk prefill) → ~5 µs/token, ~0.03 % of an 18 ms/token decode: **negligible**.
For **TP=2** the exchange is 4× bigger (`I.ye` all-reduce = `4·N·top_k·D` bytes + `2·N·HD` for `h`
= 320 KiB/layer at N=1, 5 MiB/layer at N=16) → ~2 ms/token decode and ~25-30 ms/chunk prefill. That
is the dominant TP overhead and it is **asymmetry-bound**: the same all-reduce over two x8 links would
be ~1.4× faster.

## Packed-S8 GEMV (fixed; opt-in)
`build_packed_s8` now packs **S8_K only**. Packing S6_K was the bug: S6_K decodes as
`q - 31.5`, but the int8 repack can only hold `q - 32`, a 0.5/weight bias. With S6 excluded,
TP=2 and split packed runs match the plain greedy tokens exactly (`83 2789 13453 ...`).
Hardware-verified (B580, Compact, `--ids 1,2,3 --gen 8`): unpacked and
`STRATA_Q4_PACK_FORCE=1` both emit `4 5 31 0 198 1 198 1` on TP=2 and on layer split.
Re-check on the rig with `scripts/verify_packed_s8.py` (skips when the model is absent).
Packed S8 remains opt-in (`STRATA_Q4_PACK_FORCE=1`): it duplicates 1.52 GiB/card on TP
(0.52/1.00 GiB on split) and is not consistently faster (TP decode 36.2 vs 37.1 tok/s;
split 54.8 vs 50.1 at ctx64, 52.4 vs 53.8 at ctx256).

## `cudaSetDevice` before the last-streams read must follow the stage
`prefill_prompt_with_mtp` reads `device_last_streams()` after the final prefill chunk. That pointer is
stage1's `h` under `--split` (device 1) but stage0's under TP/single (device 0), so the device is now
chosen with `Q4Engine::last_stream_device()`; a hard-coded `cudaSetDevice(0)` made the split read a
device-1 pointer on device 0's queue and abort in `gdn_run(decode)`.

## Constraints found (all reproduced)
- One B580 has ~11.0 GiB free (12 GB card minus display). `STRATA_Q4_RESERVE_MIB` must be ≤ ~200
  (128 works).
- `--max-tokens` defaults to 256; the warmup prefills `min(256, max_tokens)` tokens, so a small
  `--max-ctx` without an explicit `--max-tokens` fails with "forward: context full".
- `STRATA_Q4_EMBED_HOST=1` is broken in this port ("embed_tokens is not on the device"); leave it off.
- A stale `strata-q4-lite` process holds GPU memory after a killed wrapper; kill it before re-running.

## Local patches to `port/` (keep across rebases)
1. `STRATA_Q4_RESERVE_MIB` / `STRATA_Q4_EMBED_HOST` / `STRATA_Q4_LOAD_EXPERTS` env knobs for `LoadOptions`.
2. Warmup checks `forward_top1`'s return (previously ignored → segfault on `t1.back()` of an empty vector).
3. 2-GPU layer split: `--split`/`--device2` CLI, `Q4Engine::enable_split`, per-stage device context in
   `reset()`/`checkpoint()`/`rollback()`, host-staged boundary transfer, per-expert Section-4 loading.
4. MTP rollback: populate `ids_verify` in `forward_impl` (was declared but never filled → "n_keep out of range").
5. 2-GPU TP=2: `--tp 2` CLI, `Q4Engine::enable_tp` / `tp_allreduce`, expert-sharded Section-4 loading
   (`LoadOptions::expert_lo`/`expert_hi`), host-staged `I.ye` all-reduce + `I.h` broadcast, `tp_timings`.
6. `build_packed_s8` packs S8_K only (S6_K has a 0.5/weight int8 bias) and is opt-in
   (`STRATA_Q4_PACK_FORCE=1`); packed TP/split greedy tokens now match the plain path.
7. `Q4Engine::last_stream_device()` for the post-prefill `device_last_streams()` read (stage-aware).
8. `--pcie-bench MiB [iters]` micro-benchmark (`q4_pcie_bench.cpp`) for the x8/x4 link analysis.
9. Host USM in one context across every GPU (`strata::sy::host_ctx()`): a host buffer bound to a
   single device's context aborts in the Intel OpenCL driver's SVM enqueue (`enqueue_svm.h:308`)
   as soon as another device's queue touches it.
10. `--serve`: the port's own server mode (`q4_serve.hpp`), the same line protocol as the upstream
    `engine/src/q4lite/q4_serve.hpp`, so `terminal/serve/server.py` serves the OpenAI API over it.