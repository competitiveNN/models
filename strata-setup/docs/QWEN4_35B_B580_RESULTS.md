# Qwen4-35B-A3B on 2x Intel Arc Pro B580 - verified results (2026-12-16)

Upstream: strata-src @ v0.2.33 (4f07a6b182), engine 0.1.83.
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
SVM queue; the compiler path is required too, else the UR Level-Zero adapter does not load and the
engine finds no device: "No device of requested type available"). The AOT link exceeds the 120 s tool
timeout; run it detached. The `spir64` JIT build is NOT equivalent — it omits `STRATA_XMX_SG16` and is
much slower.

## Run
```
# 1 GPU
ONEAPI_DEVICE_SELECTOR=level_zero:0 STRATA_Q4_RESERVE_MIB=128 \
strata-q4-lite --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --ple-io mmap \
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
./run-qwen4-35b-2gpu.sh --ctx 64k        # a 64k window (the default is 256k)
```
The run config carries the prefill settings that the measurements above chose: `--ple-io mmap`,
the chunk (`--max-tokens`: 1024 up to a 64k window, 512 up to 128k, 256 above),
`STRATA_PROMPT_ATTN_XMX=32` and `STRATA_Q4_PACK_FORCE=1`. Each has an environment override
(`PLE_IO`, `CHUNK`, `XMX_CELLS`, `PACK`).
The script checks the engine binary and the model files, converts the model's
Hugging Face tokenizer into the pack's `tokenizer/` (vocab.json, merges.txt,
token_type.json) with Strata's own converter (`pre "qwen35"`), writes the run
config (`configs/qwen4-35b-a3b-<mode>-2gpu.json`) and serves on
`127.0.0.1:8095` (`--api-key sk-local-123`).

Measured through the HTTP API (2× B580, layer split 20, ctx 8192):
`"what is the capital of France?"` → a correct one-sentence answer with
`reasoning_content`, 33 prompt tokens at 111 tok/s prefill and 52 tokens at
**47.6 tok/s decode** (the split's bench figure is 48.68).

The context window defaults to **65536 (64k)**; `--ctx 64k` forces it and
`--ctx 256k` gives the long window. The KV/attention state is sized from
`--max-ctx`, and the runtime VRAM reserve is now estimated **per stage** from the
layers each card actually holds, so a split no longer reserves the full 40-layer
model and the window is not spuriously clamped. At 256k the split holds 10.15 GiB
on card 0 and 9.92 GiB on card 1 (of 11.93 usable), so the whole window is
resident on the cards. Measured there: a 10,601-token prompt prefilled at
338 tok/s and decoded at 52 tok/s, with a correct answer.

**int8 KV (`STRATA_Q4_KV_INT8`).** For long windows the run script turns this on
by default (ctx > 128k) and widens the prefill chunk to 2048. It stores the QSA
K/V pools as int8 codes with one fp16 scale per 64 values (per cell, per KV head)
instead of fp16, halving the KV pool (about 1.6 GiB/card saved at 256k) so a
2048-token chunk fits where fp16 only allowed 1024. Only storage changes: the
gathered cells are dequantized into the same fp16 scratch the attention kernels
already read, so `qsa_attend` and the native adapter are untouched; `head_dim`
must be a multiple of 64. The serve-route test asserts the launcher sets
`STRATA_Q4_KV_INT8` for long windows; end-to-end 256k throughput with int8 KV is
pending a GPU run.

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

## Prefill: what made it 2x faster (2026-12-09)

Prefill was the weak spot: ~180-250 tok/s at every window. Four changes, each measured on this
rig (2× B580, layer split 20, Compact, AOT `bmg_g21`, Level Zero backend):

**1. The PLE table must live in RAM (`--ple-io mmap`).** The 10.7 GiB n-gram table sits on the
pool (a bcachefs on a USB HDD). The default `direct` mode reads it with unbuffered 4 KiB reads,
so every prefill chunk pays the pool's latency. `mmap` maps the table and faults it in at
startup (the engine's `PleIoOptions::lock` asks for `mlock`; with `RLIMIT_MEMLOCK=8 MiB` the lock
fails and the pages stay reclaimable - still 1.7x faster). The flag is new in the port
(`q4_main.cpp`: `--ple-io mmap|direct`); the server passes it (`STRATA_SERVE_FLAGS`).

| prompt (novel text) | direct | mmap |
|---|---:|---:|
| 14,765 tokens | 203.4 tok/s | 468.8 tok/s |
| 29,735 tokens | 231.5 tok/s | 456.6 tok/s |

A *repetitive* prompt hides the difference (the same n-gram rows come back from the reader's
row cache): 370.5 tok/s direct vs 492.1 tok/s mmap at 4,593 tokens, where the gain is the other
three changes below.

**2. A bigger prefill chunk** (the engine's `--max-tokens`; the serve path uses it as the chunk
size). The routed experts' weights are read once per chunk, so a bigger chunk reads them for
more tokens: at ctx 8192, 256 → 353, 512 → 375, 1024 → 393, 2048 → 399 tok/s (before the
attention change). **This holds for the Compact repack only.** The Balanced repack keeps ~11.5 GiB of experts in pinned host memory and re-streams them per layer, so there a *smaller* chunk is faster (Balanced split20: 1024→291, 512→429, ~320→454 tok/s). The chunk is not a universal "bigger is better" knob; the repack's expert placement sets the optimum. The chunk's activations and the KV cache share the card, so the run script
pairs the chunk with the window: 2048 up to 32k, 1024 up to 128k, and at 256k 2048 with int8 KV
(or 1024 with fp16 KV, which leaves only ~0.12 GiB free).

**3. The prompt attention's chunk size** (`STRATA_PROMPT_ATTN_XMX`). The XMX kernel stages the
selected KV cells in local memory: 64 cells need 122880 of the 131072 bytes a core has, so one
work-group at a time. 32 cells (86784 bytes) measured faster: at ctx 8192, chunk 1024:
64 cells → 391 tok/s, **32 cells → 473 tok/s**, 16 cells → 433 tok/s. The 16-cell mode is new
in this port (the kernel is templated on the chunk size); the default is unchanged, the run
config asks for 32.

**4. The packed-S8 GEMM** (`STRATA_Q4_PACK_FORCE=1`) for the dense projections. Packed, the
trunk's S8_K matrices run on the XMX GEMM (`gemm_s8p_xmx`) for a prefill chunk instead of the
per-token GEMV: at ctx 8192, 474 → **517 tok/s** and 52.7 → 56.5 decode tok/s. It costs
0.52 GiB/card (stage 0) and 1.00 GiB (stage 1) of duplicated VRAM.

### The numbers after all four (CLI bench, `--bench-ctx`)
| ctx | chunk | attention | packed | prefill tok/s | decode tok/s | VRAM/card |
|---:|---:|---|---|---:|---:|---:|
| 8192 | 256 | 64 cells | no | 353.5 | 55.5 | 6.09 GiB |
| 8192 | 1024 | 64 cells | no | 391.1 | 53.5 | 8.64 GiB |
| 8192 | 1024 | 32 cells | no | 473.0 | 52.8 | 8.63 GiB |
| 8192 | 1024 | 32 cells | yes | **517.5** | 56.5 | 9.64 GiB |
| 65536 | 1024 | 32 cells | no | 438.3 | 50.4 | 8.98 GiB |
| 65536 | 1024 | 32 cells | yes | **473.1** | 55.7 | 9.99 GiB |

### Through the OpenAI API (`run-qwen4-35b-2gpu.sh`, layer split 20)
| prompt | before | after |
|---|---:|---:|
| 4,593 tokens | 370.5 tok/s | 509.0 tok/s |
| 9,143 tokens | 354.6 tok/s | 490.3 tok/s |
| 14,765 tokens (novel) | 203.4 tok/s | 500.0 tok/s |
| 29,735 tokens (novel) | 231.5 tok/s | 468.1 tok/s |
| 54,277 tokens (novel, 64k server) | - | **440.5 tok/s** (123 s) |
| 53,594 tokens (novel, 64k server, `scripts/bench-prefill-novel.py`) | - | **469.0 tok/s** (114 s, decode 54.9 tok/s) |

The "before" column is the same rig with `--ple-io direct`, chunk 256, 64-cell attention and no
packing. Note that the server keeps the KV of the earlier requests: the same 14,765-token prompt
measures 500 tok/s on a fresh server and ~405 tok/s after ~45k tokens of earlier prompts (the
attention scans the longer window).

### Which repack the 470-520 numbers are, and the Balanced gap

The CLI-bench table above is the **Compact** repack (`Qwen4-35B-A3B-Compact.strata`). It is the fastest layout for this rig and the source of the ~470-520 tok/s figures. The **Balanced** repack (`Qwen4-35B-A3B-Balanced.strata`) is a wider layout that leaves ~69% of its routed-expert bytes in pinned host memory, and it is much slower — the difference is expert placement, not the port.

Same rig, same command (`--bench-ctx 8192 --bench-gen 32 --max-tokens N --max-ctx 8192`, PLE mmap, 32-cell prompt attn, `STRATA_Q4_RESERVE_MIB=128`), measured 2026-12-18:

| config | prefill tok/s | decode tok/s | expert placement (from the load line) |
|---|---:|---:|---|
| Compact, 1 GPU, chunk 1024 | 496.3 | 55.2 | 8622 VRAM / 1090 host, 3.7 MiB/tok |
| Compact, split20, chunk 2048 | 528.3 | 53.5 | - |
| Balanced, 1 GPU, chunk 1024 | 69.1 | 22.0 | 3180 VRAM / 7060 host, **203.6 MiB/tok** |
| Balanced, split20, chunk 1024 | 291.7 | 46.9 | 4591 VRAM / 529 host, 2.4 MiB/tok |
| Balanced, split20, chunk 2048 | 130.1 | 30.0 | 529 host -> cliff |
| Balanced, split20, chunk 4096 | 46.3 | 15.3 | 529 host -> cliff |

Root cause: the Balanced repack keeps ~11.5 GiB of expert weights in pinned host memory. Every prefill chunk streams them over PCIe (~12.5 GB/s dev0), so prefill is bandwidth-bound at ~200 MiB/tok. `--split 20` gives stage1 its own expert pool and moves ~4591 experts onto the cards, recovering ~4x (291 tok/s at chunk 1024). The chunk "large-N cliff" (1024→2048→4096) is an artifact of that host-resident expert stream, not attention scaling: Compact has no cliff.

Two knobs that do NOT work as expected: `--expert-frac F` only sets the non-elastic expert pool (q4_main.cpp:699) and is ignored on the default elastic path; `--vram-budget` replaces, not adds to, the free-memory-based prefix, so 0.90 cap left only 0.90 GiB of experts. Keep experts on the card via `--split` or a lower `--vram-reserve-mib`.

`--prefill-pipe r` (layer-major pipeline, release-notes-0.2.7) is in `engine/src/prefill/prefill.cpp` (Ling/Flash-Next server) and is NOT in the q4-lite bench path, so it was not testable here; the built q4-lite binary is also older than its source (`--prefill-yield-tokens` is in source but not the binary).

### The goal of 2000 tok/s at 64k is still far: 440-470 tok/s is where the port is today. The stage
profile (`STRATA_Q4_STAGE_PROF=1`, ctx 8192, chunk 1024) puts the time in the routed experts
(24.6%, the bucket called `moe_merge` also holds the expert GEMMs), the QSA attention (21.0%),
the gated-delta-net scan (15.2% + 10.1% + 3.9% + 3.6%) and the hyper-connection mix (9.4%).

Read those buckets as **host time between full stream syncs** (`q4_stageprof.hpp:36-43`), not as
per-kernel times: the `moe_merge` bucket in particular holds the shared-expert down-GEMV, the merge
itself and the sync overhead. The syncs also depress the absolute rates, so the shares are the only
comparable numbers - and they are not comparable across an `act_q8` (per-pair GEMV) and a grouped
run without re-measuring.

**Where the remaining time is (roofline, not guesswork).** The dense trunk's XMX GEMM
(`gemm_s8p_xmx`) is already at its roofline: ~503 packed matrices and 3.61 TFLOP per 1024-token
chunk is ~31 ms of XMX time against ~110-117 TFLOPS peak - under 2% of the ~1.98 s that chunk
costs at 517 tok/s. Do not spend more effort there. The real remaining costs are the routed
experts (the grouped XMX tile is 16 pairs wide, so the expert weights are re-read ~2.9x; a 32-pair
tile is the fix) and the GDN scan (chunk-serial, no inter-chunk level).

Also note: `--act-q8` is slower (474 -> 456 tok/s) **not** because of the trunk - at N=1024 the
trunk path is unchanged - but because `moe_routed()` then sends the routed experts onto the Q8
dp4a scalar kernels instead of the XMX grouped path.

### Measuring it yourself

`scripts/bench-prefill-novel.py` sends a **novel** (random-word) prompt, so the PLE n-gram
reader cannot serve it from its row cache - a repetitive prompt flatters the numbers.

```sh
# terminal 1
./run-qwen4-35b-2gpu.sh --ctx 64k
# terminal 2
python3 scripts/bench-prefill-novel.py --tokens 54000
```

`--tokens` is the prompt length in *tokens* (the script writes 1/1.57 of that many words).
The knobs to A/B are environment variables of the run script: `PLE_IO` (`mmap`|`direct`),
`CHUNK` (the prefill chunk), `XMX_CELLS` (16|32|64) and `PACK` (0|1).

### Reading the profilers (they do not cover the same kernels)

* `STRATA_Q4_STAGE_PROF=1` (host-side, syncs after every stage) gives the *stage* shares:
  `moe_merge`, `qsa_attention`, `gdn_*`, `hc_mix`, `ple`. Its absolute rates are lower than the
  server's (the syncs cost speed) - read the shares, not the rates.
* `STRATA_KPROF=1` prints a per-kernel GPU table (`engine/sycl/include/strata/kprof.hpp`), but
  it only sees the kernels that go through `strata::kprof::kp()` - that is the QSA family in
  `engine/sycl/src/kernels/cuda/`. **The port's own kernels do not**: the trunk's XMX GEMM
  (`launch_s8p_xmx_tn`), the GDN kernels and the MoE kernels are launched through
  `sy::launch(...)` / `queue::submit(...)` in `engine/src/q4lite/sycl/port/sycl/q4_sy_*.cpp`
  and are therefore missing from the table. Its "96% qsa_prompt_attn_xmx" line is 96% of the
  *recorded* kernels, not of the GPU time; the unprofiled remainder shows up as the phase's
  `gap`. The port's own per-kernel timer needs the `STRATA_SY_PROFILE` build flag
  (`engine/src/ling32/sycl/ling32_sy.hpp`), which is not in the default build.


## Packed-S8 GEMV (fixed; opt-in)
`build_packed_s8` now packs **S8_K only**. Packing S6_K was the bug: S6_K decodes as
`q - 31.5`, but the int8 repack can only hold `q - 32`, a 0.5/weight bias. With S6 excluded,
TP=2 and split packed runs match the plain greedy tokens exactly (`83 2789 13453 ...`).
Hardware-verified (B580, Compact, `--ids 1,2,3 --gen 8`): unpacked and
`STRATA_Q4_PACK_FORCE=1` both emit `4 5 31 0 198 1 198 1` on TP=2 and on layer split.
Re-check on the rig with `scripts/verify_packed_s8.py` (skips when the model is absent).
Packed S8 remains opt-in (`STRATA_Q4_PACK_FORCE=1`): it duplicates 1.52 GiB/card on TP
(0.52/1.00 GiB on split) and is not consistently faster on *decode* (TP decode 36.2 vs 37.1 tok/s;
split 54.8 vs 50.1 at ctx64, 52.4 vs 53.8 at ctx256). On a **prefill chunk** it is faster: the
dense projections then run on the XMX GEMM instead of the per-token GEMV (measured 2026-12-09:
474 → 517 tok/s and 52.7 → 56.5 decode tok/s at ctx 8192, chunk 1024; see the prefill section).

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
10. `--serve`: the port's own server mode (`q4_serve_sy.hpp`), the same line protocol as the upstream
    `engine/src/q4lite/q4_serve.hpp`, so `terminal/serve/server.py` serves the OpenAI API over it.
11. int8 KV (`STRATA_Q4_KV_INT8`): QSA K/V pools stored as int8 codes + one fp16 scale per 64 values
    (`kv_q8` kernels), halving the KV pool; `AttnState.k_q/v_q/k_scale/v_scale`, gated on `head_dim % 64`.
12. Per-stage runtime VRAM reserve: `Q4Engine::estimate_runtime_vram_bytes(cfg, opt, layer_lo, layer_hi)`
    sizes a split/TP stage from its owned layers; `q4_main` clamps/reserves on the per-stage worst case.


## Update 2026-12-16: strata-src v0.2.33
strata-src is updated to upstream v0.2.33 (engine 0.1.83) and the 2-GPU layer split/TP patches are ported.
Latest port includes MTP, Vision, Loop, DFlash2, Tier A/B expert placement and the new q4_serve_sy.hpp line-protocol server.
Loop and DFlash2 are rejected with --split/--tp; MTP works with split (SPEC-CHECK PASS on the smoke prompt).
Split and TP both match the 1-GPU greedy tokens 4 5 31 0 for --ids 1,2,3 --gen 4.

Measured 2026-12-16: Compact AOT bmg_g21, ple-io mmap, XMX32 (ESIMD=0), PACK1, ctx 8192, chunk 1024, bench-gen 32:
- single: 463.2 prefill, 51.74 decode tok/s, 11.03 GiB, tier B.
- split20: 478.3 prefill, 50.99 decode tok/s, 6.95 GiB, tier A.
- TP=2: 254.6 prefill, 36.26 decode tok/s, 8.04 GiB, tier A.
- Note: STRATA_PROMPT_ATTN_ESIMD=0 is required for the XMX path (upstream default ESIMD measured ~382 split / ~228 TP prefill). XMX32 beats 16 (439.4) and 64 (396.3) on split prefill.

## Update 2026-12-17: int8 KV + per-stage VRAM reserve for 256k
The QSA K/V pools can be stored as int8 (`STRATA_Q4_KV_INT8=1`, int8 codes + one fp16 scale per 64
values), halving the KV pool (~1.6 GiB/card at 256k) so a 2048-token prefill chunk fits; the run
script enables it by default above 128k. The runtime VRAM reserve is now estimated per stage from the
layers each card owns, so a split/TP run no longer clamps the window to the full-model requirement.
Both changes are in the engine (`q4_attn`, `q4_engine`, `q4_main`, `q4_sy_attn`, `q4_mixers_fn`) and
guarded by the serve-route config test; end-to-end 256k throughput with int8 KV is pending a GPU run.
