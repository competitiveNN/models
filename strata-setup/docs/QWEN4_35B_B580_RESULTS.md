# Qwen4-35B-A3B on 2× Intel Arc Pro B580 — verified results (2026-12-05)

Upstream: strata-src @ `v0.2.28` (`e654c3151`).
Engine: `engine/src/q4lite/sycl/port` (SYCL port of `strata-q4-lite`, the Qwen4-35B-A3B engine).
Model: `~/data/models/strata/Qwen4-35B-A3B-Strata` (Compact / Balanced / Ultra + MTP + PLE-Q4 + Vision).
Host: Core Ultra 7 265KF, 2× Arc Pro B580 12 GB (dev0 = x16 slot running x8, dev1 = x4), 64 GB DDR5.

## Build
```
cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g21 -DQ4LITE_VENDORED_ZSTD=ON
cmake --build build-q4lite-sycl --target strata-q4-lite
```
AOT `bmg_g21` (B580). The AOT link exceeds the 120 s tool timeout; run it detached
(`podman exec -d fedora-toolbox-45 ...`). The `spir64` JIT build is NOT equivalent — it omits
`STRATA_XMX_SG16` and is much slower.

## Run
```
# 1 GPU
ONEAPI_DEVICE_SELECTOR=level_zero:0 STRATA_Q4_RESERVE_MIB=128 \
strata-q4-lite --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --bench-ctx 64,256 --bench-gen 32 --max-tokens 16 --max-ctx 1024 --device 0

# 2 GPU layer split (stage0 [0,20) on dev0, stage1 [20,40)+head on dev1)
... --device 0 --split 20 --device2 1
```

## 2-GPU layer split (ported into the SYCL engine)
`--split N --device2 D` splits the 40 layers: stage0 runs `[0,N)` on `--device`, stage1 runs
`[N,40)` + head on `--device2`. The boundary hidden state `h` (and PLE conv history) is staged
through a pinned host buffer (the SYCL `cudaMemcpy` shim binds the current device's queue, so a
direct cross-device copy is not used). Each stage loads only its own layers' Section-4 experts
(per-expert USM allocation; Section 4 is expert-major so a layer range is strided).

The split is a **sequential pipeline, not overlapped**: the two GPUs never compute at the same
time (stage1 waits for stage0's output). It is therefore a **VRAM-capacity feature, not a
throughput feature** for single-stream decode/prefill.

## Verified numbers — Compact, AOT, no MTP (bench-gen 32, max-ctx 1024)
| config | ctx | prefill tok/s | decode tok/s | VRAM |
|---|---:|---:|---:|---|
| 1×B580 | 64 | 103.2 | 54.15 | 11.88 / 11.93 GiB |
| 1×B580 | 256 | 109.0 | 54.59 | 11.88 / 11.93 GiB |
| 2×B580 split | 64 | 80.3 | 54.28 | ~8.2 GiB/card (3.8 free) |
| 2×B580 split | 256 | 103.5 | 55.50 | ~8.2 GiB/card |

Decode is identical (memory-bound; sequential split reads the same total weight bytes). Prefill is
slightly slower on 2 GPUs (boundary transfer + no overlap). The split's only benefit is halving
per-card VRAM (~8.2 vs ~11.9 GiB), leaving headroom for KV cache / larger contexts.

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
  exceeds the 11.93 GiB usable; stage1 OOMs at expert allocation.
- **Ultra (26.78 GB):** too large for 1 or 2 B580.

## PCIe x8-vs-x4 asymmetry
The only cross-GPU traffic is the per-token boundary tensor `h` = `N·HD·4` bytes (16 KB/token
decode, 256 KB/chunk prefill). Over PCIe 4.0 x4 (~8 GB/s) that is ~2 µs/token — ~0.01 % of the
18.5 ms/token decode time. The x8-vs-x4 asymmetry is **negligible** for this workload; the split is
bound by sequential compute, not by the link.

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