# vLLM Qwen3.8-27B on 2x Intel Arc B580 (12 GB each)

Serving **Qwen3.8-27B AWQ-INT4** (cyankiwi, `Qwen3_5ForConditionalGeneration` with a vision
tower) with vLLM's XPU build, pipeline-parallel 2 (PP2), FP8 KV cache, prefix caching and a
two-tier KV offload (RAM + disk).

This README is the runbook. The upstream author's B70 notes and the full experiment log are in
`instructions.md`; hardware details are in `b580-specs.md`.

---

## 1. What the server is running right now

Started 2026-12-12 07:13 with `VLLM_GRAPH=1` (XPU decode graphs):

| item | value |
|---|---|
| model | `/models/safetensors/Qwen3.8-27B-AWQ-INT4` |
| served name | `Qwen3.8-27B` |
| GPU placement | `ZE_AFFINITY_MASK=0,1` (PP0 on card0, PP1 + lm_head on card1) |
| context / KV pool | 24,576 tokens / **0.5 GiB per card** (pool = 26,624 tokens, 1.08x) |
| graphs | `cudagraph_mode=FULL_DECODE_ONLY`, capture sizes `[1,2,4,8]`, UR L0 **V2** |
| MTP / speculative | **off** (`speculative_config=None`) |
| batch | `max-num-seqs 8`, `max-num-batched-tokens 2048`, `block-size 64` |
| port | `127.0.0.1:8000`, container name `vllm` |

To reproduce exactly this process:

```bash
podman rm -f vllm          # the name must be free
VLLM_GRAPH=1 bash run.sh   # graph mode, 24k/0.5 GiB defaults
```

`bash run.sh` alone starts the same config **without** graphs (eager), which is the default in
the script. Stop with `podman stop vllm`; remove with `podman rm -f vllm`.

Health/warmup: `/health` returns 200 after ~60 s (eager) or ~120–200 s (graphs, Inductor
compile + capture). `run.sh` fires a serial then 4-way warmup in the background.

---

## 2. Prerequisites

- 2x Intel Arc B580 (`/dev/dri`), podman (rootless), 62 GiB host RAM.
- Image, pinned, must already be present (`--pull never`):

  ```
  ghcr.io/greglechin/vllm-xpu@sha256:ca166ccbb3fab58de2002f0a982eae12cc4b7d6ba81887c7e582a8a4db875a7a
  ```

  This is the `edge` tag built 2026-10-25 (vLLM `ae065918`). The newer `next` tag exists but
  was not adopted.
- Model: `/home/fra/data/models/safetensors/Qwen3.8-27B-AWQ-INT4` (mounted as `/models`).
- KV offload disk tier: `/home/fra/data/kvcache` (mounted as `/kvcache`; ~2.9 GB used).
- The five host patches below — **required**, bind-mounted over the image code. Without them the
  server starts but loses the worker-affinity / wna16 / Qwen3.5 fixes:

  ```
  vllm/patches/edge/vllm__wna16_xpu.py
  vllm/patches/edge/vllm__multiproc_executor.py
  vllm/patches/edge/vllm__xpu_worker.py
  vllm/patches/edge/vllm__mamba_utils.py
  vllm/patches/edge/vllm__qwen3_5.py
  ```

  The `patches/edge/` directory contains the author's other mounts (kvo_*, v2_*, gdn_attn,
  schedulers, etc.); they are **not** wired into `run.sh` and must not be assumed active.

`compose.yaml` mirrors the static eager config but is **not used to start the server**: its own
header documents that podman-compose 1.6.0 mishandles `ipc: host` (forces a 64 MiB `/dev/shm`,
too small for the offload tier). It is also stale relative to the running graph process. Use
`run.sh`.

`instructions.md`, `AGENTS.md` and `b580-specs.md` are documentation only.

---

## 3. Effective configuration (`run.sh` defaults)

```
--max-model-len 24576
--kv-cache-memory=536870912          # 0.5 GiB per card
--gpu-memory-utilization 0.75
--kv-cache-dtype fp8
--pipeline-parallel-size 2
--mamba-cache-mode align  --mamba-ssm-cache-dtype float16
--enable-prefix-caching --prefix-cache-retention-interval 6656
--max-num-seqs 8 --max-num-batched-tokens 2048 --block-size 64
--enable-chunked-prefill --long-prefill-token-threshold 4096
--mm-processor-kwargs {"min_pixels":262144,"max_pixels":262144}
--kv-transfer-config TieringOffloadingSpec(cpu 2 GiB, fs /kvcache)
--enforce-eager --compilation-config {"cudagraph_mode":"NONE"}     # VLLM_GRAPH=0
```

Why the reduced context: the weights alone are 9.97 GiB (PP0) and 11.43 GiB (PP1) of 12 GiB.
With the desktop holding ~1.2 GiB on one card, the old 49,152 / 1 GiB config OOMs at the first
warmup (`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` 39 / `..._OUT_OF_RESOURCES` 40). 24,576 / 0.5 GiB
is the largest config found stable. Restore 49k + image support when card0's VRAM is freed:

```bash
podman rm -f vllm
MAX_MODEL_LEN=49152 KV_CACHE_BYTES=1073741824 VLLM_ZE_AFFINITY=1,0 bash run.sh
```

---

## 4. Launcher knobs

All are environment variables read by `run.sh`:

| var | default | meaning |
|---|---|---|
| `VLLM_GRAPH` | `0` | `0` eager; `1` FULL_DECODE_ONLY graphs (auto UR V2); `2` compiled, no graph capture |
| `VLLM_GRAPH_PROBE` | `1` | tiny graph capture before start; falls back to eager on failure |
| `VLLM_UR_V2` | auto | `1` with graphs, else `0`. Graphs are impossible on the V1 adapter |
| `VLLM_CAPTURE_SIZES` | `1,2,4,8` | graph capture batch sizes (auto-extends with MTP) |
| `VLLM_MTP` | `0` | native MTP head, N draft tokens; **unusable here**, see §7 |
| `VLLM_OFFLOAD` | `1` | `0` drops `--kv-transfer-config` entirely |
| `VLLM_ZE_AFFINITY` | `0,1` | physical device order; `0,1` puts the heavy PP1 on the freer card |
| `VLLM_MAX_SEQS` | `8` | `--max-num-seqs` |
| `VLLM_MAX_BATCHED_TOKENS` | `2048` | `--max-num-batched-tokens` |
| `VLLM_NAME` / `VLLM_PORT` | `vllm` / `8000` | container name / API port |
| `VLLM_LOG` | `./vllm.k8s.log` | container log path |
| `VLLM_KVCACHE_DIR` | `/home/fra/data/kvcache` | host side of `/kvcache` |
| `VLLM_RESTART` | `unless-stopped` | podman restart policy (`no` when testing) |
| `MAX_MODEL_LEN` | `24576` | context |
| `KV_CACHE_BYTES` | `536870912` | per-card KV pool (must hold ≥ `MAX_MODEL_LEN`) |

The container also gets the fixed CCL/FI/UR environment (`CCL_TOPO_P2P_ACCESS=0`,
`CCL_SYCL_P2P_LEVEL=0`, `CCL_SYCL_SMALL_BUFS_HOST=1`, `FI_TCP_IFACE=lo`, `CCL_KVS_IFACE=lo`,
`SYCL_UR_USE_LEVEL_ZERO_V2`, `B70_WORKER_AFFINITY=1`, …).

---

## 5. Changes made (2026-12-11 → 2026-12-12)

No image, model or weight change; the setup directory is untracked in the parent git repo and
nothing was committed.

**`run.sh`**

- Removed env vars with no reader in this image: `VLLM_XPU_LM_HEAD_INT8`,
  `VLLM_XPU_LM_HEAD_INT8_SCOPE`, `VLLM_XPU_DRAFT_LM_HEAD_INT4`,
  `VLLM_WORKER_DEVICE_ISOLATION`, `B70_CE_ALLREDUCE`,
  `B70_MIN_KV_CACHE_GROUP_LAYERS`. `B70_WORKER_AFFINITY` stays (the only live B70 switch,
  from the local patches).
- Added parameters: container name/port/restart policy/log path/KV-cache dir/ZE affinity
  (`VLLM_NAME`, `VLLM_PORT`, `VLLM_RESTART`, `VLLM_LOG`, `VLLM_KVCACHE_DIR`,
  `VLLM_ZE_AFFINITY`).
- Added graph modes (`VLLM_GRAPH`), UR V2 selection, graph preflight probe + eager fallback,
  capture-size auto-scaling, `VLLM_MTP`, `VLLM_MAX_SEQS`, `VLLM_MAX_BATCHED_TOKENS`,
  `VLLM_OFFLOAD`.
- Defaults changed: `max-model-len` 49152 → **24576**, `kv-cache-memory` 1 GiB → **0.5 GiB**,
  `ZE_AFFINITY_MASK` `1,0` → **`0,1`** (see §3/§6).
- Flush `/dev/shm/vllm_offload_*` / `psm_*` only when no container of the given name runs.

**`compose.yaml`**

- `ZE_AFFINITY_MASK` → `0,1`, `--max-model-len` → 24576, `--kv-cache-memory` → 536870912.
- Removed the same dead env vars. Still pins eager; not used to start the service.

**`instructions.md` / `README.md`**

- Added B580 applicability, XPU-graph implementation/validation, and MTP findings (this file
  supersedes the old README instruction dump; the B70 notes remain in `instructions.md`).

---

## 6. Measured behaviour / known limits

| test | eager | graphs |
|---|---|---|
| 1×64 tokens | 19.7 tok/s | 18.4–19.4 tok/s |
| 4×32 aggregate | 36 tok/s | 36 tok/s |
| 8×32 aggregate | 67.5 tok/s | 60–68 tok/s |
| prefill (4k prompt) | ~1.35k tok/s | — |

- Graphs require the **UR Level Zero V2 adapter** (`SYCL_UR_USE_LEVEL_ZERO_V2=1`). With V1 the
  device reports no `UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP` and vLLM aborts at
  `capture_begin`. Graphs gave **no decode speedup** on B580; they are enabled opt-in only.
- **Media is broken under UR V2**: image requests hang (eager V2) or raise
  `Error during index put operation` in `_merge_multimodal_embeddings` (graph V2). It is
  adapter-level (reproduced with the V1 model runner). Expected to work on V1 eager with
  enough VRAM (the old 49k/1 GiB config).
- `VLLM_GRAPH=2` (compiled, no graphs) hangs at startup on this stack.
- **MTP**: the checkpoint has a native 0.791 GiB BF16 head (`mtp_num_hidden_layers: 1`). It
  loads (`num_speculative_tokens: 1`, acceptance ~2.0) but throughput collapses to 0.2 tok/s
  even when the head is resident — unusable. Keep `VLLM_MTP=0`.
- `B70_DECODE_SHARE`, `B70_CE_*`, the `vllm__kvo_*` mounts and the int8 lm_head switches are
  not present/read in this image; setting them is a silent no-op.
- Keep `CCL_TOPO_P2P_ACCESS=0` + `CCL_SYCL_P2P_LEVEL=0` (P2P/IPC hit
  `zeMemOpenIpcHandle ZE_RESULT_ERROR_INVALID_ARGUMENT`). Keep the RAM tier at 2 GiB (host swap
  is full; a 9 GiB mlocked tier livelocks).
- Do **not** trust `xpu-smi` “GPU Memory Used” (reads ~99% even when healthy); judge by decode
  rate. `torch.xpu.mem_get_info()` inside the image is the useful runtime check.

---

## 7. Troubleshooting

- **`container name "vllm" is already in use`** — `run.sh` does not replace containers:
  `podman rm -f vllm` first.
- **Health 200 but requests hang** — check the log for `EngineDeadError`; a dead engine can
  leave the API server answering health checks. `podman ps` + `vllm.k8s.log`.
- **`ValueError: To serve at least one request with the model's max seq len …`** — the KV pool is
  smaller than the context needs. Raise `KV_CACHE_BYTES` (if VRAM allows) or lower
  `MAX_MODEL_LEN`. With MTP the KV cost per token rises ~30%.
- **`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` (39) / `..._OUT_OF_RESOURCES` (40)** — free desktop
  VRAM (browser/Stremio/Plasma) or lower KV/context. The first warmup is where it surfaces.
- **Graph start falls back to eager** — the probe failed; check the stderr line
  `XPU graph probe failed` and the UR adapter selection.
- **Stale `/dev/shm`** — killed engines leave `vllm_offload_*.mmap` / `psm_*` in tmpfs (RAM).
  `run.sh` prunes them only when no container of that name is running; never delete a live
  engine's files.
- **Disk KV cache** — wipe `/home/fra/data/kvcache/*` after changing image, model, KV dtype or
  drafter; the stored files do not record those.
- **Logs**: `log/vllm.k8s.log` (current) and `log/vllm.k8s.prev*.log`; graph/MTP experiments
  are in `log/graph-test*.log`, `log/eager-*-test.log`, `log/compile-v1-test.log`.

---

## 8. GLA-g2-INT4 build (this folder, 2026-12-12)

This copy targets `Qwen3.8-27B-GLA-g2-INT4` — **GLA = Grouped Latent Attention** (arch `Qwen3_5MLAForConditionalGeneration`), not the
stock Qwen3.8 in sections 1–7.

- **Model dir**: `/home/fra/data/models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU` (reconstructed).
- **Plugin**: vendored in `./plugin` (rebased `sootaugur/qwen-mla-vllm`). Required env:
  `VLLM_PLUGINS=qwen_mla`, `PYTHONPATH=/plugin/site:/plugin`, mount `./plugin:/plugin:ro,Z`.
- **Quant**: `group_0` stays 4-bit gs32; `group_1` (full-attn q/k/v/o_proj + layers 56–63 MLP) is
  8-bit **uint8b128 (zero-point 128)** — not two's complement. XPU has no INT8 W8A16 kernel, so it
  is converted to **per-channel FP8** (`fp8_gemm_w8a16`, validated correct on B580) by
  `convert_int8_to_fp8.py`, then `fix_fp8_index.py` rebuilds the index. Re-run both if the source
  checkpoint changes.
- **Launcher**: `run.sh` (port 8020, container `vllm-gla-real`, TP2, eager). Defaults
  `GPUMEM=0.92 OFFLOAD_GB=0 MAXLEN=1024 MAX_SEQS=1 TP=2 PP=1 DTYPE=bfloat16`; all overridable
  via env. In a
  Toolbox it re-execs under `systemd-run --user` (direct host podman fails: `libsubid.so.6` /
  read-only libpod); `--replace` makes restarts idempotent.

Measured single-stream decode (warm): **~13.4 tok/s** (13.3-13.6) with zero offload + per-module `torch.compile` fusion (`QWEN_MLA_COMPILE=1`; first request pays ~43 s JIT). `group_1` was converted
FP8->int4 (gs32) to save ~0.85 GiB/GPU so the 21.3 GiB model fits in 2x12 GiB (9.22 GiB/GPU).
CPU offload over the x4 link had been the dominant cost: 1.5 GiB -> 2.99, 0.4 GiB -> 6.8,
0 offload -> 12.3 tok/s (4.1x). Quality checked: Tokyo / 391 / 4 all correct.

Why slower / what does NOT help (all measured):

| variant | result |
|---|---|
| TP2, zero-offload defaults (group_1 int4, `QWEN_MLA_COMPILE=1`), ctx 1024 | **~13.4 tok/s** |
| TP2, `OFFLOAD_GB=0.4` (FP8 group_1), ctx 1024 | ~6.8 tok/s |
| TP2, `OFFLOAD_GB=1.5` (original) | ~2.99 tok/s |
| torch.compile (no graphs), offload 2 GiB, ctx 1024 | ~2.0 tok/s |
| CUDA graphs | OOM at KV-cache check |
| **PP2** (`TP=1 PP=2`, offload 6 GiB, ctx 512) | starts; **0.63 tok/s** single-stream |
| **MTP** spec decode (k=3) | ~0.13 tok/s (unusable) |
| **n-gram** spec decode (k=4) | `DEVICE_LOST` at startup |

- Memory wall: the model is ~19 GB (~9.5 GB/GPU at TP2) against ~10.3 GB free, so compile buffers
  and graph capture cannot coexist with a KV block. Offload is cheap here (~84 MB/s PCIe).
- **Pipeline parallel** now starts (PP0 4.3 / PP1 7.3 GiB with 6 GiB offload) but is slower
  single-stream (0.63 tok/s): stages run sequentially with a per-token handoff (pipeline bubble),
  and the embedding/`lm_head` are unsharded so it needs 6 GiB offload. Throughput-only mode.
- **Speculative decoding** is not viable: MTP runs at ~0.13 tok/s; n-gram trips a device-lost on
  the multi-row verify path. The GLA verify kernel (`qrows>1`) is unusable on this stack.
- **Verified AWQ baseline**: AWQ-INT4 at TP2 measures **17.96 tok/s** on this box (foreground
  launcher; the `run.sh` `-d` + systemd-collect teardown was the earlier hang). Attention-path patches (edge fla) and plugin knobs
  (`ALIGN_FREE`, `GDN_META_CACHE`, GDN `sycl`) were re-tested at zero offload and give no change
  (12.3-13.1 vs 12.8 tok/s); see
  `VERIFICATION.md`. GLA uses the
  **same** `XPUwNa16` int4 kernel, so the ~1.4x gap is the GLA (grouped latent attention)/GDN path (Triton) + FP8
  `group_1`, not the quant kernel.

Treat GLA-g2 as a **correctness result with linear concurrency scaling**; keep the AWQ-INT4
folder as the single-stream production model. Both cannot run at once (VRAM).

---

## 9. Performance analysis (xmxmon, 2026-12-12)

Measured with `meatposes/xmxmon` (Level Zero metric streamers; needs
`sysctl dev.xe.observation_paranoid=0`). While decoding 1 stream:

| metric | value | reading |
|---|---|---|
| VRAM read | ~21 GB/s | of ~456 GB/s — **not** bandwidth-bound |
| GPU_BUSY | ~72% | |
| XVE (vector engine) active | ~12.6% | compute units mostly idle |
| XVE stall | ~28% | latency/sync stalls |
| kernel dispatch overhead | ~0% | not launch-bound |
| offload PCIe (GPU→sysmem) | ~84 MB/s | CPU offload is **cheap** here |

Verdict: batch-1 decode is **operand-prep bound**, not bandwidth- or dispatch-bound.
`VectorEngineProfile`: XMX is used (BF16) but **prep work / XMX ≈ 7.7×** (dense-matmul floor
0.03) and XVE_ACTIVE ≈ 1.2% — the W4/FP8 dequant, not the matmul, dominates. The GLA decode path
is Triton-only on XPU (flashinfer needs CUDA) and one GPU sits on x4, so TP all-reduce serializes
the pair. Shrinking weights does not help; amortizing dequant across more tokens (batching) does.

### Concurrency scales ~linearly (the real throughput lever)

`MAX_SEQS=8 MAXLEN=1024 OFFLOAD_GB=2`, warm, 32-48 tok/request:

| concurrency | aggregate |
|---|---|
| 1 | 1.9–2.1 tok/s |
| 2 | 4.1 tok/s |
| 4 | 7.3–8.3 tok/s |
| 8 | **14.0 tok/s** |
| 16 | 15.1 tok/s (knee; `MAX_SEQS=8` splits this into two waves) |

Per-request speed is unchanged; batching amortizes the per-token attention/dequant work.
Throughput mode: `MAX_SEQS=8 MAXLEN=1024 OFFLOAD_GB=2 ./run.sh`. The verified AWQ TP2 baseline is
17.96 tok/s; GLA's gap is its GLA/GDN attention kernels (same int4 GEMM as AWQ), so the axis to
scale today is aggregate (knee ~14-15 tok/s at c>=8) and the next fix is the attention path.

Correctness evidence: `VERIFICATION.md` — on `xpu:0`: INT8→FP8 error bounds PASS; decode numerics
PASS (ranks 256/768/1792); rank-1792 two-pass PASS (6 cases); FP8-KV PASS (11 cases, bf16+e4m3).
`test_fi_partial_rope` is CUDA-only (needs `flashinfer`). All tests select `xpu:0` via
`QWEN_MLA_TEST_DEVICE`; the wide-GLA (grouped latent) path uses the `_small_smem` XPU fix.

Every unresolved shortfall (single-stream parity, MTP, n-gram, compile/graphs, PP2) is
tabulated as an irreducible B580/XPU-GLA limit, with citations, in `VERIFICATION.md`
"Irreducible limits" table.

### Launcher knobs (`run.sh`)

`GPUMEM` (0.92), `OFFLOAD_GB` (0), `MAXLEN` (1024), `MAX_SEQS` (1), `TP` (2), `PP` (1), `DTYPE`
(bfloat16). Zero offload + `group_1` int4 fits at ~9.2 GiB/GPU and reaches ~12.8 tok/s. If other
GPU apps hold VRAM, lower `GPUMEM` (e.g. 0.88) or set `OFFLOAD_GB` > 0.

### Operator notes

- The server adopts the model's `generation_config.json` sampling defaults (temperature 1.0,
  top_k 20, top_p 0.95) unless clients pass their own; add `--generation-config vllm` to use
  vLLM defaults instead. `double free or corruption` appears only when an engine is force-killed
  mid-init (e.g. a failed startup), not in a healthy run.

- **Startup hang / `No available shared memory broadcast block found in 60s`**: stale
  `/dev/shm/psm_*` and `sem.loky-*` from a killed engine stall oneCCL. Remove them
  (`podman run --rm --ipc host ... rm -f /dev/shm/psm_* /dev/shm/sem.loky-*`) before restarting.
- **`Free memory ... less than desired GPU memory utilization`**: desktop apps took ~1 GiB;
  lower `GPUMEM` or close them. `torch.xpu.mem_get_info` inside the image reports the true free VRAM.
