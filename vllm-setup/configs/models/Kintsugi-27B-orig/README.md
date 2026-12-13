# Kintsugi-27B on 2x Intel Arc Pro B580 (12 GB each)

Serving **Kintsugi-27B-INT4** — a new int4 checkpoint built from the public
`Kintsugi-27B` GGUF (Escha W2 trellis quant) on top of the Qwen3.8-27B BF16 weights —
with vLLM's XPU build, pipeline-parallel 2 (PP2), FP8 KV cache and prefix caching.

This README is the runbook. Hardware details are in `b580-specs.md`; the conversion and
quantization tooling is in `tools/`; the conversion log is `log/convert.log`.

---

## 1. Pipeline

```
GGUF (Escha W2 / EXL3 trellis)
  -> tools/convert_kintsugi_to_safetensors.py   decode to BF16 safetensors (14 shards)
  -> tools/quantize_int4.py                     pack to compressed-tensors int4 gs32
  -> run.sh                                     serve with vLLM XPU (PP2)
```

| stage | tool | output |
|---|---|---|
| GGUF -> BF16 | `tools/convert_kintsugi_to_safetensors.py` | `/home/fra/data/models/safetensors/Kintsugi-27B` (54.3 GiB) |
| BF16 -> int4 | `tools/quantize_int4.py` | `/home/fra/data/models/safetensors/Kintsugi-27B-INT4` (19.53 GiB) |

The decoder (`tools/escha_codec.py`) inverts the Escha W2 pack: 16x16 tiles, MCG codebook,
128-point Sylvester-Hadamard transform, `rin`/`rout` per-channel scales, V-head permutation
on GDN layers. GGUF access helpers and the safetensors writer are in `tools/gguf_io.py`.

### Fidelity (BF16 step, `tools/verify_vs_base.py` vs `Qwen3.8-27B`)

400 escha-decoded projections: **cos 0.9477-0.9608 for K=2 tiles** (median 0.9581) and
**0.9862-0.9905 for K=3** (median 0.9897). The 789 of 799 verbatim-copied tensors are exact.
Round-tripping the int4 checkpoint back to dense (the writer's own dequant path) gives a
relative error of **0.08** against the BF16 decode, i.e. the pack-quantized gs32 step adds only
the usual group-32 error term on top of the Escha reconstruction.

## 2. Serving

```
podman rm -f kintsugi
bash run.sh                       # eager, PP2, 24576 ctx, 1 GiB KV/card
```

Health 200 in ~60-90 s. First decode is slow (GDN Triton JIT warmup, ~9 tok/s);
`run.sh` fires a serial + 8-way warmup so steady state is reached before real traffic.

| item | value |
|---|---|
| model | `/models/safetensors/Kintsugi-27B-INT4` |
| served name | `Kintsugi-27B` |
| weights per card | PP0 9.93 GiB, PP1 11.43 GiB (of 12 GiB) |
| context / KV pool | 24,576 tokens / 53,248 tokens |
| backend | eager (`compilation_config cudagraph_mode=NONE`), FlashAttention, fp8 KV |
| batch | `max-num-seqs 8`, `max-num-batched-tokens 2048`, block-size 64 |

## 3. Measured throughput (2x B580, PP2)

| test | result |
|---|---|
| 1x256 decode (steady) | **~20.1 tok/s** |
| 1x256 decode (first request) | ~9 tok/s (Triton JIT warmup) |
| 8x128 aggregate | **~60 tok/s** |
| 16x64 aggregate | **~93 tok/s** |
| prefill, 18k-token prompt | ~2.4k tok/s |

`max-num-seqs 8` is the main win: it doubles aggregate decode vs `max-num-seqs 4`
(~34 -> ~60 tok/s at 8 concurrency). Graphs (`VLLM_GRAPH=1`) still give no decode speedup
on this adapter and media hangs under UR V2 — keep eager.

## 4. Launcher knobs (env vars read by `run.sh`)

| var | default | meaning |
|---|---|---|
| `VLLM_IMAGE` | `d8782da49086` | local vllm-xpu image id (`--pull never`) |
| `VLLM_MODEL` | `/models/safetensors/Kintsugi-27B-INT4` | checkpoint path |
| `VLLM_NAME` / `VLLM_PORT` / `VLLM_LOG` | `kintsugi` / `8001` / `log/vllm.log` | container / port / log |
| `VLLM_ZE_AFFINITY` | `0,1` | physical device order (PP0 on card0, PP1 on card1) |
| `MAX_MODEL_LEN` | `24576` | context |
| `KV_CACHE_BYTES` | `1073741824` | per-card KV pool (must hold >= `MAX_MODEL_LEN`) |
| `VLLM_MAX_SEQS` | `8` | `--max-num-seqs` |
| `VLLM_MAX_BATCHED_TOKENS` | `2048` | `--max-num-batched-tokens` |

## 5. Known limits

- BF16 (`/home/fra/data/models/safetensors/Kintsugi-27B`, 54 GiB) does not fit — always
  serve the INT4 checkpoint.
- The checkpoint carries an MTP block and a vision tower (BF16, from the Qwen3.8-27B base);
  both are loaded but unused (no speculative config, no image requests).
- Reasoning is on by default (`--reasoning-parser qwen3`), so `content` stays null until
  the thinking block ends: request enough `max_tokens` or strip the parser.
- Watch for `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (39)` on the first warmup; free desktop
  VRAM (browser/Stremio/Plasma) before starting.