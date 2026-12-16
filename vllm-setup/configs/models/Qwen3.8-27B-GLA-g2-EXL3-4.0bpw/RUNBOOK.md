# Qwen3.8-27B-GLA-g2-EXL3-4.0bpw — vLLM XPU Runbook

## Hardware
2x Intel Arc Pro B580 (12 GB VRAM each, 1 on x16(x8), 1 on x4 lanes), 265KF CPU, 64 GB DDR5.

## Startup
```bash
cd models/Qwen3.8-27B-GLA-g2-EXL3-4.0bpw
./run.sh                    # long-context: TP=1 PP=2, GPUMEM=0.91, OFFLOAD_GB=2, MAXLEN=114000
                            # KV: 1.86 GiB PP0 / 2.02 GiB PP1 -> 116,076 tokens capacity (1.02x @114k)
                            # GPUMEM=0.92 fails when GPU1 free <10.43 GiB; use GPUMEM=0.90 MAXLEN=108000 in that case
MAXLEN=1024 OFFLOAD_GB=2 MAX_SEQS=4 ./run.sh   # faster short-context throughput
```

## EXL3 int4 path (default ON)
At load time the plugin folds the Hadamard transforms + suh/svh into W_eff and repacks each
mul1 trellis layer to oneDNN `int4_gemm_w4a16` (folded in `ops.repack_trellis_weff_int4`,
~430 GB/s roofline). Dense `lm_head` is repacked to int4, dense `embed_tokens` to per-row int8.
Env switches: `XPU_EXL3_USE_INT4=0`, `XPU_EXL3_LMHEAD_INT4=0`, `XPU_EXL3_EMBED_INT8=0`,
`XPU_EXL3_INT4_GS=64`, `XPU_EXL3_LMHEAD_GS=64`.
Measured short-context: **15.8 tok/s decode** (0.85 tok/s on trellis), ~13.7 tok/s end-to-end.
Long-context KV is 1.86 GiB PP0 / 2.02 GiB PP1 (116,076 tokens). First request after start pays ~52 s
qwen_mla compile JIT. `embed_tokens` is wired via the `vllm__qwen3_5.py` edge patch to use Exl3Config.

## Plugins
- `xpu_exl3` — EXL3 trellis quantization (Triton XPU kernel, 4-bit mul1)
- `qwen_mla` — Qwen3.5 MLA attention
- Entry points: `plugin/site/*/dist-info/entry_points.txt`
- Mount: `-v "$HERE/plugin:/plugin:ro,Z"`

## Known limitation
Level Zero `UR_RESULT_ERROR_OUT_OF_RESOURCES` during `make_layers` on B580 (12 GB VRAM).
The driver cannot sustain the allocation count required to load a 27B parameter model
(even at 4-bit EXL3 + bf16 embeddings/lm_head). Tried: GPUMEM 0.50–0.92, OFFLOAD_GB 0–12,
TP=1/2, B70_WORKER_AFFINITY, ZE_FLAT_DEVICE_HEAP_SIZE=1 GiB — all fail with the same error
during `nn.Parameter(torch.zeros(hidden_size))` for RMSNorm weights.

## Verify
```bash
curl -s http://127.0.0.1:8020/health
curl -s -X POST http://127.0.0.1:8020/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-GLA-EXL3","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

## Profiling
```bash
# https://github.com/meatposes/xmxmon
xmxmon -d 0,1 -i 1000
```

## Files
- `run.sh` — server startup with plugin wiring and edge patch mounts
- `plugin/xpu_exl3/` — EXL3 quantization plugin (config, linear, ops, kernel, hadamard, parameter)
- `plugin/site/xpu_exl3_vllm-1.0.0.dist-info/` — entry point registration
- `vllm/patches/edge/` — vLLM XPU edge patches (wna16_xpu, multiproc_executor, xpu_worker, mamba_utils, qwen3_5)