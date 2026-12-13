# Qwen3.8-27B-GLA-g2-EXL3-4.0bpw — vLLM XPU Runbook

## Hardware
2x Intel Arc Pro B580 (12 GB VRAM each, 1 on x16(x8), 1 on x4 lanes), 265KF CPU, 64 GB DDR5.

## Startup
```bash
cd models/Qwen3.8-27B-GLA-g2-EXL3-4.0bpw
./run.sh                                    # defaults: GPUMEM=0.85 OFFLOAD_GB=0 TP=2
GPUMEM=0.80 OFFLOAD_GB=2 ./run.sh           # lower GPUMEM + CPU offload
GPUMEM=0.75 OFFLOAD_GB=4 ./run.sh           # more aggressive
TP=1 ZE_AFFINITY_MASK=0 ./run.sh            # single GPU, isolate multi-GPU
PP=2 TP=1 ZE_AFFINITY_MASK=0,1 ./run.sh     # split 64 layers across 2 GPUs (32 each)
```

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