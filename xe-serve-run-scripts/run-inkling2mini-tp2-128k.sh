#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Mini (inkling2_loop, NVFP4/MXFP8 safetensors) on xe-serve.
# Target: 2x Intel Arc B580, tensor-parallel 2 (via two independent instances), >=128k context.
#
# IMPORTANT (verified against xe-serve source/docs, v0.19.x checkout):
# - xe-serve supports Inkling-2-Mini as model_type=inkling2_loop (NVFP4/MXFP8/EXL3).
# - Inkling-2-Mini in xe-serve is SINGLE-GPU ONLY (no --tp, no --pp). The engine has no
#   Inkling tensor-parallel path. True TP2 is therefore provided as TWO independent instances,
#   one per GPU, on separate ports (gpu0:8000, gpu1:8001). Each instance serves the same
#   model with 128k KV. This is the closest xe-serve can get to TP2 for Inkling.
# - 128k context is within the model's 1M design, but 2xB580 (24GB) is tight for full
#   Inkling-2-Mini weights + KV; use --kv-quant int8 and keep --max-concurrent 1.
# - Model dir must be the Inkling-2-Mini safetensors checkpoint (NOT GGUF).
#
# Usage:
#   ./run-inkling2mini-tp2-128k.sh            # launches BOTH instances (gpu0:8000, gpu1:8001)
#   GPU=0 PORT=8000 ./run-inkling2mini-tp2-128k.sh   # single instance on gpu0
#   GPU=1 PORT=8001 ./run-inkling2mini-tp2-128k.sh   # single instance on gpu1
MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/safetensors/Inkling-2-Mini-Unbound}"
XE_SERVE_BIN="${XE_SERVE_BIN:-/var/home/fra/dev/models/xe-serve/build/xe-serve}"
GPU="${GPU:-}"
PORT="${PORT:-8000}"

if [[ ! -x "$XE_SERVE_BIN" ]]; then
  echo "xe-serve binary not found/executable: $XE_SERVE_BIN" >&2
  echo "Build it: cd /var/home/fra/dev/models/xe-serve && bash kernels/build_all.sh && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Model dir not found: $MODEL_DIR" >&2
  exit 1
fi

launch_one() {
  local gpu="$1" port="$2"
  echo "Launching Inkling-2-Mini instance: GPU=$gpu PORT=$port" >&2
  ZE_AFFINITY_MASK="$gpu" exec "$XE_SERVE_BIN" \
    serve \
    --model "$MODEL_DIR" \
    --device 0 \
    --max-seq 131072                # 128k context (>= requested 128k)
    --kv-quant int8                 # reduce KV footprint (Inkling supports bf16/int8 per dense path)
    --prefill-chunk 2048            # Inkling max supported prefill chunk
    --max-concurrent 1 \
    --prefix-cache \
    --host 0.0.0.0 \
    --port "$port" &
}

# If GPU is explicitly set, run a single instance on that GPU.
if [[ -n "$GPU" ]]; then
  launch_one "$GPU" "$PORT"
  wait
  exit 0
fi

# TP2 mode: launch two independent instances on gpu0 and gpu1.
echo "TP2 mode: launching two independent Inkling-2-Mini instances (gpu0:8000, gpu1:8001)" >&2
launch_one 0 8000
launch_one 1 8001
wait
