#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Mini (inkling2_loop, NVFP4/MXFP8 safetensors) on xe-serve.
# Target: 2x Intel Arc B580, tensor-parallel 2 via two independent instances, >=128k context.
#
# IMPORTANT (verified against xe-serve source/docs, v0.19.x):
# - xe-serve supports Inkling-2-Mini as model_type=inkling2_loop (NVFP4/MXFP8/EXL3).
# - Inkling-2-Mini is SINGLE-GPU ONLY (no --tp/--pp path in the engine). TP2 is provided
#   as TWO independent instances, one per GPU, on ports 8000/8001.
# - Inkling KV is bf16 only (--kv-quant int8/int4 is rejected for inkling2_loop).
#   The SWA architecture (20/24 layers bounded at 1024 tokens) keeps 128k KV ~4.3 GiB.
# - VRAM: Inkling-2-Mini NVFP4 needs ~22.6 GiB per instance (weights+KV+scratch).
#   2x B580 12GB (11.33 GiB each) cannot fit one instance per GPU. xe-serve has no
#   Inkling TP/PP/expert-offload path, so Inkling cannot run on this specific rig.
#   The two-instance TP2 mode below is for GPUs with >=24 GB each (e.g. B60/B70/Pro).
# - Model dir must be Inkling-2-Mini safetensors (NOT GGUF).
#
# Usage:
#   ./run-inkling2mini-tp2-128k.sh            # both instances (gpu0:8000, gpu1:8001)
#   GPU=0 PORT=8000 ./run-inkling2mini-tp2-128k.sh   # single instance

MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/safetensors/Inkling-2-Mini-Unbound}"
XE_SERVE_BIN="${XE_SERVE_BIN:-/var/home/fra/dev/models/xe-serve/build/xe-serve}"
GPU="${GPU:-}"
PORT="${PORT:-8000}"

if [[ ! -x "$XE_SERVE_BIN" ]]; then
  echo "xe-serve binary not found: $XE_SERVE_BIN" >&2
  echo "Build: cd /var/home/fra/dev/models/xe-serve && ./install.sh --install-bin" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Model dir not found: $MODEL_DIR" >&2
  exit 1
fi

launch_one() {
  local gpu="$1" port="$2"
  echo "Launching Inkling-2-Mini: GPU=$gpu PORT=$port" >&2
  local args=(
    serve
    --model "$MODEL_DIR"
    --device 0
    --max-seq 131072
    --prefill-chunk 2048
    --max-concurrent 1
    --prefix-cache
    --host 0.0.0.0
    --port "$port"
  )
  ZE_AFFINITY_MASK="$gpu" "$XE_SERVE_BIN" "${args[@]}"
}

if [[ -n "$GPU" ]]; then
  launch_one "$GPU" "$PORT"
  exit 0
fi

echo "TP2 mode: two independent Inkling-2-Mini instances (gpu0:8000, gpu1:8001)" >&2
launch_one 0 8000 &
PID0=$!
launch_one 1 8001 &
PID1=$!
trap 'kill $PID0 $PID1 2>/dev/null' INT TERM
wait $PID0 $PID1
