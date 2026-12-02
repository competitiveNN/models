#!/usr/bin/env bash
# bench-qwen3-8-2xb580-tp2.sh — run llama-bench inside the B580 TP2 image
# to measure prefill / tok-at-depth vs the memory-bound floor.
#
# Usage: ./bench-qwen3-8-2xb580-tp2.sh <model.gguf> [extra llama-bench args...]
#        (model path may be a HOST path or a container path under /models)
set -euo pipefail

IMAGE=${IMAGE:-localhost/llama-cpp-b580:tp2}
MODEL_ARG="${1:?usage: $0 <model.gguf> [extra args...]}"
shift || true

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
KNOBS_HOST=${KNOBS_HOST:-"$SCRIPT_DIR/knobs-b580-tp2.txt"}
KNOBS_CONTAINER=${KNOBS_CONTAINER:-/knobs.txt}

# Host gguf dir -> container /models (same convention as llamacpp.py).
MODELS_HOST=${MODELS_HOST:-$HOME/data/models/gguf}
MODELS_CONTAINER=${MODELS_CONTAINER:-/models}

# Accept either a host path or a /models/... container path for the model.
if [[ "$MODEL_ARG" == /* ]]; then
  if [[ "$MODEL_ARG" == "$MODELS_CONTAINER"/* ]]; then
    MODEL_CONTAINER="$MODEL_ARG"
  elif [[ -f "$MODEL_ARG" ]]; then
    MODEL_CONTAINER="$MODELS_CONTAINER/$(basename "$(dirname "$MODEL_ARG")")/$(basename "$MODEL_ARG")"
  else
    MODEL_CONTAINER="$MODELS_CONTAINER/$(basename "$MODEL_ARG")"
  fi
else
  MODEL_CONTAINER="$MODELS_CONTAINER/$MODEL_ARG"
fi

GPU_DEV=(
  --device /dev/dri/card0 --device /dev/dri/renderD128
  --device /dev/dri/card1 --device /dev/dri/renderD129
)
[[ -c /dev/accel ]] && GPU_DEV+=(--device /dev/accel)

echo "model: host arg=$MODEL_ARG -> container $MODEL_CONTAINER"
echo "knobs: $KNOBS_HOST -> $KNOBS_CONTAINER"

docker run --rm --group-add video "${GPU_DEV[@]}" \
  -v "$MODELS_HOST:$MODELS_CONTAINER:ro" \
  -v "$KNOBS_HOST:$KNOBS_CONTAINER:ro" \
  -e ZES_ENABLE_SYSMAN -e SYCL_CACHE_PERSISTENT=0 \
  -e GGML_SYCL_FA_ONEDNN=1 -e GGML_SYCL_FA_ONEDNN_MAX_KV=98304 \
  -e GGML_SYCL_FA_DEC_DPAS=1 \
  -e GGML_SYCL_QUANT_W8A8=1 -e GGML_SYCL_T2_W8A8_MIN=1024 \
  -e GGML_SYCL_ENABLE_ESIMD=1 -e GGML_SYCL_ENABLE_FUSION=1 \
  -e GGML_SYCL_USE_LEVEL_ZERO_API=1 \
  -e GGML_SYCL_DEV2DEV_MEMCPY=1 -e GGML_SYCL_PEER_MAX_BATCH_SIZE=128 \
  -e GGML_SYCL_KNOBS_FILE="$KNOBS_CONTAINER" \
  "$IMAGE" \
  llama-bench -m "$MODEL_CONTAINER" -p 512 -n 32 -d 0,16384,32768 \
    -fa 1 -ctk q8_0 -ctv q4_0 --n-gpu-layers 999 \
    --split-mode row --tensor-split 1,1 --main-gpu 0 \
    --n-cpu-moe 8 --threads 8 -t 4 "$@" 2>&1 | tee /dev/stderr
