#!/usr/bin/env bash
set -euo pipefail

# Muse Glimmer 1.5 30B (dense) on xe-serve — TP2 across 2x Intel Arc B580, >=128k context.
# Muse Glimmer supports: 1 GPU, --tp 2, or --pp N|auto (exclusive). DFlash-2 supported.
#
# Recommended checkpoint for 2x12GB (24GB total): INT4 QAT (13.38 GiB weights, 100% resident).
#   hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ~/data/models/b-line/Muse-Glimmer-1.5-30B-INT4
# Optional DFlash-2 assistant (lossless, ndiff=0):
#   hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/data/models/b-line/Muse-Glimmer-1.5-30B-INT4-assistant

MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/b-line/Muse-Glimmer-1.5-30B-INT4}"
DRAFT_DIR="${DRAFT_DIR:-/var/home/fra/data/models/b-line/Muse-Glimmer-1.5-30B-INT4-assistant}"
XE_SERVE_BIN="${XE_SERVE_BIN:-/var/home/fra/dev/models/xe-serve/build/xe-serve}"
# This motherboard (MSI PRO B860M-A) has no GPU P2P; force host-staged collectives.
# Without this, TP2 P2P AllReduce auto-detection can hang on the first inference.
# Set XE_TP_NO_P2P=0 to try native P2P on a P2P-capable board.
export XE_TP_NO_P2P="${XE_TP_NO_P2P:-1}"

if [[ ! -x "$XE_SERVE_BIN" ]]; then
  echo "xe-serve binary not found/executable: $XE_SERVE_BIN" >&2
  echo "Build it: cd /var/home/fra/dev/models/xe-serve && bash kernels/build_all.sh && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Model dir not found: $MODEL_DIR" >&2
  exit 1
fi

ARGS=(
  serve
  --model "$MODEL_DIR"
  --devices 0,1
  --tp 2
  --max-seq 131072                # 128k context (>= requested 128k). 1M possible on larger VRAM with --kv-quant int4.
  --kv-quant int4                 # Muse supports bf16|int4; int4 keeps 128k+ KV small (global KV only grows on 13/52 layers)
  --prefill-chunk 4096            # Muse max supported prefill chunk
  --max-concurrent 1
  --prefix-cache
  --no-vision                     # remove to enable 50L vision (needs vision weights present)
  --host 0.0.0.0
  --port "${PORT:-8000}"
)

# DFlash-2 is lossless (ndiff=0) and recommended on TP2; attach if assistant exists.
if [[ -d "$DRAFT_DIR" ]]; then
  ARGS+=(--dflash "$DRAFT_DIR" --dflash-k 15)
else
  echo "NOTE: DFlash assistant not found at $DRAFT_DIR; running without speculative decode." >&2
fi

echo "+ $XE_SERVE_BIN ${ARGS[*]}" >&2
exec "$XE_SERVE_BIN" "${ARGS[@]}"
