#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B on xe-serve (2x Intel Arc B580, TP2, >=128k context)
# Hardware target: 2x B580 12GB (24GB total), 64GB host RAM, no P2P (host-staged collectives).
# xe-serve requires an EXL3/XeBit Qwen4 safetensors checkpoint (NOT GGUF/Strata/B-Line).
#
# Recommended model (download if missing):
#   hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 \
#     --exclude ngram_embedding.safetensors \
#     --local-dir ~/data/models/safetensors/Qwen4-35B-A3B-exl3-3.65bpw
# Optional PLE table (0 VRAM, improves quality/speed):
#   hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin \
#     --local-dir ~/data/models/safetensors/Qwen4-35B-A3B-PLE

XE_SERVE_BIN="${XE_SERVE_BIN:-/var/home/fra/dev/models/xe-serve/build/xe-serve}"
# This motherboard (MSI PRO B860M-A) has no GPU P2P; force host-staged collectives.
# Without this, TP2 P2P AllReduce auto-detection can hang on first inference.
export XE_TP_NO_P2P="${XE_TP_NO_P2P:-1}"
# NOTE: xe-serve does NOT load GGUF/Strata/B-Line/auto-round Qwen4 formats. Point this at an
# EXL3 (mul1) or XeBit safetensors checkpoint (turboderp/SergiioB HF repos).
MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/safetensors/Qwen4-35B-A3B-exl3-3.65bpw}"
# Optional: LM4 (9.54 GiB, fits 16-64GB RAM) or INT8 (19.37 GiB). Leave empty to disable.
NGRAM_TABLE="${NGRAM_TABLE:-/var/home/fra/data/models/safetensors/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin}"

if [[ ! -x "$XE_SERVE_BIN" ]]; then
  echo "xe-serve binary not found/executable: $XE_SERVE_BIN" >&2
  echo "Build it: cd /var/home/fra/dev/models/xe-serve && bash kernels/build_all.sh && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Model dir not found: $MODEL_DIR" >&2
  echo "Set MODEL_DIR to a Qwen4-35B-A3B EXL3/XeBit safetensors checkpoint." >&2
  exit 1
fi

ARGS=(
  serve
  --model "$MODEL_DIR"
  --devices 0,1
  --tp 2
  --tp-collective-dtype int8      # M>32 prefill collectives (halves bandwidth); decode stays exact
  --max-seq 131072                # 128k context (>= requested 128k). Raise to 262144 if VRAM allows.
  --kv-quant int8                 # 2x KV vs bf16; required for 128k on 2x12GB
  --prefill-chunk 4096            # keeps TP prefill stable on 12GB cards
  --prefix-cache
  --no-vision                     # frees ~1 GiB on 12GB cards; remove to enable vision
  --host 0.0.0.0
  --port "${PORT:-8000}"
)

# PLE table is optional but recommended (0 VRAM). Only attach if present.
if [[ -n "$NGRAM_TABLE" && -f "$NGRAM_TABLE" ]]; then
  ARGS+=(--ngram-table "$NGRAM_TABLE")
fi

# B580 MTP tuning (native receipt #148/#151): XE_HC_G32=0 recovers ~5% MTP decode.
# Uncomment if you have the 1207 MTP sidecar:
# MTP_WEIGHTS="${MTP_WEIGHTS:-/var/home/fra/data/models/safetensors/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors}"
# if [[ -f "$MTP_WEIGHTS" ]]; then export XE_HC_G32=0; ARGS+=(--mtp-weights "$MTP_WEIGHTS" --mtp-k 2); fi

echo "+ $XE_SERVE_BIN ${ARGS[*]}" >&2
exec "$XE_SERVE_BIN" "${ARGS[@]}"
