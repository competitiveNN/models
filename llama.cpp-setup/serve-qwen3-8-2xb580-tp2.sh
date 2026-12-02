#!/usr/bin/env bash
# serve-qwen3-8-2xb580-tp2.sh
#
# Optimized llama-server launcher for Qwen3.8-27B MoE on 2x Intel Arc B580
# (Xe2 Battlemage BMG-G21), tensor-parallel = 2.
#
# Built from the consolidated fork analysis (MERGED_PLAN_QWEN3_8_B580_TP2.md):
#   engine   : torchit1.cpp   (SYCL oneDNN XMX SDPA prefill, XMX DPAS decode-attn,
#                                W8A8 int8 GEMM, ESIMD, fused MoE topk-moe,
#                                --split-mode tensor/row TP runtime)
#   stack    : oneAPI + Level Zero 1.32 + oneDNN, AOT GGML_SYCL_DEVICE_ARCH=bmg_g21
#   method   : arc-llm-lab spec-decode + VRAM governor + no-context-shift
#
# USAGE:   ./serve-qwen3-8-2xb580-tp2.sh [llama-server args] [-- extra docker args]
#          (also respects llama.cpp LLAMA_ARG_* env vars, like snailium's qwen27b-server.sh)
#
# REQUIRES: the built image localhost/llama-cpp-b580:tp2 (see .devops/intel.Dockerfile)

set -euo pipefail

# ---------------- target ----------------
IMAGE=${IMAGE:-localhost/llama-cpp-b580:tp2}

# ---------------- Qwen3.8-27B model / draft ----------------
# Container-side paths (see MODELS_CONTAINER mount below). MODEL/DRAFT and the
# mmproj paths in models.ini are all /models/... inside the container.
MODEL=${MODEL:-/models/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf}
DRAFT=${DRAFT:-/models/Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf}
MTP_MODE=${MTP_MODE:-draft-mtp}   # draft-mtp (embed) | draft-dflash (DFlash2 GGUF) | none

# ---------------- host models dir -> container /models ----------------
# Same convention as llamacpp.py: mount the host gguf dir at /models so the
# container-side MODEL/DRAFT paths resolve.
MODELS_HOST=${MODELS_HOST:-$HOME/data/models/gguf}
MODELS_CONTAINER=${MODELS_CONTAINER:-/models}
MTP_MODE=${MTP_MODE:-draft-mtp}   # draft-mtp (embed) | draft-dflash (DFlash2 GGUF) | none

# ---------------- context / batch (VRAM fit on 12GB x2) ----------------
CTX_SIZE=${CTX_SIZE:-65536}
BATCH_SIZE=${BATCH_SIZE:-2048}
UBATCH_SIZE=${UBATCH_SIZE:-256}

# ---------------- KV cache: q8_0 K + q4_0 V rides XMX SDPA/DPAS path ----------------
CTK=${CTK:-q8_0}
CTV=${CTV:-q4_0}

# ---------------- TP2 placement ----------------
# row split (1,1) copies least across cards; try tensor (LLAMA_SPLIT_MODE_TENSOR)
# if row scaling regresses on your PCIe fabric.
SPLIT_MODE=${SPLIT_MODE:-row}
TENSOR_SPLIT=${TENSOR_SPLIT:-1,1}
MAIN_GPU=${MAIN_GPU:-0}
# Park first N layers' MoE experts on host -> frees ~12GB/GPU for KV+activations.
CPU_MOE=${CPU_MOE:-8}
THREADS=${THREADS:-8}

# ---------------- spec decode ----------------
SPEC_DRAFT_N_MAX=${SPEC_DRAFT_N_MAX:-7}
SPEC_DRAFT_P_MIN=${SPEC_DRAFT_P_MIN:-0.5}
SPEC_DRAFT_N_CPU_MOE=${SPEC_DRAFT_N_CPU_MOE:-8}

# ---------------- sampling (Qwen3.8 non-thinking tuned) ----------------
TEMP=${TEMP:-0.7}
TOPP=${TOPP:-0.80}
TOPK=${TOPK:-20}
MINP=${MINP:-0.0}
PRES=${PRES:-1.5}
FREQ=${FREQ:-0.0}
REPEAT=${REPEAT:-1.0}

PORT=${PORT:-8080}

# ---------------- SYCL runtime env for B580 XMX + TP2 ----------------
# Keep BOTH B580s visible: do NOT set ONEAPI_DEVICE_SELECTOR (that's the single-B70 recipe).
export ZES_ENABLE_SYSMAN=1
export SYCL_CACHE_PERSISTENT=0   # MANDATORY: =1 SIGSEGVs on Xe2 during first JIT
# no ONEAPI_DEVICE_SELECTOR=pinning

export GGML_SYCL_FA_ONEDNN=1                # oneDNN XMX SDPA prefill (default 1)
export GGML_SYCL_FA_ONEDNN_MAX_KV=98304     # oneDNN prefill KV bound
export GGML_SYCL_FA_DEC_DPAS=1              # q4_0 KV -> XMX decode attention (no dequant)
export GGML_SYCL_QUANT_W8A8=1               # int8 GEMM for large prefill batches
export GGML_SYCL_T2_W8A8_MIN=1024           # W8A8 int8 GEMM above 1024-token prefill batches
export GGML_SYCL_ENABLE_ESIMD=1             # ESIMD dequant-matvec for IQ dmmv path
export GGML_SYCL_ENABLE_FUSION=1            # graph fusions (GLU_ROT, NORM_ROT_FAR, ...)
export GGML_SYCL_USE_LEVEL_ZERO_API=1
export GGML_SYCL_DEV2DEV_MEMCPY=1           # L0 direct cross-card copy (0=SYCL peer,2=host)
export GGML_SYCL_PEER_MAX_BATCH_SIZE=128
# export GGML_SYCL_PTQ1_T2=1               # ONLY ternary / PQ1 / PQ2 1.58-bit models

export GGML_BACKEND_DL=ON

# knobs file: engine re-reads it each graph compute; values WIN over env defaults.
# Keep the script-relative default next to this file. Mounted into the container
# at /knobs-b580-tp2.txt so GGML_SYCL_KNOBS_FILE resolves inside the container
# (NOT the host path). ⚠️ without this file the XMX DPAS decode path
# (GGML_SYCL_FA_DEC_DPAS) reads 0 and stays OFF even with env =1.
# NOTE: mount it OUTSIDE the /models read-only bind -- Docker would otherwise
# have to create the source path inside a ro mount and fail.
KNOBS_HOST=${KNOBS_HOST:-"$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/knobs-b580-tp2.txt"}
KNOBS_CONTAINER=${KNOBS_CONTAINER:-/knobs-b580-tp2.txt}
export GGML_SYCL_KNOBS_FILE="$KNOBS_CONTAINER"

# ---------------- build llama-server argv ----------------
# NOTE: the image ENTRYPOINT is /app/llama-server — the "server" subcommand
# must NOT be passed (llama-server is a direct binary, not `llama server`).
LLAMA_ARGS=(
  -m "$MODEL"
  --n-gpu-layers 999
  --split-mode "$SPLIT_MODE" --tensor-split "$TENSOR_SPLIT" --main-gpu "$MAIN_GPU"
  --ctx-size "$CTX_SIZE"
  -b "$BATCH_SIZE" -ub "$UBATCH_SIZE"
  -ctk "$CTK" -ctv "$CTV"
  -fa on --cont-batching --cache-prompt --mlock
  --n-cpu-moe "$CPU_MOE" --threads "$THREADS"
  --no-context-shift --reasoning off
  --chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}'
  --temp "$TEMP" --top-p "$TOPP" --top-k "$TOPK" --min-p "$MINP"
  --presence-penalty "$PRES" --frequency-penalty "$FREQ" --repeat-penalty "$REPEAT"
  --host 0.0.0.0 --port "$PORT"
)

# --- spec decode ---
if [[ "$MTP_MODE" == "draft-dflash" ]]; then
  LLAMA_ARGS+=(
    --spec-type draft-dflash --model-draft "$DRAFT"
    --spec-draft-n-max "$SPEC_DRAFT_N_MAX" --spec-draft-p-min "$SPEC_DRAFT_P_MIN"
    --spec-draft-n-cpu-moe "$SPEC_DRAFT_N_CPU_MOE"
    -ctkd q8_0 -ctvd q8_0
  )
elif [[ "$MTP_MODE" == "draft-mtp" && -n "$DRAFT" ]]; then
  # Embedded MTP draft (cheap); set draft KV to q8_0 to save VRAM.
  LLAMA_ARGS+=(
    --spec-type draft-mtp --model-draft "$DRAFT"
    --spec-draft-n-max 3 --spec-draft-p-min 0.1
    -ctkd q8_0 -ctvd q8_0
  )
else
  echo "no spec draft configured (MTP_MODE=$MTP_MODE)"
fi

# ---------------- run: BOTH B580s exposed ----------------
# GPU devices: /dev/dri/card0/card1 + renderD128/renderD129 (+ /dev/accel if present).
GPU_DEV=(
  --device /dev/dri/card0 --device /dev/dri/renderD128
  --device /dev/dri/card1 --device /dev/dri/renderD129
)
[[ -c /dev/accel ]] && GPU_DEV+=(--device /dev/accel)

echo "Launching $IMAGE (2x B580, TP=2, split=$SPLIT_MODE, ctx=$CTX_SIZE)"
echo "  env: GGML_SYCL_DEV2DEV_MEMCPY=$GGML_SYCL_DEV2DEV_MEMCPY GGML_SYCL_FA_DEC_DPAS=$GGML_SYCL_FA_DEC_DPAS"
echo "  llama-server: ${LLAMA_ARGS[*]}"

docker run --rm \
  --group-add video \
  "${GPU_DEV[@]}" \
  -v "$MODELS_HOST:$MODELS_CONTAINER:ro" \
  -v "$KNOBS_HOST:$KNOBS_CONTAINER:ro" \
  -e ZES_ENABLE_SYSMAN \
  -e SYCL_CACHE_PERSISTENT \
  -e GGML_SYCL_FA_ONEDNN -e GGML_SYCL_FA_ONEDNN_MAX_KV \
  -e GGML_SYCL_FA_DEC_DPAS \
  -e GGML_SYCL_QUANT_W8A8 -e GGML_SYCL_T2_W8A8_MIN \
  -e GGML_SYCL_ENABLE_ESIMD -e GGML_SYCL_ENABLE_FUSION \
  -e GGML_SYCL_USE_LEVEL_ZERO_API \
  -e GGML_SYCL_DEV2DEV_MEMCPY -e GGML_SYCL_PEER_MAX_BATCH_SIZE \
  -e GGML_SYCL_KNOBS_FILE -e GGML_BACKEND_DL \
  -e MODEL -e DRAFT -e MTP_MODE \
  -p "$PORT:$PORT" \
  "$IMAGE" \
  "${LLAMA_ARGS[@]}" "$@"
