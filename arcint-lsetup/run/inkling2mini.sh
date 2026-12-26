#!/usr/bin/env bash
#
# Inkling 2 Mini (Thinking Machines, inkling2_loop, 24 blocks) on Intel Arc
# B580 (BMG-G21, 12 GB). DEFAULT = single GPU (proven correct + fast on B580).
#
# IMPORTANT (B580 finding, 2026-12-26): the dual-card layer-split path
# (--device GPU.0,GPU.1 --llama-layer-split K) GARBLES Inkling2 decode on this
# hardware. Inkling's inkling2_loop is stateful/recurrent: core layers [6,18)
# run 3 passes with per-pass KV/conv state + 8 global KV streams (48 layer
# visits/token). Cutting that core across two cards forces repeated cross-card
# migration of recurrent state over host-memory copies (no P2P on this board),
# which the simple layer-split scheduler mishandles. The iq1_s CPU expert
# fallback and the FUSE_GDN_CONV kernel are RED HERRINGS (both also present on
# the coherent single-GPU server). CPU-only and single-GPU (GPU.0) paths are
# coherent (35-41 t/s). See arcint-lsetup/b580-debug/inkling-single-prod.log.
#
# So: default MODE=dual with SPLIT_K=23 (layers 0-22 on GPU0, layer 23+output
# on GPU1) keeps the recurrent core [6,18) entirely on GPU0 -> coherent
# (verified: finish=stop, "1 2 3 4 5 6 7 8 9 10"). Splits that cut the core
# (K=12/18) or put it on the second card (K=6) garble decode.
#
# Override anything through the environment, e.g. N_CTX=65536 PORT=8200 ./run/inkling2mini.sh
#   MODE=single ./run/inkling2mini.sh   # single-GPU fallback (also coherent)
set -euo pipefail

# ---- paths -----------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARCINT_BIN="${ARCINT_BIN:-/var/home/fra/dev/models/arcint-lsetup/build-arcint/arcint}"
MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/gguf/Inkling-2-Mini-GSQ-RCO-GGUF}"
GGUF="${GGUF:-$MODEL_DIR/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf}"
DRAFTER="${DRAFTER:-$MODEL_DIR/dspark-Inkling-2-Mini-Q8_0.gguf}"   # Inkling DSpark drafter (single-card only)
MMPROJ="${MMPROJ:-$MODEL_DIR/mmproj-Inkling-2-Mini-BF16.gguf}"     # vision projector; set WITH_VISION=1 to enable

# ---- mode / devices --------------------------------------------------------
MODE="${MODE:-dual}"   # dual (verified K=23) | single (coherent fallback)
case "$MODE" in
  single)
    DEVICES="${DEVICES:-GPU.0}"
    ;;
  dual)
    DEVICES="${DEVICES:-GPU.0,GPU.1}"
    ;;
  *)
    echo "Unknown MODE=$MODE (expected single|dual)" >&2; exit 2 ;;
esac

# 24 physical blocks. VERIFIED working boundary: K=23 -> layers 0-22 on GPU0
# (recurrent loop core [6,18) intact on one card), layer 23+output on GPU1.
# Splits cutting the core (K=12/18) or moving it to GPU1 (K=6) garble decode.
SPLIT_K="${SPLIT_K:-23}"

# ---- serving ---------------------------------------------------------------
PORT="${PORT:-8110}"
HOST="${HOST:-127.0.0.1}"
NAME="${SERVED_NAME:-inkling2-mini}"
N_CTX="${N_CTX:-32768}"          # conservative for 12 GB; raise as the spill guard allows
KV="${KV:-q8_0}"                # q8_0 K/V; Inkling SWA window cache stays small (--llama-swa-window)
QUEUE_TIMEOUT="${QUEUE_TIMEOUT:-30}"

# ---- Inkling on Xe2: recommended kernel switches (README "Inkling 2 Mini") --
# FA_PORT / FA_PORT_SPLIT / DEPTH_MIX / LOOP_CONTROL=f32 are default-on since
# 1.9.1; the three below are the opt-in int8/transpose tiles. All five are the
# README's "recommended on Xe2" set. B580 is Xe2/BMG-G21 like the B60.
export GGML_OPENCL_KQ_MM_ID_I8="${GGML_OPENCL_KQ_MM_ID_I8:-1}"
export GGML_OPENCL_KQ_MM_ID_I8_WIDE="${GGML_OPENCL_KQ_MM_ID_I8_WIDE:-1}"
export GGML_OPENCL_CPY_TRANSPOSE="${GGML_OPENCL_CPY_TRANSPOSE:-1}"
export GGML_OPENCL_FA_PORT="${GGML_OPENCL_FA_PORT:-1}"
export GGML_OPENCL_DEPTH_MIX="${GGML_OPENCL_DEPTH_MIX:-1}"
# Optional +4.6% prefill expert tile, single lane only (two-lane check owed):
# export GGML_OPENCL_KQ_MM_ID_I8_2D=1

# B580 correctness: the fused GDN conv-chain kernel (FUSE_GDN_CONV default
# mode 2, gdn_glue_r5g) garbles decode on B580 (BMG-G21, sg16/no-sg8, IGC
# 2.42); =0 selects the correct non-fused path (~5% slower; 304->290 t/s on
# Qwen3.5-0.8B). Inkling2's recurrent loop shares this conv family; revalidate
# before removing on a newer driver/IGC or arcint rev.
export GGML_OPENCL_FUSE_GDN_CONV="${GGML_OPENCL_FUSE_GDN_CONV:-0}"

# ---- assemble --------------------------------------------------------------
ARGS=(
  --engine llama
  --gguf "$GGUF"
  --served-model-name "$NAME"
  --device "$DEVICES"
  --host "$HOST"
  --port "$PORT"
  --n-ctx "$N_CTX"
  --llama-kv "$KV"
  --llama-swa-window                 # default on for Inkling; explicit for clarity
  --queue-timeout "$QUEUE_TIMEOUT"
  --temp 0.7 --top-p 0.8 --top-k 20 --repetition-penalty 1.05
)

# Layer split only in dual mode.
if [[ "$MODE" == "dual" ]]; then
  ARGS+=( --llama-layer-split "$SPLIT_K" )
fi

# DSpark/DFlash2 speculative drafter. Single-card only (arcint refuses it under
# --llama-layer-split). Enable with WITH_DRAFTER=1 on single GPU.
if [[ "${WITH_DRAFTER:-0}" == "1" && -f "$DRAFTER" ]]; then
  ARGS+=( --llama-dflash-gguf "$DRAFTER" )   # DSpark; K shortlist defaults to 512
fi

if [[ "${WITH_VISION:-0}" == "1" && -f "$MMPROJ" ]]; then
  ARGS+=( --mmproj "$MMPROJ" )
fi

# A start that misses 12 GB by a little may take host (xe shmem) spill. The
# spill guard names every part and the n_ctx that fits; set ALLOW_SPILL=0 to
# refuse instead of spilling.
ALLOW_SPILL="${ALLOW_SPILL:-4}"
if [[ "$ALLOW_SPILL" != "0" ]]; then
  ARGS+=( --llama-allow-spill "$ALLOW_SPILL" )
fi

echo "== arcint Inkling 2 Mini, MODE=$MODE, devices=$DEVICES =="
echo "   gguf:    $GGUF"
echo "   ctx=$N_CTX kv=$KV port=$PORT"
exec "$ARCINT_BIN" "${ARGS[@]}"
