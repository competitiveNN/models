#!/usr/bin/env bash
#
# Qwen4-35B-A3B (qwen4exp, 41 blocks, 256 experts / 8 active, ~1M ctx) on
# dual Intel Arc B580 (BMG-G21, 12 GB each, no P2P) via arcint + llama.cpp.
#
# DEFAULT = dual layer split (verified coherent on this box):
#   --device GPU.0,GPU.1 --llama-layer-split 20  (layers 0-19 on GPU0,
#   20-40+output on GPU1; activation hand-off via host memory, no P2P).
# Verified: /health 200, greedy "Count 1-10" -> finish=stop, "1 2 3 4 5 6 7 8 9 10".
#
# Host RAM is tight (~22.9 GiB host buffers for Q4_K_XL shard1+shard2 ngram +
# expert host bank). Close other large processes before boot. Spill guard
# reports fit; ALLOW_SPILL gives headroom. MODE=single is a fallback.
#
# MoE beyond VRAM: all 41 layers' experts host-managed (--llama-cpu-moe 41).
# Q4_K_XL mixed q4_K/q5_K expert tensors are NOT cacheable by arcint's expert
# VRAM cache (errors "built no expert cache"); run with CPU misses (default).
#
# Override via env, e.g. N_CTX=4096 PORT=8201 ./run/qwen4_35b.sh
#   MODE=single ./run/qwen4_35b.sh   # single-GPU fallback
set -euo pipefail

# ---- paths -----------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARCINT_BIN="${ARCINT_BIN:-/var/home/fra/dev/models/arcint-lsetup/build-arcint/arcint}"
MODEL_DIR="${MODEL_DIR:-/var/home/fra/data/models/gguf/Qwen4-35B-A3B-GGUF}"
# shard 1 of 2; shard 2 (-00002-of-00002.gguf, 11.5 GB IQ4_NL ngram table) is
# picked up automatically by the GGUF split loader.
GGUF="${GGUF:-$MODEL_DIR/Qwen4-35B-A3B-QUASAR-Q4_K_XL-00001-of-00002.gguf}"

# ---- mode / devices --------------------------------------------------------
MODE="${MODE:-dual}"   # dual (verified) | single (fallback)
case "$MODE" in
  single)
    DEVICES="${DEVICES:-GPU.0}"
    EXPERT_CACHE_DEFAULT=""  # Q4_K_XL mixed q4_K/q5_K experts not cacheable; CPU-miss only
    ;;
  dual)
    DEVICES="${DEVICES:-GPU.0,GPU.1}"
    EXPERT_CACHE_DEFAULT=""  # Q4_K_XL mixed q4_K/q5_K experts not cacheable; CPU-miss only
    SPLIT_K="${SPLIT_K:-20}"
    ;;
  *)
    echo "Unknown MODE=$MODE (expected single|dual)" >&2; exit 2 ;;
esac

# 41 transformer blocks. Only meaningful in dual mode.
SPLIT_K="${SPLIT_K:-20}"

# ---- MoE expert cache (host-resident experts, hot VRAM slots) --------------
CPU_MOE_LAYERS="${CPU_MOE_LAYERS:-41}"                # all 41 layers' experts host-managed
# Expert VRAM cache: only works for quant types arcint can cache (not q4_K/q5_K
# mixed experts like Q4_K_XL). Leave empty/0 to disable (CPU misses only).
EXPERT_CACHE="${EXPERT_CACHE:-}"                        # MiB hot slots per card; "" disables
export LLAMA_EXPERT_CACHE_CPU_MISSES="${LLAMA_EXPERT_CACHE_CPU_MISSES:-1}"  # compute cache misses on CPU
export GGML_OPENCL_BANK_STREAM="${GGML_OPENCL_BANK_STREAM:-1}"              # prefetch bank experts to a VRAM ring

# B580 correctness (defensive): the fused GDN conv kernel (FUSE_GDN_CONV=2
# default) garbled decode on B580 (sg16/no-sg8, IGC 2.42; proven on
# Qwen3.5-0.8B); =0 is the correct non-fused path and a no-op if qwen4exp emits
# no GDN/conv nodes. Keep until revalidated on newer driver/IGC.
export GGML_OPENCL_FUSE_GDN_CONV="${GGML_OPENCL_FUSE_GDN_CONV:-0}"

# ---- serving ---------------------------------------------------------------
PORT="${PORT:-8111}"
HOST="${HOST:-127.0.0.1}"
NAME="${SERVED_NAME:-qwen4-35b-a3b}"
N_CTX="${N_CTX:-4096}"            # conservative for single 12 GB + host-RAM pressure; raise per spill guard
KV="${KV:-q8_0}"
THREADS="${THREADS:-8}"           # CPU threads for expert misses / host work
QUEUE_TIMEOUT="${QUEUE_TIMEOUT:-120}"
ALLOW_SPILL="${ALLOW_SPILL:-12}" # GiB host-shmem overflow budget (0 refuses instead)

# Optional external ngram/PLE table override. The bundled split shard 2 is
# auto-loaded; only set this to force a different table.
NGRAM_GGUF="${NGRAM_GGUF:-}"

ARGS=(
  --engine llama
  --gguf "$GGUF"
  --served-model-name "$NAME"
  --device "$DEVICES"
  --host "$HOST"
  --port "$PORT"
  --n-ctx "$N_CTX"
  --llama-kv "$KV"
  --llama-cpu-moe "$CPU_MOE_LAYERS"
  --llama-threads "$THREADS"
  --queue-timeout "$QUEUE_TIMEOUT"
  --temp 0.7 --top-p 0.8 --top-k 20 --repetition-penalty 1.05
)

# Expert VRAM cache only when explicitly requested (Q4_K_XL's mixed q4_K/q5_K
# expert tensors are not cacheable by arcint; it errors "built no expert cache").
if [[ -n "${EXPERT_CACHE:-}" && "${EXPERT_CACHE}" != "0" ]]; then
  ARGS+=( --llama-expert-cache "$EXPERT_CACHE" )
fi

if [[ "$MODE" == "dual" ]]; then
  ARGS+=( --llama-layer-split "$SPLIT_K" )
fi

if [[ -n "$NGRAM_GGUF" && -f "$NGRAM_GGUF" ]]; then
  ARGS+=( --ngram-gguf "$NGRAM_GGUF" )
fi

if [[ "$ALLOW_SPILL" != "0" ]]; then
  ARGS+=( --llama-allow-spill "$ALLOW_SPILL" )
fi

echo "== arcint Qwen4-35B-A3B, MODE=$MODE, devices=$DEVICES =="
echo "   gguf:    $GGUF"
echo "   ctx=$N_CTX kv=$KV port=$PORT"
echo "   moe:     cpu-moe=$CPU_MOE_LAYERS expert-cache=$EXPERT_CACHE MiB/card cpu-misses=$LLAMA_EXPERT_CACHE_CPU_MISSES"
exec "$ARCINT_BIN" "${ARGS[@]}"
