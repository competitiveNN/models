#!/usr/bin/env bash
# Run the Strata OpenAI-compatible HTTP server for Qwen4-35B-A3B on 2x Intel Arc B580,
# wrapping the locally built SYCL engine (strata-src, branch 2xb580) in its server mode.
#
#   terminal/serve/server.py  --(HTTP, OpenAI API)-->  strata-q4-lite --serve  --(line protocol)-->  2 GPUs
#
# The engine is the SYCL port of strata-q4-lite (engine/src/q4lite/sycl/port). It loads the
# .strata build of Qwen4-35B-A3B (Compact by default) plus the PLE n-gram table
# (Qwen4-35B-A3B-PLE-Q4.gguf, a GGUF the engine reads beside the model).
# There is NO GGUF model loader in the SYCL port: --model takes a .strata build, so the
# Unsloth UD-IQ3_XXS route (the other engine, `strata`, in the container) is NOT this script.
#
# Two-card modes (the engine's own flags):
#   split (default)  --split 20 --device2 1 : layers [0,20) on dev0, [20,40)+head on dev1.
#                      Verified on this rig: 48.7 decode / 73.2 prefill tok/s at ctx 64
#                      (docs/QWEN4_35B_B580_RESULTS.md). Capacity mode: 6.88 GiB/card.
#   tp               --tp 2 --device2 1    : expert-parallel, every layer on both cards.
#                      Verified: 36.9 decode / 70.4 prefill tok/s. Slower than the split here
#                      (no P2P on B580: every exchange is host-staged over the x4 link).
#   single           --device 0             : one card. Verified: 52.8-55.4 decode / 85.7-115.5
#                      prefill tok/s. The fastest config on this rig; 11.67 GiB of the 11.93.
#
# Usage: ./run-qwen4-35b-2gpu.sh [--mode split|tp|single] [--ctx N] [--port N] [--host H] [--build] [--config-only]
#   --ctx N       the context window in tokens (default 262144 = 256k; a k suffix works: 256k, 64k)
#   --build        build the engine first (cmake + ninja, AOT bmg_g21; the link takes minutes)
#   --config-only  write the run config and exit (no server)
#
# Environment:
#   MODEL_DIR   the Qwen4-35B-A3B folder (default ~/data/models/strata/Qwen4-35B-A3B-Strata)
#   BUILD_DIR   the engine build tree (default strata-src/build-q4lite-sycl-2xb580)
#   BIN         the engine binary (default $BUILD_DIR/strata-q4-lite)
#   TOKENIZER   where the converted tokenizer/ goes (default runs/qwen4-tokenizer/tokenizer);
#               it is made from the model's HF tokenizer files (vocab.json, merges.txt,
#               token_type.json, tokenizer.json) the first time, and reused after that
#   CTX         the context window in tokens (default 262144 = 256k)
#   SPLIT       the layer where stage 1 starts, MODE=split (default 20 of 40 layers)
#   DEVICE      the first card (default 0), DEVICE2 the second (default 1)
#   PORT        the HTTP port (default 8095), HOST the bind address (default 127.0.0.1)
#   API_KEY     the key /v1/* needs (default sk-local-123; empty = no key)
#   CONFIG      where the run config is written (default configs/qwen4-35b-a3b-<mode>-2gpu.json)
#   LOG         the engine's own log (default runs/qwen4-35b-2gpu-engine.log)
#   PYTHON      the interpreter that runs the server (default python3)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODE="split"
PORT="${PORT:-8095}"
HOST="${HOST:-127.0.0.1}"
API_KEY="${API_KEY:-sk-local-123}"
CTX="${CTX:-262144}"
SPLIT="${SPLIT:-20}"
DEVICE="${DEVICE:-0}"
DEVICE2="${DEVICE2:-1}"
PYTHON="${PYTHON:-python3}"
BUILD_DIR="${BUILD_DIR:-$ROOT/strata-src/build-q4lite-sycl-2xb580}"
BIN="${BIN:-$BUILD_DIR/strata-q4-lite}"
MODEL_DIR="${MODEL_DIR:-$HOME/data/models/strata/Qwen4-35B-A3B-Strata}"
ENGINE_SRC="${ENGINE_SRC:-$ROOT/strata-src/engine/src/q4lite/sycl/port}"
DO_BUILD=0
CONFIG_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --ctx) CTX="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --host) HOST="${2:-}"; shift 2 ;;
    --build) DO_BUILD=1; shift ;;
    --config-only) CONFIG_ONLY=1; shift ;;
    --help|-h)
      sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  split|tp|single) ;;
  *) echo "ERROR: --mode must be split, tp or single (got '$MODE')" >&2; exit 2 ;;
esac

case "$CTX" in
  *[kK]) CTX=$(( ${CTX%[kK]} * 1024 )) ;;
esac
if ! [[ "$CTX" =~ ^[0-9]+$ ]] || [ "$CTX" -lt 8 ]; then
  echo "ERROR: bad --ctx value '$CTX' (a number of tokens, or 256k / 64k)" >&2
  exit 2
fi

# ---- the engine ----------------------------------------------------------------
if [ "$DO_BUILD" = "1" ] || [ ! -x "$BIN" ]; then
  echo "[qwen4] building the SYCL engine: $BIN"
  mkdir -p "$BUILD_DIR"
  cmake -S "$ENGINE_SRC" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icx \
    -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx \
    -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g21 -DQ4LITE_VENDORED_ZSTD=ON
  cmake --build "$BUILD_DIR" --target strata-q4-lite
fi
if [ ! -x "$BIN" ]; then
  echo "ERROR: the engine binary is not there: $BIN" >&2
  echo "  build it with:" >&2
  echo "    cmake -S $ENGINE_SRC -B $BUILD_DIR -G Ninja \\" >&2
  echo "      -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icx \\" >&2
  echo "      -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx \\" >&2
  echo "      -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g21 -DQ4LITE_VENDORED_ZSTD=ON" >&2
  echo "    cmake --build $BUILD_DIR --target strata-q4-lite" >&2
  exit 2
fi

# ---- the model files -----------------------------------------------------------
BUILD_NAME="Compact"
case "$BUILD_NAME" in
  Compact) MODEL_FILE="Qwen4-35B-A3B-Compact.strata" ;;
  Balanced) MODEL_FILE="Qwen4-35B-A3B-Balanced.strata" ;;
  Ultra) MODEL_FILE="Qwen4-35B-A3B-Ultra.strata" ;;
esac
MODEL="$MODEL_DIR/$MODEL_FILE"
PLE="$MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf"
TOKENIZER_RAW="$MODEL_DIR/tokenizer"
for f in "$MODEL" "$PLE"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing model file: $f" >&2
    echo "  the SYCL engine loads the .strata build (Compact/Balanced/Ultra) and the PLE GGUF table." >&2
    echo "  set MODEL_DIR to the folder that holds them." >&2
    exit 2
  fi
done
if [ ! -f "$TOKENIZER_RAW/tokenizer.json" ]; then
  echo "ERROR: missing tokenizer: $TOKENIZER_RAW/tokenizer.json" >&2
  exit 2
fi

# ---- the tokenizer the server reads --------------------------------------------
# The server wants the pack's tokenizer/ (vocab.json, merges.txt, token_type.json,
# tokenizer.json with its pre-tokenizer and special ids). It is made from the model's
# own Hugging Face tokenizer files with Strata's own converter (pre "qwen35"), once.
TOKENIZER="${TOKENIZER:-$ROOT/runs/qwen4-tokenizer/tokenizer}"
if [ ! -f "$TOKENIZER/vocab.json" ]; then
  echo "[qwen4] preparing the tokenizer: $TOKENIZER"
  mkdir -p "$(dirname "$TOKENIZER")"
  Q4_TOK_RAW="$TOKENIZER_RAW" Q4_TOK_OUT="$(dirname "$TOKENIZER")" \
  Q4_TOOLS="$ROOT/strata-src/terminal/tools" "$PYTHON" - <<'PY'
import os, sys
sys.path.insert(0, os.environ["Q4_TOOLS"])
import strata_tokenizer
cfg = strata_tokenizer.extract_hf(os.environ["Q4_TOK_RAW"], os.environ["Q4_TOK_OUT"], pre="qwen35")
print("[qwen4] tokenizer: vocab %d, merges %d, pre %s, specials %s"
      % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
PY
fi

# ---- the run config ------------------------------------------------------------
CONFIG="${CONFIG:-$ROOT/configs/qwen4-35b-a3b-${MODE}-2gpu.json}"
LOG="${LOG:-$ROOT/runs/qwen4-35b-2gpu-engine.log}"
mkdir -p "$(dirname "$CONFIG")" "$(dirname "$LOG")"

export Q4_CFG="$CONFIG" Q4_BIN="$BIN" Q4_MODEL="$MODEL" Q4_PLE="$PLE" Q4_TOKENIZER="$TOKENIZER"
export Q4_CTX="$CTX" Q4_MODE="$MODE" Q4_SPLIT="$SPLIT" Q4_DEVICE="$DEVICE" Q4_DEVICE2="$DEVICE2"
export Q4_LOG="$LOG" Q4_MODEL_NAME="qwen4-35b-a3b-compact"

"$PYTHON" - <<'PY'
import json, os
cfg = {
    "exe": os.environ["Q4_BIN"],
    "arch": "qwen4exp_q4_lite",
    "backend": "sycl",
    "model_name": os.environ["Q4_MODEL_NAME"],
    "drafting": "off",
    "tokenizer": os.environ["Q4_TOKENIZER"],
    "log": os.environ["Q4_LOG"],
    "env": {
        "LD_LIBRARY_PATH": "/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/umf/1.2/lib:/opt/intel/oneapi/compiler/2026.2/lib",
        "ONEAPI_DEVICE_SELECTOR": "level_zero:0;level_zero:1",
        "STRATA_Q4_RESERVE_MIB": "128",
    },
    "args": [
        "--model", os.environ["Q4_MODEL"],
        "--ple-gguf", os.environ["Q4_PLE"],
        "--max-ctx", os.environ["Q4_CTX"],
        "--max-tokens", "256",
        "--device", os.environ["Q4_DEVICE"],
    ],
}
mode = os.environ["Q4_MODE"]
if mode == "split":
    cfg["args"] += ["--split", os.environ["Q4_SPLIT"], "--device2", os.environ["Q4_DEVICE2"]]
elif mode == "tp":
    cfg["args"] += ["--tp", "2", "--device2", os.environ["Q4_DEVICE2"]]
with open(os.environ["Q4_CFG"], "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
print(f"[qwen4] run config: {os.environ['Q4_CFG']}")
PY

if [ "$CONFIG_ONLY" = "1" ]; then
  exit 0
fi

# ---- the server ----------------------------------------------------------------
echo "[qwen4] mode=$MODE ctx=$CTX model=$MODEL_FILE"
echo "[qwen4] http://$HOST:$PORT/v1/chat/completions  (model: qwen4-35b-a3b-compact)"
cd "$ROOT/strata-src/terminal"
exec "$PYTHON" -m serve.server \
  --engine strata \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  ${API_KEY:+--api-key "$API_KEY"}
