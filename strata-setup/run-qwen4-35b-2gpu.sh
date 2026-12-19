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
#   --config-only  write the run config and exit (no server). On a busy port it still
#                   writes the config and exits 0, so a profile can be checked without one
# Startup guard: if the port is already listening, print the owning pid and how to stop it and exit
# non-zero instead of failing the bind later (or hitting the wrong model). PORT_REFUSE_WHEN_BUSY=0
# turns the check off; --config-only still writes the config on a busy port.
#
# Environment:
#   MODEL_DIR   the Qwen4-35B-A3B folder (default ~/data/models/strata/Qwen4-35B-A3B-Strata)
#   BUILD_DIR   the engine build tree (default strata-src/build-q4lite-sycl-2xb580)
#   BIN         the engine binary (default $BUILD_DIR/strata-q4-lite)
#   TOKENIZER   where the converted tokenizer/ goes (default runs/qwen4-tokenizer/tokenizer);
#               it is made from the model's HF tokenizer files (vocab.json, merges.txt,
#               token_type.json, tokenizer.json) the first time, and reused after that
#   CTX         the context window in tokens (default 65536 = 64k for prefill speed: at 256k the KV
#               pool leaves only ~1.8/2.0 GiB free per card, which caps the prefill chunk and so the
#               prefill rate. Use --ctx 256k for the long window and accept the smaller chunk)
#   SPLIT       the layer where stage 1 starts, MODE=split (default 20 of 40 layers)
#   DEVICE      the first card (default 0), DEVICE2 the second (default 1)
#   PORT        the HTTP port (default 8095), HOST the bind address (default 127.0.0.1)
#   API_KEY     the key /v1/* needs (default sk-local-123; empty = no key)
#   PLE_IO      'mmap' (default) maps the 11 GiB PLE table into RAM at startup; 'direct' uses unbuffered
#               4 KiB reads (measured on this rig: mmap is 1.7x faster in prefill and 23% in decode on
#               a novel prompt, because direct mode re-reads the table from the pool)
#   CHUNK       the prefill chunk (the engine's --max-tokens; default: 2048 up to a 32k window,
#               1024 above that - the chunk's activations and the KV share the card, and the chunk
#               is the prefill-speed lever. Measured on this rig at ctx 8192 with the 32-cell XMX
#               attention: 256 -> 418 tok/s, 512 -> 448, 1024 -> 474, 2048 -> 480 (and 2.4 GiB more
#               VRAM). The activation cost is ~1.37 MiB per chunk row, so a 256k window only has
#               room for chunk 1024; a 64k window has room for 2048)
#   XMX_CELLS   the prompt attention's chunk size in cells (default 32. Measured at ctx 8192, chunk
#               1024: 64 -> 391 tok/s, 32 -> 473, 16 -> 433. The 64-cell chunk needs 122880 of the
#               131072 bytes of local memory a core has)
#   PACK        1 (default) packs the trunk's S8_K matrices so the dense projections run on the XMX
#               GEMM (0.5-1.0 GiB/card); 0 keeps the plain per-token GEMV. Measured at ctx 8192:
#               474 -> 517 tok/s and 52.7 -> 56.5 decode tok/s with the packing on
#   SELECTOR    the SYCL backend selector (default: Level Zero when its adapter enumerates the cards,
#               else the OpenCL backend; both measured the same on this rig)
#   PORT_REFUSE_WHEN_BUSY (default 1) refuse to start when something already listens on --port;
#   set 0 to allow a second server on the same port. A busy port also wins when the port is taken
#   by a stale run: kill that pid or pick another --port.
#   CONFIG      where the run config is written (default configs/qwen4-35b-a3b-<mode>-2gpu.json)
#   LOG         the engine's own log (default runs/qwen4-35b-2gpu-engine.log)
#   PYTHON      the interpreter that runs the server (default python3)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODE="split"
PORT="${PORT:-8095}"
PORT_REFUSE_WHEN_BUSY="${PORT_REFUSE_WHEN_BUSY:-1}"
HOST="${HOST:-127.0.0.1}"
API_KEY="${API_KEY:-sk-local-123}"
# 64k is the prefill-speed default: at 256k the KV pool leaves only ~1.8/2.0 GiB free per card,
# which caps the prefill chunk and therefore the prefill rate (measured at ctx 8192: chunk 1024 ->
# 474 tok/s, chunk 256 -> 418). Use --ctx 256k for the long window and accept the smaller chunk.
CTX="${CTX:-65536}"
SPLIT="${SPLIT:-20}"
DEVICE="${DEVICE:-0}"
DEVICE2="${DEVICE2:-1}"
PLE_IO="${PLE_IO:-mmap}"
XMX_CELLS="${XMX_CELLS:-32}"
PACK="${PACK:-1}"
PYTHON="${PYTHON:-python3}"
BUILD_DIR="${BUILD_DIR:-$ROOT/strata-src/build-q4lite-sycl-2xb580}"
BIN="${BIN:-$BUILD_DIR/strata-q4-lite}"
MODEL_DIR="${MODEL_DIR:-$HOME/data/models/strata/Qwen4-35B-A3B-Strata}"
ENGINE_SRC="${ENGINE_SRC:-$ROOT/strata-src/engine/src/q4lite/sycl/port}"
DO_BUILD="${DO_BUILD:-0}"
CONFIG_ONLY="${CONFIG_ONLY:-0}"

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

# ---- the port guard ----------------------------------------------------------
# Refuse to start if something already owns the port: two servers on one port do not
# load-balance, they fail one of them.
if [ "$PORT_REFUSE_WHEN_BUSY" = "1" ]; then
  OWNER_PID="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | head -n 1 || true)"
  if [ -n "$OWNER_PID" ] && [ "$CONFIG_ONLY" != "1" ]; then
    echo "ERROR: port $PORT is already in use (pid $OWNER_PID):" >&2
    tr '\0' ' ' < "/proc/$OWNER_PID/cmdline" 2>/dev/null >&2 || true
    echo >&2
    echo "  stop it with: kill $OWNER_PID   (or: fuser -k -n tcp $PORT)" >&2
    echo "  or start on another port: --port $((PORT + 1))" >&2
    exit 2
  fi
fi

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

# Long windows use int8 KV by default: it halves the KV pool (~1.6 GiB/card saved at 256k) and
# lets a 2048-token prefill chunk fit; STRATA_Q4_KV_INT8=0 disables it, KV_INT8=1 forces it.
if [ -z "${KV_INT8:-}" ]; then
  if [ "$CTX" -gt 131072 ]; then KV_INT8=1; else KV_INT8=0; fi
fi

# The prefill chunk (--max-tokens) is the prefill-speed lever: the chunk's activations and the KV
# cache share the card, so the bigger the window the smaller the chunk can be. Measured on this rig
# (ctx 8192, 32-cell XMX attention): chunk 256 -> 418 tok/s, 512 -> 448, 1024 -> 474, 2048 -> 480
# (and +2.4 GiB VRAM). The activation cost is ~1.37 MiB per chunk row.
#
# At 256k the fp16 KV pool is ~3.2 GiB/card; int8 halves it (~1.6 GiB saved), so the default chunk
# at 256k is 2048 with int8 KV (chunk 1024 remains for fp16 and shorter windows).
#
# For maximum prefill speed prefer a smaller window with a big chunk: the split is a sequential
# pipeline (the two cards never compute at once), so a 2-GPU split buys VRAM capacity, not
# prefill throughput - one card measured 85.7-115.5 tok/s prefill against the split's 73.2-91.5.
if [ -z "${CHUNK:-}" ]; then
  if   [ "$CTX" -le 32768 ];  then CHUNK=2048
  elif [ "$CTX" -le 65536 ];  then CHUNK=1024
  elif [ "$CTX" -le 131072 ]; then CHUNK=1024
  elif [ "$KV_INT8" = "1" ];  then CHUNK=2048
  else                           CHUNK=1024
  fi
fi

# The PLE table (10.7 GiB) is mapped with --ple-io mmap; the engine asks for it locked in RAM and
# says it could not ("this program may lock only 0.0 GiB (RLIMIT_MEMLOCK)"), so the pages stay
# reclaimable and the prompt scan re-faults them. Raise the limit when the box allows it.
if [ "$(ulimit -l)" != "unlimited" ]; then
  ulimit -l unlimited 2>/dev/null || true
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

# ---- the SYCL backend ----------------------------------------------------------
# The engine prefers the Level Zero backend. The UR Level Zero adapter sometimes enumerates no
# card at all (the raw Level Zero API still sees them; measured 2026-12-09 on this rig), and then
# the engine aborts with "No device of requested type available". So: probe, and take the OpenCL
# backend when Level Zero sees nothing. Both backends measured the same here (370.0 vs 367.5 tok/s
# prefill at ctx 4096, chunk 256).
LDPATH="/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/umf/1.2/lib:/opt/intel/oneapi/compiler/2026.2/lib"
SYCL_LS="/opt/intel/oneapi/compiler/2026.2/bin/sycl-ls"
if [ -z "${SELECTOR:-}" ]; then
  SELECTOR="opencl:0;opencl:1"
  if [ -x "$SYCL_LS" ] && LD_LIBRARY_PATH="$LDPATH" ONEAPI_DEVICE_SELECTOR="level_zero:*" \
      timeout 30 "$SYCL_LS" 2>/dev/null | grep -q "^\[level_zero"; then
    SELECTOR="level_zero:0;level_zero:1"
  else
    echo "[qwen4] the Level Zero adapter enumerates no device; using the OpenCL backend"
  fi
fi

# ---- the run config ------------------------------------------------------------
CONFIG="${CONFIG:-$ROOT/configs/qwen4-35b-a3b-${MODE}-2gpu.json}"
LOG="${LOG:-$ROOT/runs/qwen4-35b-2gpu-engine.log}"
mkdir -p "$(dirname "$CONFIG")" "$(dirname "$LOG")"

export Q4_CFG="$CONFIG" Q4_BIN="$BIN" Q4_MODEL="$MODEL" Q4_PLE="$PLE" Q4_TOKENIZER="$TOKENIZER"
export Q4_CTX="$CTX" Q4_MODE="$MODE" Q4_SPLIT="$SPLIT" Q4_DEVICE="$DEVICE" Q4_DEVICE2="$DEVICE2" Q4_PLE_IO="$PLE_IO" Q4_CHUNK="$CHUNK" Q4_KV_INT8="$KV_INT8"
export Q4_LOG="$LOG" Q4_MODEL_NAME="qwen4-35b-a3b-compact" Q4_SELECTOR="$SELECTOR" Q4_XMX_CELLS="$XMX_CELLS" Q4_PACK="$PACK"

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
        "ONEAPI_DEVICE_SELECTOR": os.environ["Q4_SELECTOR"],
        "STRATA_Q4_RESERVE_MIB": "128",
        "STRATA_PROMPT_ATTN_XMX": os.environ["Q4_XMX_CELLS"],
        "STRATA_PROMPT_ATTN_ESIMD": "0",
        "STRATA_Q4_KV_INT8": os.environ["Q4_KV_INT8"],
        "STRATA_Q4_PACK_FORCE": os.environ["Q4_PACK"],
        # The Xe2 gate: not-0 makes the port set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1,
        # SYCL_UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1, ZE_FLAT_DEVICE_HIERARCHY=FLAT and the
        # STRATA_L32_*_XMX thresholds (16/16/4) it tunes for Battlemage. Compact's 8.6 GiB S4
        # trunk needs single USM allocations >4 GiB, which Level Zero refuses without them.
        "STRATA_SY_RELAXED_LIMITS": "1",
        # docs/INTEL.md: the persistent JIT cache segfaults on Xe2 at the first compile. The AOT
        # bmg_g21 build has no JIT left, so 0 costs nothing and avoids the class entirely.
        "SYCL_CACHE_PERSISTENT": "0",
    },
    "args": [
        "--model", os.environ["Q4_MODEL"],
        "--ple-gguf", os.environ["Q4_PLE"],
        "--ple-io", os.environ["Q4_PLE_IO"],
        "--max-ctx", os.environ["Q4_CTX"],
        "--max-tokens", os.environ["Q4_CHUNK"],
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
