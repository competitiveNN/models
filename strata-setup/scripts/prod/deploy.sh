#!/usr/bin/env bash
# Production deployment for Strata on 2x Intel Arc B580 (native host, systemd --user).
#
#   ./scripts/prod/deploy.sh start [--port N] [--bench] [--gpu 0,1]
#   ./scripts/prod/deploy.sh stop
#   ./scripts/prod/deploy.sh status
#   ./scripts/prod/deploy.sh preflight
#
# The unit is `strata-prod.service` (systemd --user, Restart=on-failure).
# Logs: journalctl --user -u strata-prod -f
set -euo pipefail
PROD_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$PROD_DIR/env.sh"

UNIT="strata-prod"
MODEL_DIR="${MODEL_DIR:-/home/fra/data/models/gguf/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF}"
python_bin="$(command -v python3.15 || command -v python3)"
PORT="${PORT:-1235}"
GPUS="${GPUS:-0,1}"
MODEL_NAME="prod-swift-iq3_xxs-${GPUS//,/-}gpu"
BACKEND="${BACKEND:-level_zero}"
RUN_DIR="$REPO_ROOT/runs/prod"
mkdir -p "$RUN_DIR"
CONFIG="$RUN_DIR/config.json"

cmd="${1:-start}"; shift || true
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --bench) BENCH=1; shift ;;
    --gpu) GPUS="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
BENCH="${BENCH:-0}"
# Graph capture fails on this host's driver under OpenCL ("verify: begin capture failed"); Level Zero supports it.
STRATA_VERIFY_EAGER="${STRATA_VERIFY_EAGER:-}"
# The VRAM expert cache: "auto" sizes it to what is free (the measured winner on this box).
EXPERT_CACHE="${EXPERT_CACHE:-auto}"
PREFILL="${PREFILL:-1}"
MAX_CONTEXT="${MAX_CONTEXT:-65536}"
POOL_WORKERS="${POOL_WORKERS:-4}"
VRAM_RESERVE="${VRAM_RESERVE:-512}"
TP="${TP:-}"
SPLIT_GROUPS="${SPLIT_GROUPS:-2}"
SPLIT_MISS_MS="${SPLIT_MISS_MS:-108}"

TP_ARG=""
[ "$TP" = "2" ] && TP_ARG=$',\n    "--tp", "2"'
generate_config() {
  local gpu0="${GPUS%%,*}"
  local gpu1="${GPUS##*,}"
  local selector="${BACKEND}:$gpu0;${BACKEND}:$gpu1"
  [ "$gpu0" = "$gpu1" ] && selector="${BACKEND}:$gpu0"
  cat > "$CONFIG" <<JSON
{
  "exe": "$ENGINE_BIN",
  "args": [
    "--pack", "$REPO_ROOT/Strata-data/packs/swift-iq3_xxs",
    "--native", "$MODEL_DIR/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "--ple-gguf", "$MODEL_DIR/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "--expert-profile", "$STRATA_SRC/data/expert-profile.bin",
    "--expert-cache", "$EXPERT_CACHE",
    "--stream-experts",
    "--prefill", "$PREFILL",
    "--spec", "4",
    "--spec-min-p", "0.5",
    "--mtp", "$REPO_ROOT/Strata-data/mtp/rt",
    "--max-context", "$MAX_CONTEXT",
    "--kv", "int8",
    "--pool-workers", "$POOL_WORKERS",
    "--pool-affinity", "p-cores",
    "--host-core", "first",
    "--vram-reserve-mib", "$VRAM_RESERVE",
    "--expert-cache-per-layer"${TP_ARG}
  ],
  "cwd": "$STRATA_SRC",
  "tokenizer": "$REPO_ROOT/Strata-data/packs/swift-iq3_xxs/tokenizer",
  "model_name": "$MODEL_NAME",
  "log": "$RUN_DIR/server.log",
  "port": $PORT,
  "backend": "sycl",
  "gpu": [${GPUS}],
  "gpus_asked": true,
  "env": {
    "ONEAPI_DEVICE_SELECTOR": "$selector",${STRATA_VERIFY_EAGER:+    "STRATA_VERIFY_EAGER": "$STRATA_VERIFY_EAGER",}
    "STRATA_VERIFY_NO_HOST": "0",
    "STRATA_VERIFY_DEVICE_PLAN": "0",
    "STRATA_WINDOW_SYNC": "0",
    "STRATA_PREFILL_MMQ": "0",
    "STRATA_SPLIT_GROUPS": "$SPLIT_GROUPS",
    "STRATA_SPLIT_MISS_MS": "$SPLIT_MISS_MS",
    "STRATA_SPLIT_HEADROOM": "${STRATA_SPLIT_HEADROOM:-0}",${STRATA_PCIE_FRAC_DEFAULT:+    "STRATA_PCIE_FRAC_DEFAULT": "$STRATA_PCIE_FRAC_DEFAULT",}
    "STRATA_COPY_ENGINE": "0",
    "STRATA_VERIFY_STEPPED": "${STRATA_VERIFY_STEPPED:-0}",
    "IGC_EnableGEPSimplification": "0",
    "SYCL_CACHE_PERSISTENT": "1"
  }
}
JSON
}

case "$cmd" in
  preflight) exec "$PROD_DIR/preflight.sh" ;;
  print-config)
    generate_config
    cat "$CONFIG" ;;
  stop)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    echo "stopped $UNIT" ;;
  status)
    systemctl --user --no-pager status "$UNIT" || true ;;
  start)
    "$PROD_DIR/preflight.sh" >/dev/null
    generate_config
    systemctl --user stop "$UNIT" 2>/dev/null || true
    systemd-run --user --unit="$UNIT" --collect \
      --property=Restart=on-failure --property=RestartSec=5 \
      --setenv=PATH="$PATH" --setenv=HOME="$HOME" \
      --setenv=LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
      --setenv=ONEAPI_DEVICE_SELECTOR="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["env"]["ONEAPI_DEVICE_SELECTOR"])' "$CONFIG")" \
      --setenv=IGC_EnableGEPSimplification=0 --setenv=SYCL_CACHE_PERSISTENT=1 \
      --setenv=PYTHONUNBUFFERED=1 \
      --working-directory="$STRATA_SRC" \
      "$python_bin" "$STRATA_SRC/sycl/serve/server_intel.py" \
      --engine strata --config "$CONFIG" --port "$PORT"
    echo "waiting for http://127.0.0.1:$PORT/health ..."
    for _ in $(seq 1 150); do
      if curl -sf -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"loaded": *true'; then
        echo "READY http://127.0.0.1:$PORT (model $MODEL_NAME, gpus $GPUS)"
        [ "$BENCH" = "1" ] && exec "$PROD_DIR/bench.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" --json "$RUN_DIR/bench-$(date +%Y%m%dT%H%M%S).json"
        exit 0
      fi
      sleep 2
    done
    echo "server did not become ready; see journalctl --user -u $UNIT" >&2
    exit 1 ;;
  *) echo "usage: $0 {start|stop|status|preflight} [--port N] [--bench] [--gpu 0,1]" >&2; exit 2 ;;
esac