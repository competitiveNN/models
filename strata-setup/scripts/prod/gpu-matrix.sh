#!/usr/bin/env bash
# Dual-B580 execution-mode matrix: 1-GPU baseline vs 2-GPU layer split (PP=2).
#
# The SYCL port supports both 2-GPU modes: pipeline/layer split (`--split N --device2 D`)
# and TP=2 (`--tp 2 --device2 D`, expert-sharded with host-staged all-reduce). TP=2 is
# a VRAM-capacity mode (slower decode, ~3.5 GiB/card freed), not a throughput mode.
# This script benchmarks 1-GPU, 2-GPU layer split, and 2-GPU TP=2 on the same host/model.
#
#   ./scripts/prod/gpu-matrix.sh [--runs 3] [--out runs/prod/matrix.json]
set -euo pipefail
PROD_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$PROD_DIR/env.sh"
RUNS=3
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
OUT="${OUT:-$REPO_ROOT/runs/prod/matrix-$(date +%Y%m%dT%H%M%S).json}"
mkdir -p "$(dirname "$OUT")"

run_mode() {
  local name="$1" gpus="$2" port="$3" tp="${4:-}"
  echo "=== $name (gpus=$gpus) ==="
  GPUS="$gpus" PORT="$port" TP="$tp" "$PROD_DIR/deploy.sh" start
  "$PROD_DIR/bench.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --runs "$RUNS" --json "$REPO_ROOT/runs/prod/bench-$name.json" || true
  "$PROD_DIR/deploy.sh" stop
}

run_mode 1gpu 0 1235
run_mode 2gpu-pp2 0,1 1236
run_mode 2gpu-tp2 0,1 1237 TP=2

python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
try:
    a = json.load(open("runs/prod/bench-1gpu.json"))["summary"]
    b = json.load(open("runs/prod/bench-2gpu-pp2.json"))["summary"]
    c = json.load(open("runs/prod/bench-2gpu-tp2.json"))["summary"]
    report = {"mode": "1gpu-vs-2gpu-pp2-vs-tp2", "one_gpu": a, "two_gpu_pp2": b, "two_gpu_tp2": c,
              "decode_speedup_pp2": (b["decode_median"] / a["decode_median"]) if a.get("decode_median") else None,
              "decode_speedup_tp2": (c["decode_median"] / a["decode_median"]) if a.get("decode_median") else None}
except Exception as e:
    report = {"error": str(e)}
json.dump(report, open(out, "w"), indent=2)
print(json.dumps(report, indent=2))
PY
echo "matrix -> $OUT"