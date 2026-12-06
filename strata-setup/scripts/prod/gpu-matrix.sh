#!/usr/bin/env bash
# Dual-B580 execution-mode matrix: 1-GPU baseline vs 2-GPU layer split (PP=2).
#
# The SYCL engine (0.1.7x) has no tensor-parallel primitives: multi-context
# Level-Zero graph capture is unsupported on this driver, so TP=2 is not a
# selectable mode. The 2-GPU mode is pipeline/layer split; this script
# benchmarks it against the 1-GPU baseline on the same host and model.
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
  local name="$1" gpus="$2" port="$3"
  echo "=== $name (gpus=$gpus) ==="
  GPUS="$gpus" PORT="$port" "$PROD_DIR/deploy.sh" start
  "$PROD_DIR/bench.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --runs "$RUNS" --json "$REPO_ROOT/runs/prod/bench-$name.json" || true
  "$PROD_DIR/deploy.sh" stop
}

run_mode 1gpu 0 1235
run_mode 2gpu-pp2 0,1 1236

python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
try:
    a = json.load(open("runs/prod/bench-1gpu.json"))["summary"]
    b = json.load(open("runs/prod/bench-2gpu-pp2.json"))["summary"]
    report = {"mode": "1gpu-vs-2gpu-pp2", "one_gpu": a, "two_gpu_pp2": b,
              "decode_speedup": (b["decode_median"] / a["decode_median"]) if a.get("decode_median") else None,
              "prefill_speedup": (b["prefill_median"] / a["prefill_median"]) if a.get("prefill_median") else None}
except Exception as e:
    report = {"error": str(e)}
json.dump(report, open(out, "w"), indent=2)
print(json.dumps(report, indent=2))
PY
echo "matrix -> $OUT"