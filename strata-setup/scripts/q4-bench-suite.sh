#!/bin/bash
# Qwen4-35B B580 CLIBench sweep: single / split20 / tp2 at real contexts.
# One background job -> one jlog. Model paths are host paths (podman maps /models).
set -u
ROOT=/var/home/fra/dev/models/strata-setup
BIN=$ROOT/strata-src/build-q4lite-sycl-2xb580/strata-q4-lite
IMG="${IMG:-ghcr.io/niko1221/strata:latest-sycl}"
LDP=/opt/strata/components/shapes/q4_lite/engine/0.1.74-linux-x86_64-sycl
# q4-run.sh mounts the model dir at /models in the container: use in-container paths.
MD=/models/Qwen4-35B-A3B-Strata

run() { # name, extra-engine-args
  local name="$1"; shift
  echo "===== $name $(date +%T) ====="
  STRATA_Q4_KV_INT8="${KV_INT8:-0}" scripts/q4-run.sh \
    --model "$MD/Qwen4-35B-A3B-Compact.strata" \
    --ple-gguf "$MD/Qwen4-35B-A3B-PLE-Q4.gguf" \
    --ple-io mmap \
    "$@" 2>&1 | tail -25
  echo "===== END $name $(date +%T) ====="
}

run single --bench-ctx 8192,32768 --bench-gen 64 --max-tokens 1024 \
    --max-ctx 32768 --device 0
run split20 --device 0 --split 20 --device2 1 \
    --bench-ctx 8192,32768 --bench-gen 64 --max-tokens 1024 \
    --max-ctx 32768
run tp2 --device 0 --tp 2 --device2 1 \
    --bench-ctx 8192,32768 --bench-gen 64 --max-tokens 1024 \
    --max-ctx 32768
echo "ALL DONE $(date +%T)"