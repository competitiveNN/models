#!/usr/bin/env bash
# Runtime environment for the Strata SYCL engine on the B580 host.
# Source this; do not execute. Works both inside the toolbox and on the host.
# Override any variable before sourcing.

PROD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$PROD_DIR/../.." && pwd)}"
STRATA_SRC="${STRATA_SRC:-$REPO_ROOT/strata-src}"
ENGINE_BIN="${ENGINE_BIN:-$STRATA_SRC/build-sycl-aot7/strata}"
RUNTIME_LIBS="${RUNTIME_LIBS:-/var/home/fra/.local/lib/strata-runtime/oneapi}"

export LD_LIBRARY_PATH="$RUNTIME_LIBS/compiler/2026.2/lib:$RUNTIME_LIBS/mkl/2026.2/lib:$RUNTIME_LIBS/redist/lib:$RUNTIME_LIBS/umf/1.2/lib:$RUNTIME_LIBS/tbb/latest/lib:$RUNTIME_LIBS/dnnl/2026.2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0;level_zero:1}"
export IGC_EnableGEPSimplification="${IGC_EnableGEPSimplification:-0}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
export ZE_ENABLE_VALIDATION_LAYER="${ZE_ENABLE_VALIDATION_LAYER:-0}"
export PYTHONUNBUFFERED=1