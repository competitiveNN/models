#!/bin/bash
set -euo pipefail
ROOT=/var/home/fra/dev/models/strata-setup
MODELS=/var/home/fra/data/models/strata
IMG="${IMG:-ghcr.io/niko1221/strata:latest-sycl}"
LDP="${LDP:-/opt/strata/components/shapes/q4_lite/engine/0.1.74-linux-x86_64-sycl}"
ENGINE="${ENGINE:-/work/strata-src/build-q4lite-sycl-2xb580/strata-q4-lite}"
exec podman run --rm -i --device /dev/dri \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  -v "$ROOT:/work:ro" -v "$MODELS:/models:ro" \
  -e LD_LIBRARY_PATH="$LDP" \
  -e ONEAPI_DEVICE_SELECTOR="${SELECTOR:-level_zero:0;level_zero:1}" \
  -e STRATA_Q4_RESERVE_MIB="${STRATA_Q4_RESERVE_MIB:-128}" \
  -e STRATA_PROMPT_ATTN_XMX="${STRATA_PROMPT_ATTN_XMX:-32}" \
  -e STRATA_PROMPT_ATTN_ESIMD="${STRATA_PROMPT_ATTN_ESIMD:-0}" \
  -e STRATA_Q4_KV_INT8="${STRATA_Q4_KV_INT8:-0}" \
  -e STRATA_Q4_PACK_FORCE="${STRATA_Q4_PACK_FORCE:-1}" \
  -e STRATA_SY_RELAXED_LIMITS="${STRATA_SY_RELAXED_LIMITS:-1}" \
  -e SYCL_CACHE_PERSISTENT=0 \
  -e Q4_MOE_TRACE="${Q4_MOE_TRACE:-}" \
  ${STRATA_Q4_STAGE_PROF:+ -e STRATA_Q4_STAGE_PROF="$STRATA_Q4_STAGE_PROF"} \
  ${STRATA_Q4_DECODE_PROF:+ -e STRATA_Q4_DECODE_PROF="$STRATA_Q4_DECODE_PROF"} \
  ${STRATA_Q4_NO_GRAPH:+ -e STRATA_Q4_NO_GRAPH="$STRATA_Q4_NO_GRAPH"} \
  ${STRATA_Q4_FUSED:+ -e STRATA_Q4_FUSED="$STRATA_Q4_FUSED"} \
  ${STRATA_Q4_TIME_DECODE:+ -e STRATA_Q4_TIME_DECODE="$STRATA_Q4_TIME_DECODE"} \
  ${Q4_MOE_XMX:+ -e Q4_MOE_XMX="$Q4_MOE_XMX"} \
  ${Q4_MOE_XMX_MIN:+ -e Q4_MOE_XMX_MIN="$Q4_MOE_XMX_MIN"} \
  --entrypoint "$ENGINE" "$IMG" "$@"
