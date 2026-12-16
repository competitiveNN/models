#!/usr/bin/env bash
# Qwen3.8-27B-GLA-g2-EXL3-4.0bpw server. Knobs: GPUMEM OFFLOAD_GB MAXLEN MAX_SEQS
#   long context:  defaults (MAXLEN=78000, GPUMEM=0.91, OFFLOAD_GB=2, MAX_SEQS=8, MAX_BATCHED=1664)
#   AWQ-like prefill: chunked prefill, 4096 prefix threshold, prefix caching
#   throughput:    MAX_SEQS=8 MAXLEN=1024 OFFLOAD_GB=2 GPUMEM=0.90 ./run.sh
#   EXL3 plugin:   VLLM_PLUGINS="qwen_mla,xpu_exl3" PYTHONPATH=/plugin/site:/plugin
#   EXL3 int4:     default ON (folded W_eff -> oneDNN int4_gemm_w4a16; lm_head int4; embed int8)
#                  disable with XPU_EXL3_USE_INT4=0 / XPU_EXL3_LMHEAD_INT4=0 / XPU_EXL3_EMBED_INT8=0
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EDGE="$HERE/../../vllm/patches/edge"

# EXL3 OOM troubleshooting ladder (try in order):
#   1. defaults:           GPUMEM=0.85 OFFLOAD_GB=0 TP=2   (sequential worker start via B70_WORKER_AFFINITY)
#   2. lower GPUMEM:       GPUMEM=0.80 OFFLOAD_GB=2 TP=2
#   3. more offload:       GPUMEM=0.75 OFFLOAD_GB=4 TP=2
#   4. single GPU:         TP=1 ZE_AFFINITY_MASK=0 B70_WORKER_AFFINITY=0
GPUMEM="${GPUMEM:-0.91}"
OFFLOAD_GB="${OFFLOAD_GB:-2}"
MAXLEN="${MAXLEN:-78000}"
MAX_SEQS="${MAX_SEQS:-8}"
MAX_BATCHED="${MAX_BATCHED:-1664}"
GDN_META_CACHE="${GDN_META_CACHE:-0}"
PREFIX_CACHING="${PREFIX_CACHING:-1}"
TWO_PASS="${TWO_PASS:-1}"
GDN_BACKEND="${GDN_BACKEND:-}"
TP="${TP:-1}"
PP="${PP:-2}"
DTYPE="${DTYPE:-bfloat16}"
# Force sequential worker startup (avoids concurrent Level Zero context
# creation under TP=2) and per-worker ZE_AFFINITY_MASK via B70_WORKER_AFFINITY.
B70_WORKER_AFFINITY="${B70_WORKER_AFFINITY:-1}"

# In a Toolbox the host podman needs host libs and a writable /run/user runtime dir;
# a direct exec fails (libsubid.so.6 / read-only libpod). Run under the host user manager.
if [ "${VLLM_IN_HOST:-0}" != "1" ] && [ -d /run/host ] && command -v systemd-run >/dev/null 2>&1; then
  exec systemd-run --user --collect --quiet --wait --pipe \
    --setenv=VLLM_IN_HOST=1 --setenv=GPUMEM="$GPUMEM" --setenv=OFFLOAD_GB="$OFFLOAD_GB" --setenv=TP="$TP" --setenv=PP="$PP" --setenv=DTYPE="$DTYPE" \
    --setenv=MAXLEN="$MAXLEN" --setenv=MAX_SEQS="$MAX_SEQS" --setenv=MAX_BATCHED="$MAX_BATCHED" --setenv=GDN_META_CACHE="$GDN_META_CACHE" --setenv=PREFIX_CACHING="$PREFIX_CACHING" --setenv=TWO_PASS="$TWO_PASS" --setenv=GDN_BACKEND="$GDN_BACKEND" -- "$0" "$@"
fi

# Prewarm qwen_mla torch.compile shapes so the first real prompt does not pay ~30-50 s JIT.
if [ "${VLLM_WARMUP:-1}" = "1" ]; then
  (
    for _ in $(seq 1 240); do
      [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8020/health 2>/dev/null)" = "200" ] && break
      sleep 2
    done
    prompt=$(printf 'w %.0s' $(seq 1 1700))
    body=$(printf '{"model":"Qwen3.8-GLA-EXL3","prompt":"%s","max_tokens":8,"ignore_eos":true,"temperature":0}' "$prompt")
    curl -s -m 300 -o /dev/null -H 'Content-Type: application/json' -d "$body" \
      http://127.0.0.1:8020/v1/completions
    short='{"model":"Qwen3.8-GLA-EXL3","prompt":"Hello","max_tokens":8,"ignore_eos":true,"temperature":0}'
    curl -s -m 300 -o /dev/null -H 'Content-Type: application/json' -d "$short" \
      http://127.0.0.1:8020/v1/completions
  ) >/dev/null 2>&1 &
fi

IMG=ghcr.io/greglechin/vllm-xpu@sha256:ca166ccbb3fab58de2002f0a982eae12cc4b7d6ba81887c7e582a8a4db875a7a
if [ "$PREFIX_CACHING" = "1" ]; then
  PREFIX_ARGS=(--enable-prefix-caching --prefix-cache-retention-interval 6656)
else
  PREFIX_ARGS=(--no-enable-prefix-caching)
fi
if [ -n "$GDN_BACKEND" ]; then GDN_ARGS=(--gdn-prefill-backend "$GDN_BACKEND"); else GDN_ARGS=(); fi
exec /run/host/usr/bin/podman run --rm --replace --pull never \
  --name vllm-gla-real --network host --ipc host \
  --device /dev/dri \
  --security-opt seccomp=unconfined --security-opt label=disable \
  --ulimit memlock=-1 --cap-add SYS_PTRACE \
  -e ZE_AFFINITY_MASK=0,1 -e B70_WORKER_AFFINITY="$B70_WORKER_AFFINITY"   -e VLLM_PLUGINS="qwen_mla,xpu_exl3" \
  -e PYTHONPATH=/plugin/site:/plugin \
  -e XPU_EXL3_PACKED_MAPPING='{"qkv_proj":["q_proj","k_proj","v_proj"],"gate_up_proj":["gate_proj","up_proj"]}' \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e QWEN_MLA_PREFILL_WS_ROWS=4096 -e QWEN_MLA_DECODE_BACKEND=triton -e QWEN_MLA_COMPILE=1 -e QWEN_MLA_GDN_META_CACHE="$GDN_META_CACHE" -e QWEN_MLA_TWO_PASS="$TWO_PASS" \
  -e CCL_ATL_TRANSPORT=ofi -e FI_TCP_IFACE=lo -e CCL_KVS_IFACE=lo \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLTOALL_TMP_BUF=1 -e CCL_ZE_CACHE_OPEN_IPC_HANDLES=0 \
  -e CCL_ZE_IPC_EXCHANGE=sockets -e CCL_ENABLE_SYCL_KERNELS=0 -e CCL_ALLREDUCE=ring \
  -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 -e CCL_SYCL_SMALL_BUFS_HOST=1 \
  -e CCL_TOPO_P2P_ACCESS=0 -e CCL_SYCL_P2P_LEVEL=0 -e TORCH_LLM_ALLREDUCE=1 \
  -e SYCL_UR_USE_LEVEL_ZERO_V2=0 -e DISABLE_ESIMD_GDN_OUTPROJ=1 -e NEOReadDebugKeys=1 -e EnableDeferBacking=0 \
  -v /home/fra/data/models:/models:ro \
  -v /home/fra/data/kvcache:/kvcache \
  -v "$HERE/plugin:/plugin:ro,Z" \
  -v "$EDGE/vllm__wna16_xpu.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/mixed_precision/xpu.py:ro" \
  -v "$EDGE/vllm__multiproc_executor.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py:ro" \
  -v "$EDGE/vllm__xpu_worker.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/xpu_worker.py:ro" \
  -v "$EDGE/vllm__mamba_utils.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/mamba_utils.py:ro" \
  -v "$EDGE/vllm__qwen3_5.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py:ro" \
  "$IMG" \
  /models/safetensors/Qwen3.8-27B-GLA-g2-EXL3-4.0bpw \
  --served-model-name Qwen3.8-GLA-EXL3 \
  --host 127.0.0.1 --port 8020 \
  --trust-remote-code --dtype "$DTYPE" \
  --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" --disable-custom-all-reduce \
  --gpu-memory-utilization "$GPUMEM" --cpu-offload-gb "$OFFLOAD_GB" --max-model-len "$MAXLEN" \
  --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BATCHED" \
  --kv-cache-dtype fp8 --mamba-cache-mode align --mamba-ssm-cache-dtype float16 \
  "${PREFIX_ARGS[@]}" \
  "${GDN_ARGS[@]}" \
  --enable-chunked-prefill --long-prefill-token-threshold 4096 \
  --enforce-eager \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  "$@"
