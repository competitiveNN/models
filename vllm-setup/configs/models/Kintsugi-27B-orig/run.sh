#!/usr/bin/env bash
# Launch Kintsugi-27B-INT4 (Qwen3.5 arch, 48 GDN + 16 full-attn) on 2x Arc B580, PP2.
#
# Weights: $HOME/data/models/safetensors/Kintsugi-27B-INT4
#   (converted from the Kintsugi-27B GGUF by tools/convert_kintsugi_to_safetensors.py,
#    requantized to compressed-tensors pack-quantized int4 by tools/quantize_int4.py).
#
# Launch Kintsugi-27B on 2x Arc B580. Two serving paths:
#   DEFAULT (INT4 compressed-tensors):  ./run.sh                     (~20 tok/s PP2)
#   NATIVE ESCHA W2 (Triton XPU kernel): KINTSUGI_NATIVE=1 ./run.sh
# The native path uses escha_code/escha_rin/escha_rout tensors with a
# Triton XPU dequant-GEMM kernel instead of compressed-tensors int4.
#
# NOTE: the pinned vllm-xpu image digest used by the other model dirs is not present on
# this host; the local image id d8782da49086 (vllm 0.1.dev1+gae0659186) is used instead.
set -euo pipefail

IMAGE="${VLLM_IMAGE:-d8782da49086}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EDGE="$HERE/vllm/patches/edge"

LOG="${VLLM_LOG:-$HERE/log/vllm.log}"
NAME="${VLLM_NAME:-kintsugi}"
PORT="${VLLM_PORT:-8001}"
RESTART="${VLLM_RESTART:-no}"
MODEL="${VLLM_MODEL:-/models/safetensors/Kintsugi-27B-INT4}"
ZE_MASK="${VLLM_ZE_AFFINITY:-0,1}"
KINTSUGI_NATIVE="${KINTSUGI_NATIVE:-0}"
mkdir -p "$(dirname "$LOG")"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-1073741824}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-8}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-2048}"

# Offload mmaps of killed engines stay in /dev/shm (tmpfs = RAM); only prune when no
# container of this name is running -- never touch a live engine's file.
if [ "$(podman inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
  rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/psm_* 2>/dev/null || true
fi

podman run -d --name "$NAME" --restart "$RESTART" \
  --log-driver k8s-file --log-opt "path=$LOG" \
  --network host --ipc host \
  --device /dev/dri:/dev/dri \
  --ulimit memlock=-1 \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt label=disable \
  --pull never \
  -e ZE_AFFINITY_MASK="$ZE_MASK" \
  -e B70_WORKER_AFFINITY=1 \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLTOALL_TMP_BUF=1 \
  -e CCL_ZE_CACHE_OPEN_IPC_HANDLES=0 \
  -e CCL_ZE_IPC_EXCHANGE=sockets \
  -e CCL_ENABLE_SYCL_KERNELS=0 \
  -e CCL_ALLREDUCE=ring \
  -e TORCH_LLM_ALLREDUCE=1 \
  -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 \
  -e SYCL_UR_USE_LEVEL_ZERO_V2=0 \
  -e DISABLE_ESIMD_GDN_OUTPROJ=1 \
  -e CCL_ATL_TRANSPORT=ofi \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e CCL_SYCL_SMALL_BUFS_HOST=1 -e CCL_TOPO_P2P_ACCESS=0 -e CCL_SYCL_P2P_LEVEL=0 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e FI_TCP_IFACE=lo -e CCL_KVS_IFACE=lo \
  -e NEOReadDebugKeys=1 -e EnableDeferBacking=0 \
  -v /home/fra/data/models:/models:ro \
  -v /home/fra/data/kvcache:/kvcache \
  -v "$EDGE/vllm__wna16_xpu.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/mixed_precision/xpu.py:ro" \
  -v "$EDGE/vllm__multiproc_executor.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py:ro" \
  -v "$EDGE/vllm__xpu_worker.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/xpu_worker.py:ro" \
  -v "$EDGE/vllm__mamba_utils.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/mamba_utils.py:ro" \
  -v "$EDGE/vllm__qwen3_5.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py:ro" \
  -v "$EDGE/vllm__gdn_attn.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/attention/backends/gdn_attn.py:ro" \
  -e KINTSUGI_NATIVE="$KINTSUGI_NATIVE" \
  -e VLLM_PLUGINS="${VLLM_PLUGINS:-}" \
  -e PYTHONPATH="${PYTHONPATH:-}" \
  "$IMAGE" \
  "$MODEL" --served-model-name Kintsugi-27B --dtype float16 \
  --host 127.0.0.1 --port "$PORT" \
  --long-prefill-token-threshold 4096 --gpu-memory-utilization 0.75 \
  --kv-cache-dtype fp8 \
  --pipeline-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --max-num-seqs "$VLLM_MAX_SEQS" --max-num-batched-tokens "$VLLM_MAX_BATCHED_TOKENS" --block-size 64 \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --trust-remote-code --enable-chunked-prefill --generation-config auto \
  --chat-template "$MODEL/chat_template.jinja" \
  --mamba-ssm-cache-dtype float16 \
  --kv-cache-memory="$KV_CACHE_BYTES" \
  --enforce-eager --compilation-config '{"cudagraph_mode":"NONE"}' \
  --mm-processor-kwargs '{"min_pixels":262144,"max_pixels":262144}' \
  --enable-per-request-metrics --enable-prompt-tokens-details \
  --enable-force-include-usage

# The GDN Triton kernels are JIT-warmed on the first request (first decode is ~2x slower).
# Warm serially here, then with an 8-way burst, so real traffic never hits the cold path.
( for _ in $(seq 1 120); do
    [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break
    sleep 5
  done
  body='{"model":"Kintsugi-27B","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
  curl -s -m 300 -o /dev/null -H 'Content-Type: application/json' -d "$body" \
    http://127.0.0.1:$PORT/v1/chat/completions
  for _ in 1 2 3 4 5 6 7 8; do
    curl -s -m 300 -o /dev/null -H 'Content-Type: application/json' -d "$body" \
      http://127.0.0.1:$PORT/v1/chat/completions &
  done
  wait
  echo "kintsugi warmup done" ) >/dev/null 2>&1 &

echo "started $NAME on 127.0.0.1:$PORT (log: $LOG)"