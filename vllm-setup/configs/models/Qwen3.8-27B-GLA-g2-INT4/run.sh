#!/usr/bin/env bash
# Qwen3.8-27B-GLA-g2-INT4 server. Knobs: GPUMEM OFFLOAD_GB MAXLEN MAX_SEQS
#   single-stream: defaults
#   throughput:    MAX_SEQS=8 MAXLEN=1024 OFFLOAD_GB=2 ./run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

GPUMEM="${GPUMEM:-0.92}"
OFFLOAD_GB="${OFFLOAD_GB:-0}"
MAXLEN="${MAXLEN:-1024}"
MAX_SEQS="${MAX_SEQS:-1}"
TP="${TP:-2}"
PP="${PP:-1}"
DTYPE="${DTYPE:-bfloat16}"

# In a Toolbox the host podman needs host libs and a writable /run/user runtime dir;
# a direct exec fails (libsubid.so.6 / read-only libpod). Run under the host user manager.
if [ "${VLLM_IN_HOST:-0}" != "1" ] && [ -d /run/host ] && command -v systemd-run >/dev/null 2>&1; then
  exec systemd-run --user --collect --quiet --wait --pipe \
    --setenv=VLLM_IN_HOST=1 --setenv=GPUMEM="$GPUMEM" --setenv=OFFLOAD_GB="$OFFLOAD_GB" --setenv=TP="$TP" --setenv=PP="$PP" --setenv=DTYPE="$DTYPE" \
    --setenv=MAXLEN="$MAXLEN" --setenv=MAX_SEQS="$MAX_SEQS" -- "$0" "$@"
fi

IMG=ghcr.io/greglechin/vllm-xpu@sha256:ca166ccbb3fab58de2002f0a982eae12cc4b7d6ba81887c7e582a8a4db875a7a
exec /run/host/usr/bin/podman run --rm --replace --pull never \
  --name vllm-gla-real --network host --ipc host \
  --device /dev/dri \
  --security-opt seccomp=unconfined --security-opt label=disable \
  --ulimit memlock=-1 --cap-add SYS_PTRACE \
  -e ZE_AFFINITY_MASK=0,1 -e VLLM_PLUGINS=qwen_mla \
  -e PYTHONPATH=/plugin/site:/plugin \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e QWEN_MLA_PREFILL_WS_ROWS=256 -e QWEN_MLA_DECODE_BACKEND=triton -e QWEN_MLA_COMPILE=1 \
  -e CCL_ATL_TRANSPORT=ofi -e FI_TCP_IFACE=lo -e CCL_KVS_IFACE=lo \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLTOALL_TMP_BUF=1 -e CCL_ZE_CACHE_OPEN_IPC_HANDLES=0 \
  -e CCL_ZE_IPC_EXCHANGE=sockets -e CCL_ENABLE_SYCL_KERNELS=0 -e CCL_ALLREDUCE=ring \
  -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 -e CCL_SYCL_SMALL_BUFS_HOST=1 \
  -e CCL_TOPO_P2P_ACCESS=0 -e CCL_SYCL_P2P_LEVEL=0 -e TORCH_LLM_ALLREDUCE=1 \
  -v /home/fra/data/models:/models:ro \
  -v /home/fra/data/kvcache:/kvcache \
  -v "$HERE/plugin:/plugin:ro,Z" \
  "$IMG" \
  /models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU \
  --served-model-name Qwen3.8-GLA \
  --host 127.0.0.1 --port 8020 \
  --trust-remote-code --dtype "$DTYPE" \
  --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" --disable-custom-all-reduce \
  --gpu-memory-utilization "$GPUMEM" --cpu-offload-gb "$OFFLOAD_GB" --max-model-len "$MAXLEN" \
  --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 1024 \
  --kv-cache-dtype fp8 --mamba-cache-mode align --mamba-ssm-cache-dtype float16 --no-enable-prefix-caching \
  --enforce-eager \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  "$@"
