#!/usr/bin/env bash
# Reproducible AWQ-INT4 TP2 baseline (foreground; AWQ/run.sh uses `podman run -d`,
# which dies when the launching systemd unit is collected). Measured 17.96 tok/s.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EDGE="$(cd "$HERE/../Qwen3.8-27B-GLA-g2-INT4/vllm/patches/edge" && pwd)"
IMG=ghcr.io/greglechin/vllm-xpu@sha256:ca166ccbb3fab58de2002f0a982eae12cc4b7d6ba81887c7e582a8a4db875a7a
exec /run/host/usr/bin/podman run --rm --replace --pull never \
  --name vllm-awqtp --network host --ipc host --device /dev/dri \
  --security-opt seccomp=unconfined --security-opt label=disable \
  --ulimit memlock=-1 --cap-add SYS_PTRACE \
  -e ZE_AFFINITY_MASK=0,1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e CCL_ATL_TRANSPORT=ofi -e FI_TCP_IFACE=lo -e CCL_KVS_IFACE=lo \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 -e CCL_SYCL_ALLTOALL_TMP_BUF=1 -e CCL_ZE_CACHE_OPEN_IPC_HANDLES=0 \
  -e CCL_ZE_IPC_EXCHANGE=sockets -e CCL_ENABLE_SYCL_KERNELS=0 -e CCL_ALLREDUCE=ring \
  -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 -e CCL_SYCL_SMALL_BUFS_HOST=1 \
  -e CCL_TOPO_P2P_ACCESS=0 -e CCL_SYCL_P2P_LEVEL=0 -e TORCH_LLM_ALLREDUCE=1 \
  -v /home/fra/data/models:/models:ro \
  -v "$EDGE/vllm__wna16_xpu.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/mixed_precision/xpu.py:ro" \
  -v "$EDGE/vllm__multiproc_executor.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py:ro" \
  -v "$EDGE/vllm__xpu_worker.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/xpu_worker.py:ro" \
  -v "$EDGE/vllm__mamba_utils.py:/opt/venv/lib/python3.12/site-packages/vllm/v1/worker/mamba_utils.py:ro" \
  -v "$EDGE/vllm__qwen3_5.py:/opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py:ro" \
  "$IMG" \
  /models/safetensors/Qwen3.8-27B-AWQ-INT4 --served-model-name Qwen3.8-AWQ \
  --host 127.0.0.1 --port 8001 --trust-remote-code --dtype float16 \
  --tensor-parallel-size 2 --disable-custom-all-reduce \
  --gpu-memory-utilization 0.93 --max-model-len 2048 \
  --max-num-seqs 1 --max-num-batched-tokens 1024 \
  --kv-cache-dtype fp8 --mamba-cache-mode align --mamba-ssm-cache-dtype float16 --no-enable-prefix-caching \
  --enforce-eager \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
