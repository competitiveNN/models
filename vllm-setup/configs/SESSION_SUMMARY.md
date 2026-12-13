# Session summary — Qwen3.8 GLA-g2-INT4 on 2x B580 (XPU)

Purpose: capture state before switching to a different quant. GLA task is committed and clean.

## Outcome
- GLA-g2-INT4 now runs in the vLLM XPU image at **~12.8 tok/s single-stream** (zero offload, bf16,
  `group_0`+`group_1` int4), coherent (Tokyo/391/4). Started at ~3 tok/s → **4.3x** via removing CPU offload.
- AWQ-INT4 TP2 baseline (same 48 GDN + 16 full-attn arch): **17.96 tok/s**. Residual **~1.4x / 22 ms/token**
  is the 16 `full_attention` (GLA grouped-latent, absorbed) layers vs standard attention; the 48 GDN layers
  are identical in both models.
- Full plan + session findings: `models/Qwen3.8-27B-GLA-g2-INT4/GLA_KERNEL_PLAN.md`.

## Reusable machinery (transferable to another quant of this arch)
- `convert_group1_int4.py`: int8 → pack-quantized int4 gs32 (packed zp), saves ~0.85 GiB/GPU. Validated:
  CT int4 pack convention = signed `[-8,7]`, dequant `((q+8)-(zp+8))*scale`, `pack_to_int32` weight
  `packed_dim=1` / zp `packed_dim=0`, bf16 scale, `.contiguous()`, rebuild index from shard headers.
- `convert_int8_to_fp8.py` (+ `--verify`): alternate int8→FP8 path with cosine/rel error bounds.
- Vendored plugin `models/.../plugin` (qwen-mla rebased): absorbed GLA decode, fixes for this checkpoint
  (`_small_smem` xpu, prefix-only `_ABSORBED_MAPPER`, `_build_decode(max_query_len)`); mount `/plugin:ro`,
  `VLLM_PLUGINS=qwen_mla PYTHONPATH=/plugin/site:/plugin`.
- XPU numeric oracles (run `QWEN_MLA_TEST_DEVICE=xpu:0`): `test_decode_numerics.py` (ranks 256/768/1792),
  `test_two_pass_1792.py`, `test_fp8_kv.py` — all PASS; these are the correctness gates for any new quant.

## GLA-specific gotchas
- Arch `Qwen3_5MLAForConditionalGeneration`, 48 linear_attention (GDN) + 16 full_attention, hidden 5120.
  `mla_ranks`: 256 (3,39), 768 (most), **1792 (layer 11)**; `mla_attention_path=absorbed`, 2 latent groups,
  partial rope, per-head rms, fp8 KV latent cache.
- `lm_head` = `ParallelLMHead` with no quantized params → cannot be quantized. `tie_word_embeddings=false`.
- Materialized GLA variant incompatible with this checkpoint (expects `in_proj_baa`, model has fused `in_proj_ba`).

## Kernel-performance facts (target for parity)
- 12.8 tok/s = 78 ms/token; weights ~20 ms; **~22 ms = 16 GLA layers over standard attention (~1.4 ms/layer)**.
- xmxmon: decode ALU-bound, low XVE occupancy, `XMX_BF16` active, `XMX_INT4=0`.
- Dead ends (measured worse/no-op): `BLOCK_N=32`→0.75; warps8/stages2 no change; SYCL GDN no change;
  fp16 2.18; torch.compile OOM (buffers > ~1.2 GiB KV headroom); Triton int4 GEMV 0.47–0.89×;
  MTP 0.13; n-gram DEVICE_LOST; CUDA graphs OOM; PP2 0.63. Do not repeat blindly.
- Next real lever: SYCL/DPC++ DPAS GLA-decode kernel (or Triton split-K/fusion first); gate ≥17.96 tok/s.

## Environment essentials (for continuity)
- Sandbox = Fedora Kinoite Toolbox; direct podman fails. Launch via
  `systemd-run --user --unit=maki-<n> --collect --quiet -- bash -c '<podman...>' > log &`.
  Host podman `/run/host/usr/bin/podman`; models at `/home/fra/data/models:/models`.
  `run.sh` self-wraps under `systemd-run --user`. If the user bus flaps, use
  `systemd-run --system --uid=fra --gid=fra --setenv=HOME=/home/fra --setenv=XDG_RUNTIME_DIR=/run/user/1000
  --setenv=PATH=/usr/bin:/bin` with `podman` (not `/run/host/...`).
- Startup hang "No available shared memory broadcast block" = stale `/dev/shm/psm_*`/`sem.loky-*`; clean via
  `podman run --rm --ipc host ... rm -f /dev/shm/psm_*`. Repeated `DEVICE_LOST` throttles GPU1 (recover by
  clean restart). Free VRAM ~10.5 GiB; `gpu-memory-utilization` must stay ≤ ~0.92.
- Profiling: xmxmon (see GLA_KERNEL_PLAN.md); counters need `sysctl dev.xe.observation_paranoid=0`.
- Git: root `/var/home/fra/dev/models`, branch `master`. Push blocked (no private key for github-competitiveNN);
  do not `git remote -v`.

## GLA commits
`24d161ce` (plan+xmxmon), `f0681b19`/`9d9f3c5d` (plan), `9c5a0329`, `633484e5`, `8a8e3570`, `7113feb0`,
`591018d1`, `28f5b066`, `eab6c557`, `612e6679`, `1a043d42`, `8535aec4`, `865d5748`, `8f5289d1`, `f4fafd09`.

## Next quant (EXL3-4.0bpw) notes
- EXL3 needs a custom dequant-GEMM kernel; existing plugins (`yeasah/vllm-exl3-plugin`, `cuda-exl3`) are
  CUDA-only → XPU port = SYCL/oneDNN kernel work. Weight format unchanged by parallel mode.
- Bandwidth ceiling at 17.2 GB / 2 GPUs ≈ 53 tok/s; ~20 tok/s if the EXL3 GEMM matches AWQ efficiency;
  with the current GLA attention it would still be ~12–13 unless the attention path is fixed.
- Reuse the numeric-oracle + coherence + xmxmon benchmark protocol above; the int4↔EXL3 weight layout differs,
  so `convert_group1_int4.py` does not directly apply.
