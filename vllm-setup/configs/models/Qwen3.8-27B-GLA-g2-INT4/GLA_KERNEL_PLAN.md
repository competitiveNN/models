# GLA Kernel Plan — reach standard-attention parity

Goal: close the ~**22 ms/token** gap (GLA 12.8 tok/s / 78 ms → AWQ 17.96 / 55.7 ms) by making the
**16 full-attention (Grouped Latent Attention) layers** cost no more than standard attention.
The 48 GDN layers are identical to AWQ and are out of scope.

## Baseline facts (measured)
- Zero offload, bf16, `group_0`+`group_1` int4, `/models/.../GLA-g2-INT4-XPU`, TP2.
- Per token: weights ≈20 ms; 16 GLA layers ≈+22 ms vs standard attention (~1.4 ms/layer).
- `xmxmon` (zero offload): ALU-heavy / low XVE occupancy; attention is the exploit target.
- Oracles: `tests/test_decode_numerics.py` (ranks 256/768/1792, tol 5e-2), `test_two_pass_1792.py`,
  `test_fp8_kv.py`. Coherence gate: capital→Tokyo, 17*23→391, 2+2→4.

## Scope (absorbed GLA decode)
Fuse per token: latent q/kv projections, fp8 KV latent cache dequant + per-layer scales,
per-head rms, partial rope over the packed-rope window, 2 latent groups, online softmax with
split-K, fused epilogue. Separate kernels for prefill and multi-row (`qrows>1`) verify.

## Phases (each has a numeric + throughput gate)
0. **Instrument** (1–2 d): per-layer timing / xmxmon `ComputeBasic` to confirm the 16-layer split;
   freeze a 64-token, warm, 2-run benchmark harness vs the 17.96 baseline.
1. **Triton tuning** (days–weeks): split-K, `BLOCK_H/N`, warps, stages, occupancy per rank;
   fuse rms+rope+dequant; avoid the ALU-bound scalar path. Gate: ≥10 % on the 16-layer cost,
   numerics pass. (Known: `BLOCK_N=32`→0.75 tok/s, warps/stages→no change — do not repeat.)
2. **Triton restructure**: persistent kernel + `tl.dot` (BF16/FP8) so qk/pv use XMX; reduce
   per-token launches. Gate: xmxmon shows raised XMX / occupancy, closer to standard attention.
3. **SYCL/DPC++ custom kernel** (weeks–months; the real lever): DPAS (int8/fp8/bf16) operands,
   SIMD16/32 subgroups, SLM tiling, split-K, prefetch; build into `vllm_xpu_kernels`, register op,
   select via a plugin env (e.g. `GLA_DECODE_BACKEND=sycl`). Gate: beats Triton materially;
   numerics pass for ranks 256/768/1792 × 2 groups × fp8 KV × `qrows>1`.
4. **Integrate**: wire backend selection in `run.sh`/plugin; keep default = current Triton until
   parity; full numerics suite + coherence + benchmark. Update VERIFICATION/README.
5. **Harden**: prefill, MTP verify, long-context, fp8 KV scales, per-rank edge cases.

## Validation & benchmark protocol
- Numerics: `test_decode_numerics` (cos>0.999, rel ≤ 5e-2), `test_two_pass_1792`, `test_fp8_kv`,
  plus new per-rank comparisons vs the fp32 reference.
- Coherence: Tokyo / 391 / 4 via `/v1/chat/completions`.
- Throughput: warm, 64 tokens, 2 runs; **acceptance = single-stream ≥ 17.96 tok/s** (or the
  measured max with the residual documented).
- Profiling: `xmxmon` `VectorEngineProfile` (XMX per precision), `ComputeBasic` (occupancy/ALU),
  `MemoryProfile` (coalescing/bandwidth). Counters require `dev.xe.observation_paranoid=0`.

## Files
- `plugin/qwen_mla/ops/mla_decode_attention.py`, `mla_impl.py`, `qwen3_5_mla.py` (Triton path).
- New: `plugin/qwen_mla/kernels/` (SYCL/DPC++) or the `vllm_xpu_kernels` build track.
- `run.sh` env wiring; `plugin/tests/*` for new numeric gates.

## Risks / mitigations
- Triton-XPU codegen limits (no int4/fp8 `tl.dot`, weak async) → plateau; mitigate by moving to
  SYCL at phase 3.
- DPAS operand-layout complexity / correctness → gate every phase on the numeric oracles.
- Benchmark sensitivity to desktop GPU contention → warm 2-run average, note free-VRAM state.
- Effort: a competent Xe/SYCL engineer ≈ **4–10 weeks** for a GLA decode kernel that closes 22 ms;
  Triton phases may already recover 10–30 %.

## Acceptance
1. Single-stream GLA ≥ 17.96 tok/s (parity) at zero offload, int4, bf16; or documented measured max.
2. Numerics within bounds on all ranks/groups/fp8; coherence Tokyo/391/4.
3. Default launcher unchanged unless parity is reached; all experiments reversible.

---

## Session findings for implementers (2026-12-13)

### Environment / launching
- Fedora Kinoite Toolbox sandbox: direct podman fails (`libsubid`, read-only `/run/user/1000/libpod`).
  Launch via user manager: `systemd-run --user --unit=maki-<n> --collect --quiet -- bash -c '...podman...' > log`.
  Host podman in-sandbox = `/run/host/usr/bin/podman`; model mount `/home/fra/data/models:/models`.
  `run.sh` self-wraps under `systemd-run --user`.
- User systemd bus is intermittent ("Failed to connect to user scope bus"). Fallback:
  `systemd-run --system --uid=fra --gid=fra --setenv=HOME=/home/fra --setenv=XDG_RUNTIME_DIR=/run/user/1000 --setenv=PATH=/usr/bin:/bin -- bash -c '...'`
  and inside that context use `podman` (NOT `/run/host/...`); make a host-path launcher via
  `sed 's|/run/host/usr/bin/podman|podman|' run.sh`.
- Stale host `/dev/shm/psm_*`/`sem.loky-*` from killed engines → startup hangs ("No available shared
  memory broadcast block"). Clean: `podman run --rm --ipc host ... rm -f /dev/shm/psm_* /dev/shm/sem.loky-*`.
- Repeated `DEVICE_LOST` degrades GPU1 (144 vs 395 TFLOPS → LLM ~0.1–3 tok/s); recovers on clean
  restart. Desktop apps (Stremio) steal ~1 GiB; free VRAM ~10.5 GiB. Don't `git remote -v`; push is
  blocked (no private key for github-competitiveNN).

### Model / checkpoint
- `Qwen3_5MLAForConditionalGeneration` = **GLA (Grouped Latent Attention)**: 48 `linear_attention`
  (GDN) + 16 `full_attention`, hidden 5120, 64 layers. AWQ model (`Qwen3_5ForConditionalGeneration`)
  has the **same 48/16 split** — GDN identical, so the parity gap is the 16 full-attn layers.
- Per-layer `mla_ranks`: 256 (layers 3,39), 768 (most), **1792 (layer 11)**; `mla_attention_path=absorbed`,
  `mla_latent_groups=2`, partial rope, per-head rms, fp8 KV latent cache.
- Dir `/home/fra/data/models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU`: shards 1,5 symlink to source
  (`/models/safetensors/Qwen3.8-27B-GLA-g2-INT4/`), shards 2,3,4 rewritten.
- Quant: `group_0` int4 gs32 asymmetric (packed I32 weight `[out,in/8]`, packed I32 zp `[out/8,in/32]`,
  bf16 scale `[out,in/32]`); `group_1` converted int8→int4 by `convert_group1_int4.py` (saves 0.85 GiB/GPU,
  enables zero offload). `convert_int8_to_fp8.py --verify` = alternate converter with error bounds.
- CT int4 pack convention (validated vs group0): unpack = signed `[-8,7]`; dequant =
  `((q+8) - (zp+8)) * scale`; pack with `compressed_tensors...pack_quantized.helpers.pack_to_int32`,
  `packed_dim=1` (weight) / `0` (zp); scale bf16; shape I64; tensors must be `.contiguous()`.
  Rebuild the index by scanning actual shard headers — aux `weight_scale/shape` may live in a
  different shard than `weight_packed`.
- `lm_head` = `ParallelLMHead` with no quantized params → cannot be FP8-quantized. `tie_word_embeddings=false`.

### Plugin (`plugin/`, mounted `/plugin`)
- Env: `VLLM_PLUGINS=qwen_mla PYTHONPATH=/plugin/site:/plugin`.
- Decode: `qwen_mla/ops/mla_decode_attention.py` (`decode_attention_fwd`, `_decode_grouped_att_m_fwd`;
  two-pass when `Lv>=1536 and _small_smem`). Knobs: `QWEN_MLA_BLOCK_H/_BLOCK_N/_NUM_WARPS/_NUM_STAGES/
  _TWO_PASS/_GROUPED_VERIFY/_SPLITK_SCRATCH_MB/_PAGE_ALIGNED/_RELOAD_V`.
- `_small_smem` fixed to return True for xpu/cpu (was `torch.cuda.get_device_properties` → XPU crash).
- Absorbed: `qwen3_5_mla.py` (prefix-only `_ABSORBED_MAPPER`), `mla_impl.py` (`QwenMLATritonBackend`,
  `_build_decode(..., max_query_len)`).
- `qwen3_5_mla_materialized.py` (would use FlashAttention) is INCOMPATIBLE: expects `in_proj_baa`,
  checkpoint has fused `in_proj_ba`.
- GDN: image `qwen_gdn_linear_attn.py`; `--gdn-prefill-backend sycl` available (`_xpu_C.gdn_attention`
  after `import vllm._xpu_ops`) but **no gain** vs Triton.
- XPU ops present: `fp4_gemm, fp8_gemm, fp8_gemm_w8a16, int4_gemm_w4a16, int4_gemm_w4a8, gdn_attention`.
  `int4_gemm_w4a16` dequantizes to BF16 internally (XMX_INT4=0).
- Tests on XPU: `QWEN_MLA_TEST_DEVICE=xpu:0 PYTHONPATH=/plugin`; `test_decode_numerics.py`,
  `test_two_pass_1792.py`, `test_fp8_kv.py` PASS; `test_fi_partial_rope.py` needs flashinfer (CUDA-only).

### Measured decomposition & negatives (do not blindly repeat)
- AWQ TP2 **17.96 tok/s** (repro `_awqtp.sh`, foreground). GLA: 2.99→(offload 0.4)6.78→(zero offload, int4) **12.8**.
- 12.8 = 78 ms/token; weights ≈20 ms; **~22 ms is the 16 GLA layers over standard attention (~1.4 ms/layer)**.
- Negative: `BLOCK_N=32`→0.75; warps8/stages2→no change; SYCL GDN→no change; fp16→2.18; torch.compile→OOM
  (buffers > ~1.2 GiB KV headroom); Triton int4 GEMV→0.47–0.89×, XMX=0; MTP 0.13; n-gram DEVICE_LOST;
  graphs OOM; PP2 0.63.

### Profiling (xmxmon)
- Build: `podman run --rm -v /home/fra/dev/xmxmon:/src:ro -v <out>:/out --entrypoint bash <img>
  -c 'g++ -O2 -I/usr/include -o /out/xmxmon /src/xmxmon.cpp -lze_loader'`.
- Unlock counters: `systemd-run --system ... sysctl -w dev.xe.observation_paranoid=0`.
- `xmxmon --device N --group VectorEngineProfile|ComputeBasic|MemoryProfile --period-ms 100 --duration S
  --out caps.csv`, summarize with `xmx-summary.py --detailed`. Prior: ALU-bound, low XVE, XMX_BF16 active.

### Benchmark protocol
- Warm (2 runs), 64 tokens, temp 0, ignore_eos; tok/s = tokens/(total−ttft). Gate vs **17.96**.
  Coherence: capital→Tokyo, 17*23→391, 2+2→4.

### First concrete steps
1. Profile 16-vs-48 layer split at zero offload (xmxmon `ComputeBasic` + per-layer timing) to confirm 22 ms.
2. Triton split-K/tile tuning of `_decode_grouped_att_m_fwd` (fuse rms+rope+dequant), per rank.
3. If Triton plateaus → SYCL/DPC++ DPAS GLA-decode kernel in `vllm_xpu_kernels`, select via env; gate on
   the numeric oracles + coherence + ≥17.96 tok/s.
