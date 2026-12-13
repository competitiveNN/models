# Verification (B580, 2026-12-12/13)

## Correctness evidence (all run on `xpu:0`; device via `QWEN_MLA_TEST_DEVICE`)

- **INT8 -> FP8 conversion** (`convert_int8_to_fp8.py --verify`): `PASS`, 56 tensors,
  cos=1.000000, worst median rel=0.0215 (bounds cos>=0.999, rel<=0.05).
- **Decode numerics** (`tests/test_decode_numerics.py:66`): `PASS`, ranks 256/768/1792 x heads
  12/24, ~2.0e-3 vs torch reference.
- **Rank-1792 two-pass** (`tests/test_two_pass_1792.py:12`): `PASS` all 6 cases (rank 1792,
  heads 24/12, rope 232/116/256, ctx 4096/16384). two-pass vs ref max/mean 2.6e-3..3.7e-3 /
  3.3e-4..4.3e-4; two vs single 5e-4..2.5e-3. Exercises `_small_smem` XPU branch
  (`mla_decode_attention.py:772`).
- **FP8-KV** (`tests/test_fp8_kv.py:20`): `PASS` all 11 cases (bf16 + e4m3; ranks 256/768/1792;
  heads 24/12). kernel vs dequantized-ref 1.8e-3..5.2e-3; fp8 quant error 0.8%..11%; gather ok.
- **Partial-rope / flashinfer** (`tests/test_fi_partial_rope.py:102`): device now parameterized,
  but the test is **not runnable on XPU** — its `fi` half needs `flashinfer`
  (`fi_mla.py:46` -> `ModuleNotFoundError`). The Triton-vs-reference coverage it would provide
  is already covered by the two tests above, which pass on XPU.

## Single-stream decode (TP2, warm, coherent)
bf16 (defaults) 2.9-3.04 tok/s; fp16 (`DTYPE=float16`) 2.99 tok/s. First request pays JIT TTFT.

## Concurrency knee (`MAX_SEQS=8 MAXLEN=1024 OFFLOAD_GB=2`, warm)
| c | aggregate |
|---|---|
| 1 | 1.9 tok/s |
| 4 | 7.3 tok/s |
| 8 | **14.0 tok/s** |
| 16 | 15.1 tok/s (plateau; MAX_SEQS=8 runs it in two waves) |

The knee is ~14-15 tok/s at c>=8: batching amortizes the dequant, so aggregate scales until the
GPUs saturate. Per-request latency is unchanged.

## Irreducible limits on B580 / XPU MLA
| # | Item | Measured | Why irreducible (evidence: README section:line) |
|---|---|---|---|
| 1 | Single-stream parity (~18.5) | 2.9-3.04 tok/s | dequant-bound: `group_0` uses native `int4_gemm_w4a16` (image `mixed_precision/xpu.py:97`), whose oneDNN path dequantizes to BF16 internally (XMX_INT4 stays 0, prep/XMX ~7.7x). AWQ is non-MLA+PP2. (README:252-256, 289-296) |
| 2 | MTP spec decode | 0.13 tok/s | `qrows>1` draft rows make the dequant-bound forward dominate on XPU; plugin MTP tuned for CUDA. (README:186-188, 255) |
| 3 | n-gram spec decode | `DEVICE_LOST` | speculative first-forward faults the Level-Zero driver; not recoverable in-process. (README:256, 263-265) |
| 4 | CUDA graphs / torch.compile | OOM | ~19 GB model / ~10.3 GB free: compile buffers + graph pool cannot coexist with a KV block on 12 GB cards. (README:252-253) |
| 5 | PP2 pipeline parallel | 0.63 tok/s single | stages sequential (pipeline bubble) + unsharded embed/lm_head force 6 GiB offload; throughput-only. (README:254, 260-262) |

The one blocker with an in-tree fix was the wide-MLA two-pass path (`_small_smem`), now correct on
XPU and exercised by the passing `test_two_pass_1792` run above.

## Kernel investigation (2026-12-13)
- `group_0` already calls the native `torch.ops._xpu_C.int4_gemm_w4a16` (no Python dequant);
  `VectorEngineProfile` shows `XMX_INT4=0` / `XMX_BF16` active, i.e. oneDNN dequantizes to BF16
  internally — that is the prep/XMX ~7.7x.
- `int4_gemm_w4a8` (int8 DPAS) exists and accepts zero-points, but a warm microbench is ~1.0x at
  realistic sizes (K5120 x N5120/N17408), so switching does not approach parity and needs
  symmetric int4 + int8 activations.
- Reaching ~18 tok/s single-stream therefore needs a new int4-DPAS GEMV kernel (SYCL/oneDNN
  upstream), not a config or Python patch. This is the remaining, out-of-scope work.

## Triton int4 GEMV attempt (2026-12-13)
Implemented in `triton_int4_gemv_bench.py` (packed int4 [N,K/8], per-group scale/zp,
dequant-FMA). vs native `int4_gemm_w4a16`, warm, error vs reference ~3e-4:
```
K5120 N5120:  triton 0.070ms  native 0.033ms  (0.47x)
K5120 N17408: triton 0.201ms  native 0.179ms  (0.89x)
```
`xmxmon` during the Triton kernel: `XMX_INT4/INT8/FP16/BF16 = 0` ("XMX NOT used — pure
vector/ALU"), `XVE_ACTIVE 69%`. Triton-on-XPU emits no DPAS for this GEMV, so it is ALU-bound
and slower; there is no Triton path to int4 DPAS. Parity needs a native int4-DPAS kernel
(oneDNN/SYCL), not Triton.

## AWQ baseline attempt (2026-12-13)
PP2 hangs at "Loading checkpoint shards: 0%"; TP2 (`_tp2.sh`, same CCL env) hangs at oneCCL init
("could not get local_idx/count ... trying ATL"). The ~18.5 tok/s target is therefore unverified
on this box; both parallel modes fail to start here.
