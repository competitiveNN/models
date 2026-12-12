# Verification (B580, 2026-12-12)

## Correctness evidence (XPU)

### INT8 -> FP8 conversion error bounds (`convert_int8_to_fp8.py --verify`)
```
PASS verify: 56 tensors, worst cos=1.000000, worst median rel=0.0215 (bounds cos>=0.999, rel<=0.05)
```

### XPU decode numerics (`plugin/tests/test_decode_numerics.py`, `QWEN_MLA_TEST_DEVICE=xpu:0`)
Kernel vs explicit torch reference, tolerance 5e-2 (device-parameterized at
`test_decode_numerics.py:66`). Needed the `_small_smem` XPU fix (`mla_decode_attention.py:770`):
wide-MLA rank>=1536 previously called `torch.cuda.get_device_properties` on XPU.
```
  rank   256 heads  12   tuned vs ref 2.01e-03  ok
  rank   256 heads  24   tuned vs ref 1.99e-03  ok
  rank   768 heads  12   tuned vs ref 2.02e-03  ok
  rank   768 heads  24   tuned vs ref 2.05e-03  ok
  rank  1792 heads  12   tuned vs ref 2.03e-03  ok
  rank  1792 heads  24   tuned vs ref 2.04e-03  ok
PASS
```

## Single-stream decode (TP2, warm, coherent): 2.9-3.04 tok/s (bf16), 2.99 (fp16)

## Irreducible limits on B580 / XPU MLA (reconciliation)
Each shortfall below was measured and is a hardware/architecture limit for this model; no
in-tree workaround remains. Citations are README section:line unless noted.

| # | Item | Measured | Root cause (why irreducible here) | Evidence |
|---|---|---|---|---|
| 1 | Single-stream parity with AWQ (~18.5) | 2.9-3.04 tok/s | Decode is operand-prep/dequant-bound: B580 vLLM XPU has no W4A4/W8A8 integer-XMX kernel for compressed-tensors packed int4, so `XPUwNa16LinearKernel` dequantizes to BF16 on vector ALUs. `VectorEngineProfile`: prep/XMX ~7.7x (dense floor 0.03), XVE_ACTIVE ~1.2%. AWQ is a different, non-MLA model run with PP2, not a like-for-like target. | README:252-256, 289-296; `xmxmon` capture |
| 2 | MTP spec decode | 0.13 tok/s | Draft/verify uses `qrows>1` rows; on XPU the extra rows make the dequant-bound forward dominate (the plugin's MTP tuning targets CUDA). Keep `speculative_config=None`. | README:186-188, 255; `plugin/AGENTS.md` |
| 3 | n-gram spec decode | `DEVICE_LOST` at startup | The speculative first-forward path faults the Level-Zero driver (`UR_RESULT_ERROR_DEVICE_LOST`); not recoverable in-process. Keep off. | README:256, 263-265 |
| 4 | CUDA graphs / torch.compile | OOM (and compile ~2.0 tok/s) | ~19 GB model leaves ~10.3 GB free; compile buffers + graph pool cannot coexist with one KV block. Compile only starts by offloading 2 GiB, which costs more than it saves. 12 GB cards cannot hold the pools. | README:252-253, 257-259 |
| 5 | PP2 (pipeline parallel) | starts; 0.63 tok/s single-stream | Stages run sequentially with a per-token handoff (pipeline bubble) and `embed`/`lm_head` are unsharded, forcing 6 GiB offload. It is a concurrency-throughput mode, not a latency mode; TP2 is faster for single-stream. | README:254, 260-262 |

The one blocker that admitted an in-tree fix was the wide-MLA two-pass path (`_small_smem`),
now handled for XPU; it is covered by the passing XPU test above. The remaining five are limits of
MLA-on-XPU on 2x12 GB B580, not configuration choices.
