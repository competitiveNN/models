# Verification (B580, 2026-12-12)

## INT8 -> FP8 conversion error bounds (`convert_int8_to_fp8.py --verify`)
```
PASS verify: 56 tensors, worst cos=1.000000, worst median rel=0.0215 (bounds cos>=0.999, rel<=0.05)
```

## XPU decode numerics (`plugin/tests/test_decode_numerics.py`, `QWEN_MLA_TEST_DEVICE=xpu:0`)
Kernel vs explicit torch reference, tolerance 5e-2. Requires the `_small_smem` XPU fix
(wide-MLA rank>=1536 two-pass path previously called `torch.cuda.get_device_properties`).
```
  rank   256 heads  12   tuned vs ref 2.01e-03  ok
  rank   256 heads  24   tuned vs ref 1.99e-03  ok
  rank   768 heads  12   tuned vs ref 2.02e-03  ok
  rank   768 heads  24   tuned vs ref 2.05e-03  ok
  rank  1792 heads  12   tuned vs ref 2.03e-03  ok
  rank  1792 heads  24   tuned vs ref 2.04e-03  ok
PASS
```

## Single-stream decode (TP2, warm, 64 tokens, coherent)
| config | tok/s |
|---|---|
| bf16 (run.sh defaults) | 2.89 |
| fp16 (`DTYPE=float16`) | 2.99 |
| PP2 (`TP=1 PP=2`, offload 6 GiB, ctx 512) | 0.63 |

PP2 starts and is correct but is slower single-stream (pipeline bubble, stages run
sequentially); use it only for concurrent throughput. Parity with the AWQ-INT4 build
(~18.5 tok/s) is not attainable for this MLA model on XPU — see README §9.
