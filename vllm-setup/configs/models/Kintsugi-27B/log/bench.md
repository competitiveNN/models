# Kintsugi-27B-INT4 bench — 2x Arc Pro B580, PP2, eager

Config: `run.sh` defaults (24576 ctx / 1 GiB KV per card / max-num-seqs 8 /
max-num-batched-tokens 2048, block-size 64, fp8 KV, FlashAttention).

```
single, 256 tokens       12.7 s   -> 20.1 tok/s     (steady; first request 8.9 tok/s = Triton JIT warmup)
8x128 parallel           24.3 s   -> 59.9 tok/s aggregate
16x64  parallel          20.5 s   -> 92.9 tok/s aggregate
prefill, 18056 tokens     7.4 s   -> 2430 tok/s
```

Ablation: `max-num-seqs 4` drops the 8x128 aggregate from ~60 to ~34 tok/s.

Worker split: PP0 9.93 GiB / PP1 11.43 GiB per card (of 12 GiB); KV pool 53,248 tokens.
```
