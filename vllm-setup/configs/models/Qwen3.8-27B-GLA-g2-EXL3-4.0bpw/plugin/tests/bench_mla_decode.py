"""Synthetic microbenchmark for the MLA decode attention path (XPU).

Run inside the vllm-xpu image with /plugin mounted:
  python plugin/tests/bench_mla_decode.py [seq_len ...]
"""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, "/plugin")
sys.path.insert(0, "/plugin/site")
import qwen_mla.ops.mla_decode_attention as m


def run_case(rank: int, seq_len: int, batch: int = 1) -> None:
    dev = torch.device("xpu")
    lv = rank
    packed_rope = 232
    rms = 24
    row = lv + 256
    page = 1664 if rank == 768 else (3328 if rank == 256 else 832)
    pages = max(2, (seq_len + page - 1) // page)
    kv = torch.zeros((pages, page, row), dtype=torch.uint8, device=dev).view(
        torch.float8_e4m3fn
    )
    q = torch.randn((batch, 24, row), dtype=torch.bfloat16, device=dev)
    k4 = kv.unsqueeze(2)
    vc = k4[..., :lv]
    bt = torch.arange(pages, dtype=torch.int32, device=dev).repeat(batch, 1)
    sl = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
    ks = torch.tensor(0.04, dtype=torch.float32, device=dev)
    o = torch.empty((batch, 24, lv), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((batch, 24), dtype=torch.bfloat16, device=dev)
    splits = 1
    logits = torch.empty((batch, 24, splits, lv + 1), dtype=torch.float32, device=dev)
    rms_offset = lv + packed_rope

    def call():
        m.decode_attention_fwd(
            q, k4, vc, o, lse, bt, sl, logits, splits, 1.0, page,
            k_scale=ks, v_scale=ks, is_mla=True, rms_offset=rms_offset,
            rms_bf16=False, rms_log8=True, qrows=1,
        )

    for _ in range(5):
        call()
    torch.xpu.synchronize()
    a = torch.xpu.Event(enable_timing=True)
    b = torch.xpu.Event(enable_timing=True)
    a.record()
    n = 100
    for _ in range(n):
        call()
    b.record()
    torch.xpu.synchronize()
    print(
        f"rank={rank} seq={seq_len} batch={batch} splits={splits} "
        f"ms={a.elapsed_time(b) / n:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    lens = [int(x) for x in sys.argv[1:]] or [2, 512, 2048]
    for seq_len in lens:
        run_case(768, seq_len, 1)
    for seq_len in lens:
        if seq_len <= 1024:
            run_case(256, seq_len, 1)
