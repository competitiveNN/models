"""Microbench ops.exl3_linear for M=1 decode shape K=5120 N=5120."""
import os, sys, time
sys.path.insert(0, os.environ.get("PLUGIN_DIR", "/plugin"))
sys.path.insert(0, os.path.join(sys.path[0], "site"))
import torch
import xpu_exl3.ops as ops

dev = "xpu"
M, K, N = 1, 5120, 5120
groups = 2
trellis = torch.zeros(K // 16, N // 16, 64, dtype=torch.int16, device=dev)
suh = torch.ones(groups, K, dtype=torch.float16, device=dev)
svh = torch.ones(N, dtype=torch.float16, device=dev)
x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
group_n = [N // groups] * groups
n_warm = 3
n_iter = 30
for _ in range(n_warm):
    _ = ops.exl3_linear(x, trellis, suh, svh, group_n, 2)
torch.xpu.synchronize()
ts = []
for _ in range(n_iter):
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    y = ops.exl3_linear(x, trellis, suh, svh, group_n, 2)
    torch.xpu.synchronize()
    ts.append((time.perf_counter() - t0) * 1e3)
ts.sort()
mean = sum(ts) / len(ts)
p50 = ts[len(ts) // 2]
mn = min(ts); mx = max(ts)
print(f"BENCH M={M} K={K} N={N} g={groups} n_warm={n_warm} n_iter={n_iter} "
      f"mean={mean:.4f}ms p50={p50:.4f}ms min={mn:.4f}ms max={mx:.4f}ms", flush=True)