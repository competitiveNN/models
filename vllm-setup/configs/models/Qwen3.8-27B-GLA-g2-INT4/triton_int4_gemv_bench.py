"""Triton int4 GEMV (M=1) vs native int4_gemm_w4a16/w4a8 on XPU.

Checks whether a Triton dequant-GEMV can beat oneDNN's int4 GEMM for batch-1
decode, and (optionally) whether Triton emits XMX at all.  Packed layout:
W int32 [N, K/8] (8 uint4 per word, low nibble first); S fp16 [N, K/GS];
Z fp16 [N, K/GS] zero-points; X fp16 [K]; Y fp16 [N]. Dequant w=(q-zp)*s.
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def int4_gemv_kernel(Y, X, W, S, Z, K: tl.constexpr, GS: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0)
    acc = 0.0
    for k0 in tl.static_range(0, K, BK):
        offs = k0 + tl.arange(0, BK)
        packed = tl.load(W + n * (K // 8) + (offs // 8)).to(tl.uint32)
        q = ((packed >> ((offs % 8) * 4)) & 0xF).to(tl.float32)
        g = offs // GS
        sc = tl.load(S + n * (K // GS) + g).to(tl.float32)
        zp = tl.load(Z + n * (K // GS) + g).to(tl.float32)
        x = tl.load(X + offs).to(tl.float32)
        acc += tl.sum((q - zp) * sc * x)
    tl.store(Y + n, acc)


def ref(x, W, S, Z, K, N, GS):
    q = torch.stack([(W & 0xF), (W >> 4) & 0xF, (W >> 8) & 0xF, (W >> 12) & 0xF,
                     (W >> 16) & 0xF, (W >> 20) & 0xF, (W >> 24) & 0xF, (W >> 28) & 0xF], -1).flatten(-2)
    q = q[:, :K].float()
    w = (q - Z.repeat_interleave(GS, 1)).float() * S.repeat_interleave(GS, 1).float()
    return (w * x.float()).sum(-1)


def bench(fn, n=50):
    for _ in range(10):
        fn()
    torch.xpu.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t) / n * 1e3


def main():
    dev = torch.device("xpu:0")
    K, GS, BK = 5120, 32, 1024
    for N in (5120, 17408):
        torch.manual_seed(0)
        W = torch.randint(0, 2 ** 31, (N, K // 8), device=dev, dtype=torch.int32)
        S = (torch.rand(N, K // GS, device=dev) * 0.01 + 1e-3).to(torch.float16)
        Z = torch.randint(0, 16, (N, K // GS), device=dev).to(torch.float16)
        x = torch.randn(K, device=dev, dtype=torch.float16)
        y = torch.empty(N, device=dev, dtype=torch.float16)
        import vllm._xpu_ops  # register ops
        r = ref(x, W, S, Z, K, N, GS)
        # native w4a16
        f16 = lambda: torch.ops._xpu_C.int4_gemm_w4a16(x[None], W.t(), None, S, Z.to(torch.int8), GS, None)
        def tri():
            int4_gemv_kernel[(N,)](y, x, W, S, Z, K=K, GS=GS, BK=BK)
        tri()
        torch.xpu.synchronize()
        err = (y.float() - r).abs().max().item() / (r.abs().max().item() + 1e-9)
        t_tri = bench(tri)
        try:
            t_nat = bench(f16)
        except Exception as e:
            t_nat = float("nan"); print("native err", repr(e)[:80])
        print(f"K{K} N{N}: triton {t_tri:.3f}ms  native_w4a16 {t_nat:.3f}ms  "
              f"ratio {t_nat/t_tri:.2f}x  triton_err {err:.2e}")


if __name__ == "__main__":
    main()
