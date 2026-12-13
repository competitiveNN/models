"""Verify a converted Kintsugi checkpoint against the BF16 Qwen3.8-27B base.

Reports per-tensor cosine / relative error for the 400 escha-decoded projections and
exact-match checks for every tensor that the GGUF copies verbatim (norms, GDN small
tensors) plus the vision tower.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from safetensors import safe_open


def index_of(d):
    return json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]


def stats(conv_t: torch.Tensor, ref_t: torch.Tensor):
    a = conv_t.double().reshape(-1)
    b = ref_t.double().reshape(-1)
    dot = float(a @ b)
    na, nb = a.norm().item(), b.norm().item()
    cos = dot / (na * nb) if na and nb else float("nan")
    rel = float((a - b).norm() / nb) if nb else float("nan")
    return cos, rel, na / nb if nb else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="/home/fra/data/models/safetensors/Kintsugi-27B")
    ap.add_argument("--base", default="/home/fra/data/models/safetensors/Qwen3.8-27B")
    args = ap.parse_args()
    cmap, bmap = index_of(args.conv), index_of(args.base)
    kmap = {}
    p = os.path.join(args.conv, "escha_kmap.json")
    if os.path.exists(p):
        kmap = {k: v["K"] for k, v in json.load(open(p)).items()}

    results = []
    exact, missing, extra = [], [], []
    handles = {}
    for shard in sorted(set(cmap.values())):
        with safe_open(os.path.join(args.conv, shard), framework="pt") as f:
            keys = list(f.keys())
            for k in keys:
                handles[k] = (shard, None)
        for k in keys:
            if k not in bmap:
                extra.append(k)
    for k in cmap:
        if k not in bmap:
            continue
        with safe_open(os.path.join(args.conv, cmap[k]), framework="pt") as f:
            t = f.get_tensor(k)
        with safe_open(os.path.join(args.base, bmap[k]), framework="pt") as f:
            r = f.get_tensor(k)
        if t.dtype == torch.bfloat16:
            t = t.float()
        if r.dtype == torch.bfloat16:
            r = r.float()
        if t.shape != r.shape:
            missing.append((k, tuple(t.shape), tuple(r.shape)))
            continue
        cos, rel, rms = stats(t, r)
        results.append((k, cos, rel, rms))

    proj = [x for x in results if x[0] in kmap]
    other = [x for x in results if x[0] not in kmap]
    proj.sort(key=lambda x: x[1])
    print(f"projections compared: {len(proj)}  (escha-decoded)")
    for K in (2, 3):
        sel = [x for x in proj if kmap.get(x[0]) == K]
        if sel:
            print(f"  K={K}: n={len(sel)} cos min={min(x[1] for x in sel):.5f} "
                  f"median={sorted(x[1] for x in sel)[len(sel)//2]:.5f} "
                  f"max={max(x[1] for x in sel):.5f}  rel median="
                  f"{sorted(x[2] for x in sel)[len(sel)//2]:.4f}")
    print("worst 5:")
    for k, c, rel, rms in proj[:5]:
        print(f"   {k}: cos={c:.5f} rel={rel:.4f} rms_ratio={rms:.4f}")
    print(f"other tensors compared: {len(other)}")
    ex = [x for x in other if x[1] > 0.999999 and x[2] < 1e-6]
    print(f"  effectively exact (cos>0.999999, rel<1e-6): {len(ex)}/{len(other)}")
    bad = [x for x in other if not (x[1] > 0.999999 and x[2] < 1e-6)]
    for k, c, rel, rms in bad[:15]:
        print(f"   {k}: cos={c:.6f} rel={rel:.2e} rms_ratio={rms:.5f}")
    if missing:
        print("SHAPE MISMATCHES:", missing[:10])
    if extra:
        print("keys not in base:", extra[:10], f"({len(extra)} total)")


if __name__ == "__main__":
    main()