#!/usr/bin/env python3
"""Convert the GLA-g2 INT8 compressed-tensors group to per-channel FP8 W8A16.

The checkpoint group is compressed-tensors uint8b128 (zero point 128).
The B580 vLLM stack has no INT8 W8A16 kernel.  XPU does have fp8_gemm_w8a16,
which keeps the same one-byte weight residency.  Only config group_1 is touched;
the INT4 group stays byte-identical.
"""
import json
import os
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = Path(os.environ.get("GLA_SRC", "/models/safetensors/Qwen3.8-27B-GLA-g2-INT4"))
DST = Path(os.environ.get("GLA_DST", "/models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU"))
FP8_MAX = 448.0


def unpack_int8(packed: torch.Tensor) -> torch.Tensor:
    """[N, K/4] int32 -> [N, K] uint8b128 values (zero point 128), as int16."""
    u = packed.to(torch.int64) & 0xFFFFFFFF
    vals = torch.stack([(u >> s) & 0xFF for s in (0, 8, 16, 24)], dim=-1).flatten(-2)
    return vals - 128


def convert(base: str, tensors: dict, aux: dict) -> None:
    packed = tensors.pop(base + ".weight_packed")
    scale = aux[base][0]
    shape = aux[base][1]
    w = unpack_int8(packed).to(torch.float32)
    if shape is not None:
        out_f, in_f = (int(x) for x in shape.tolist())
    else:
        out_f, in_f = w.shape
    if w.shape != (out_f, in_f):
        raise RuntimeError(f"{base}: unpacked {tuple(w.shape)} != {(out_f, in_f)}")
    w *= scale.float().repeat_interleave(128, dim=1)
    amax = w.abs().amax(dim=1).clamp_min(1e-8)
    s = (amax / FP8_MAX).contiguous()
    q = (w / s[:, None]).to(torch.float8_e4m3fn)
    s = s.unsqueeze(1).contiguous()  # vLLM per-channel scale parameter is [out, 1]
    tensors[base + ".weight"] = q
    tensors[base + ".weight_scale"] = s


def verify() -> int:
    """Recompute both dequantizations and assert FP8 error bounds.

    Compares the original int8 (uint8b128) dequant against the converted FP8
    dequant for every group_1 tensor and fails if accuracy degrades.
    """
    cfg = json.loads((DST / "config.json").read_text())
    idx = json.loads((SRC / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    wmd = json.loads((DST / "model.safetensors.index.json").read_text())["weight_map"]
    pats = [re.compile(p.removeprefix("re:")) for p in cfg["quantization_config"]
            ["config_groups"]["group_1"]["targets"]]
    bases = sorted({k.rsplit(".", 1)[0] for k in wm if k.endswith(".weight_packed")
                    and any(p.fullmatch(k.rsplit(".", 1)[0]) for p in pats)})
    worst_cos, worst_rel, n = 1.0, 0.0, 0
    for base in bases:
        with safe_open(SRC / wm[base + ".weight_packed"], framework="pt", device="cpu") as f:
            packed = f.get_tensor(base + ".weight_packed")
        with safe_open(SRC / wm[base + ".weight_scale"], framework="pt", device="cpu") as f:
            s_old = f.get_tensor(base + ".weight_scale").float()
        with safe_open(DST / wmd[base + ".weight"], framework="pt", device="cpu") as f:
            w_new = f.get_tensor(base + ".weight")
        with safe_open(DST / wmd[base + ".weight_scale"], framework="pt", device="cpu") as f:
            s_new = f.get_tensor(base + ".weight_scale").float()
        shape = None
        if base + ".weight_shape" in wm:
            with safe_open(SRC / wm[base + ".weight_shape"], framework="pt", device="cpu") as f:
                shape = f.get_tensor(base + ".weight_shape")
        ref = unpack_int8(packed).float() * s_old.repeat_interleave(128, dim=1)
        got = w_new.float() * s_new
        if shape is not None:
            out_f, in_f = (int(x) for x in shape.tolist())
            ref, got = ref[:out_f, :in_f], got[:out_f, :in_f]
        cos = torch.nn.functional.cosine_similarity(
            ref.flatten(), got.flatten(), dim=0).item()
        rel = ((got - ref).abs() / (ref.abs() + 1e-6)).median().item()
        worst_cos, worst_rel = min(worst_cos, cos), max(worst_rel, rel)
        n += 1
        if cos < 0.999 or rel > 0.05:
            print(f"FAIL {base}: cos={cos:.6f} median_rel={rel:.4f}")
            return 1
    print(f"PASS verify: {n} tensors, worst cos={worst_cos:.6f}, "
          f"worst median rel={worst_rel:.4f} (bounds cos>=0.999, rel<=0.05)")
    return 0


def main():
    import sys
    if "--verify" in sys.argv:
        raise SystemExit(verify())
    cfg = json.loads((SRC / "config.json").read_text())
    idx = json.loads((SRC / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    g1 = cfg["quantization_config"]["config_groups"]["group_1"]
    pats = [re.compile(p.removeprefix("re:")) for p in g1["targets"]]
    group1 = {k.rsplit(".", 1)[0] for k in wm if k.endswith(".weight_packed")
              and any(p.fullmatch(k.rsplit(".", 1)[0]) for p in pats)}
    if not group1:
        raise RuntimeError("no group_1 weight_packed tensors matched")

    # Auxiliary tensors live in different shards than weight_packed.
    aux = {}
    for base in group1:
        out = []
        for suffix in (".weight_scale", ".weight_shape"):
            name = base + suffix
            if name not in wm:
                out.append(None)
                continue
            with safe_open(SRC / wm[name], framework="pt", device="cpu") as f:
                out.append(f.get_tensor(name))
        aux[base] = out

    touched = {wm[b + s] for b in group1
               for s in (".weight_packed", ".weight_scale", ".weight_shape") if b + s in wm}
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    src_shards = sorted(p.name for p in SRC.glob("*.safetensors"))
    for p in SRC.iterdir():
        if p.name == "config.json" or p.name in src_shards:
            continue
        (DST / p.name).symlink_to(p)

    for shard in src_shards:
        q = DST / shard
        if shard not in touched:
            q.symlink_to(SRC / shard)
            continue
        print(f"converting {shard}", flush=True)
        t = load_file(SRC / shard, device="cpu")
        # Remove the old scale/shape entries BEFORE convert() writes the replacement scale.
        for base in group1:
            for suffix in (".weight_scale", ".weight_shape"):
                if wm.get(base + suffix) == shard:
                    t.pop(base + suffix, None)
        for base in sorted(b for b in group1 if wm[b + ".weight_packed"] == shard):
            convert(base, t, aux)
        save_file(t, q, metadata={"format": "pt"})
        del t
        print(f"wrote {q} ({q.stat().st_size / 2**30:.2f} GiB)", flush=True)

    qc = cfg["quantization_config"]
    group1_cfg = qc["config_groups"]["group_1"]
    group1_cfg["format"] = "float-quantized"
    group1_cfg["weights"] = {
        "actorder": None,
        "block_structure": None,
        "dynamic": False,
        "group_size": None,
        "num_bits": 8,
        "observer": "memoryless_minmax",
        "observer_kwargs": {},
        "scale_dtype": None,
        "strategy": "channel",
        "symmetric": True,
        "type": "float",
        "zp_dtype": None,
    }
    (DST / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"converted {len(group1)} tensors", flush=True)


if __name__ == "__main__":
    main()
