"""Quantize a BF16 safetensors checkpoint to compressed-tensors pack-quantized int4 (gs32, asymmetric).

Mirrors the format used by the working Qwen3.8-27B AWQ/GLA checkpoints on this box:
weight_packed (I32, out x in/8), weight_scale (BF16, out x in/32), weight_zero_point
(I32, out/8 x in/32), weight_shape (I64 [out, in]).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import torch
from safetensors.torch import load_file, save_file

GS = 32


def pack_to_int32(value: torch.Tensor, num_bits: int, packed_dim: int) -> torch.Tensor:
    """Same layout as compressed_tensors.compressors.pack_quantized.helpers.pack_to_int32."""
    if value.dtype is not torch.int8:
        raise ValueError("value must be int8")
    pack_factor = 32 // num_bits
    bit_shifts = num_bits * torch.arange(pack_factor, dtype=torch.int32)
    if packed_dim == 1:
        rows, cols = value.shape
        padded = cols + (-cols % pack_factor)
        if padded != cols:
            value = torch.cat([value, torch.zeros(rows, padded - cols, dtype=torch.int8)], dim=1)
        reshaped = value.reshape(rows, padded // pack_factor, pack_factor).to(torch.int32)
        return (reshaped << bit_shifts).sum(dim=2, dtype=torch.int32)
    rows, cols = value.shape
    padded = rows + (-rows % pack_factor)
    if padded != rows:
        value = torch.cat([value, torch.zeros(padded - rows, cols, dtype=torch.int8)], dim=0)
    reshaped = value.reshape(padded // pack_factor, pack_factor, cols).to(torch.int32)
    packed = (reshaped << bit_shifts.view(1, -1, 1)).sum(dim=1, dtype=torch.int32)
    return packed


def unpack_from_int32(value: torch.Tensor, num_bits: int, shape, packed_dim: int) -> torch.Tensor:
    """Reference unpack (mirrors compressed_tensors)."""
    mask = (1 << num_bits) - 1
    pack_factor = 32 // num_bits
    if packed_dim == 1:
        out = torch.zeros((value.shape[0], value.shape[1] * pack_factor), dtype=torch.int32)
        for i in range(pack_factor):
            out[:, i::pack_factor] = (value >> (num_bits * i)) & mask
        out = out[:, :shape[1]]
    else:
        out = torch.zeros((value.shape[0] * pack_factor, value.shape[1]), dtype=torch.int32)
        for i in range(pack_factor):
            out[i::pack_factor, :] = (value >> (num_bits * i)) & mask
        out = out[:shape[0], :]
    return (out - (1 << num_bits) // 2).to(torch.int8)


def quant_int4(w: torch.Tensor, out_f: int, in_f: int):
    """Asymmetric int4, group 32 along the input dim. Stores the unsigned codes
    (0..15); vLLM's unpack/zero-point offsets cancel in (q - zp) * scale."""
    wz = w.float().view(out_f, in_f // GS, GS)
    amin, amax = wz.amin(-1), wz.amax(-1)
    s = ((amax - amin) / 15).clamp_min(1e-8)
    zp = (-amin / s).round().clamp(0, 15).to(torch.int32)
    q = ((wz / s[..., None]).round() + zp[..., None]).clamp(0, 15).to(torch.int32)
    wq = pack_to_int32(q.reshape(out_f, in_f).to(torch.int8), 4, packed_dim=1)
    zq = pack_to_int32(zp.to(torch.int8), 4, packed_dim=0)
    return wq.contiguous(), s.to(torch.bfloat16).contiguous(), zq.contiguous(), \
        torch.tensor([out_f, in_f], dtype=torch.int64)


def dequant_int4(packed, scale, zp, shape):
    """(q - zp) * scale, with q/zp from vLLM's own unpack (signed); the sign offset cancels."""
    out_f, in_f = int(shape[0]), int(shape[1])
    q = unpack_from_int32(packed, 4, (out_f, in_f), packed_dim=1).float()
    z = unpack_from_int32(zp, 4, (out_f, in_f // GS), packed_dim=0).float()
    s = scale.float()
    return (q - z.repeat_interleave(GS, dim=1)) * s.repeat_interleave(GS, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/fra/data/models/safetensors/Kintsugi-27B")
    ap.add_argument("--dst", default="/home/fra/data/models/safetensors/Kintsugi-27B-INT4")
    ap.add_argument("--config", default="/home/fra/data/models/safetensors/Qwen3.8-27B-AWQ-INT4/config.json")
    ap.add_argument("--group", default="group_0")
    ap.add_argument("--verify", type=int, default=0, help="check N tensors against src")
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    wm = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    targets = {k.rsplit(".", 1)[0] for k in wm if k.endswith(".weight") and not k.endswith((".weight_packed",))
               and k.startswith("model.language_model.layers.")
               and any(k.endswith(s) for s in (".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight",
                                               ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
                                               ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
                                               ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
                                               ".linear_attn.out_proj.weight"))}
    print(f"{len(targets)} projections to quantize", flush=True)
    new_map = {}
    for shard in sorted({wm[b + ".weight"] for b in targets}):
        pass
    shards = sorted({v for k, v in wm.items()})
    for shard in shards:
        t0 = time.time()
        t = load_file(os.path.join(args.src, shard), device="cpu")
        for b in sorted(targets):
            if wm.get(b + ".weight") != shard:
                continue
            w = t.pop(b + ".weight")
            out_f, in_f = w.shape
            wq, ws, zq, sh = quant_int4(w, out_f, in_f)
            t[b + ".weight_packed"] = wq
            t[b + ".weight_scale"] = ws
            t[b + ".weight_zero_point"] = zq
            t[b + ".weight_shape"] = sh
            new_map[b + ".weight_packed"] = shard
            new_map[b + ".weight_scale"] = shard
            new_map[b + ".weight_zero_point"] = shard
            new_map[b + ".weight_shape"] = shard
            if args.verify and len(new_map) % 400 < 4:
                d = dequant_int4(wq, ws, zq, sh)
                rel = (d - w.float()).norm() / w.float().norm()
                print(f"  verify {b}: rel={rel:.4f}", flush=True)
        out = os.path.join(args.dst, shard)
        save_file(t, out, metadata={"format": "pt"})
        for k in t:
            new_map[k] = shard
        del t
        print(f"  {shard}: {time.time() - t0:.0f} s", flush=True)
    total = sum(os.path.getsize(os.path.join(args.dst, s)) for s in shards)
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": new_map}, f, indent=2)
    for fn in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        src = os.path.join(args.src, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.dst, fn))
    cfg = json.load(open(os.path.join(args.src, "config.json"), encoding="utf-8"))
    tpl = json.load(open(args.config, encoding="utf-8"))["quantization_config"]
    ignore = sorted({k.rsplit(".", 1)[0] for k in new_map
                     if k.endswith(".weight") and not k.endswith(".weight_packed")})
    vis = sorted({k for k in ignore if k.startswith("model.visual.")})
    txt = sorted({k for k in ignore if k not in vis})
    cfg["_name_or_path"] = os.path.basename(args.dst)
    cfg["quantization_config"] = {
        "config_groups": {k: v for k, v in tpl["config_groups"].items()},
        "format": tpl.get("format", "pack-quantized"),
        "global_compression_ratio": None,
        "ignore": txt + ["re:.*mtp.*"] + vis,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": tpl.get("version", "0.18.0"),
    }
    json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w", encoding="utf-8"), indent=2)
    print(f"wrote {args.dst}: {total / 2**30:.2f} GiB, ignore list {len(ignore)} entries")


if __name__ == "__main__":
    main()
