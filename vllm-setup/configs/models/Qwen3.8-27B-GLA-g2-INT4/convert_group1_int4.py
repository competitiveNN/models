"""group_1 int8 -> pack-quantized int4 (gs32 asymmetric) to save ~0.85 GiB/GPU (TP2),
enabling zero CPU offload. Mirrors group_0's format (packed weight + packed zp)."""
import json, re
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

SRC = Path("/models/safetensors/Qwen3.8-27B-GLA-g2-INT4")
DST = Path("/models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU")
GS = 32

def unpack_int8(packed):
    u = packed.to(torch.int64) & 0xFFFFFFFF
    return (torch.stack([(u >> s) & 0xFF for s in (0, 8, 16, 24)], -1).flatten(-2)) - 128

def quant_int4(w, out_f, in_f):
    wz = w.view(out_f, in_f // GS, GS)
    amin, amax = wz.amin(-1), wz.amax(-1)
    s = ((amax - amin) / 15).clamp_min(1e-8)
    zp = (-amin / s).round().clamp(0, 15).to(torch.int32)
    q = ((wz / s[..., None]).round() + zp[..., None]).clamp(0, 15).to(torch.int32)
    wq = pack_to_int32((q - 8).reshape(out_f, in_f).to(torch.int8), 4, packed_dim=1)
    zq = pack_to_int32((zp - 8).to(torch.int8), 4, packed_dim=0)
    return (wq.contiguous(), s.to(torch.bfloat16).contiguous(), zq.contiguous(),
            torch.tensor([out_f, in_f], dtype=torch.int64))

def main():
    cfg = json.loads((DST / "config.json").read_text())
    wm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    g1 = cfg["quantization_config"]["config_groups"]["group_1"]
    pats = [re.compile(p.removeprefix("re:")) for p in g1["targets"]]
    bases = sorted({k.rsplit(".", 1)[0] for k in wm if k.endswith(".weight_packed")
                    and any(p.fullmatch(k.rsplit(".", 1)[0]) for p in pats)})
    aux = {}
    for b in bases:
        with safe_open(SRC / wm[b + ".weight_scale"], framework="pt", device="cpu") as f:
            sc = f.get_tensor(b + ".weight_scale")
        with safe_open(SRC / wm[b + ".weight_shape"], framework="pt", device="cpu") as f:
            sh = f.get_tensor(b + ".weight_shape")
        aux[b] = (sc, sh)
    touched = {wm[b + ".weight_packed"] for b in bases}
    for shard in sorted(p.name for p in SRC.glob("*.safetensors")):
        q = DST / shard
        if shard not in touched:
            if not q.exists(): q.symlink_to(SRC / shard)
            continue
        if q.is_symlink(): q.unlink()
        print("converting", shard, flush=True)
        t = load_file(SRC / shard, device="cpu")
        for b in bases:
            for suf in (".weight_scale", ".weight_shape"):
                if wm.get(b + suf) == shard: t.pop(b + suf, None)
        for b in sorted(x for x in bases if wm[x + ".weight_packed"] == shard):
            packed = t.pop(b + ".weight_packed")
            sc, sh = aux[b]
            out_f, in_f = (int(x) for x in sh.tolist())
            w = unpack_int8(packed).float() * sc.float().repeat_interleave(128, 1)
            wq, ws, zq, shq = quant_int4(w, out_f, in_f)
            t[b + ".weight_packed"] = wq
            t[b + ".weight_scale"] = ws
            t[b + ".weight_zero_point"] = zq
            t[b + ".weight_shape"] = shq
        save_file(t, q, metadata={"format": "pt"})
        del t
    idx = {"weight_map": dict(wm)}
    for b in bases:
        idx["weight_map"][b + ".weight_zero_point"] = wm[b + ".weight_packed"]
    (DST / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    g0 = cfg["quantization_config"]["config_groups"]["group_0"]
    g1["format"] = "pack-quantized"
    g1["weights"] = json.loads(json.dumps(g0["weights"]))
    (DST / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"converted {len(bases)} group_1 tensors to int4")

if __name__ == "__main__":
    main()
