"""Convert the Kintsugi-27B GGUF (Escha W2) into HF safetensors.

Writes a bfloat16 Qwen3.5 checkpoint (Qwen3_5ForConditionalGeneration) with the
decoded Kintsugi text weights, the Kintsugi MTP block and the vision tower taken
from the Qwen3.8-27B BF16 release (the GGUF carries no vision tensors).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from escha_codec import fold_effective, reconstruct_bare  # noqa: E402
from gguf_io import (ATT, LIN, MLP, P, GGUF, blocks, coded_perm, f32_to_bf16_bits,  # noqa: E402
                     q4_0_dequant, q8_0_dequant, unpermute, write_safetensors)

N_LAYERS = 64
F16, F32 = np.float16, np.float32


def norm_back(g: np.ndarray) -> np.ndarray:
    """GGUF norm = f32(w + 1) -> w."""
    return (np.asarray(g, dtype=F32) - F32(1.0)).astype(F32)


def plain_back(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=F32)


def _bf16_round(x32: np.ndarray) -> np.ndarray:
    u = x32.astype(F32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(F32)


def alog_back(a: np.ndarray) -> np.ndarray:
    """GGUF ssm_a = -exp(f32(A_log)) -> A_log (BF16 source, searched)."""
    a = np.asarray(a, dtype=F32)
    c0 = _bf16_round(np.log(-a.astype(np.float64)).astype(F32))
    out = np.empty_like(a)
    for i in range(a.size):
        base = int(c0[i].view(np.uint32)) >> 16
        cands = np.array([(base + d) << 16 for d in range(-8, 9)], dtype=np.uint32).view(F32)
        hit = np.nonzero((-np.exp(cands)).astype(F32).view(np.uint32) == a[i].view(np.uint32))[0]
        out[i] = cands[hit[0]] if hit.size else c0[i]
    return out


class Converter:
    def __init__(self, gguf_path: str, base_dir: str | None, with_vision: bool):
        self.g = GGUF(gguf_path)
        self.base_dir = base_dir
        self.with_vision = with_vision
        self.kmap: dict[str, tuple[int, int, int]] = {}
        self.nonzero_bias = []

    # -- coded projections ---------------------------------------------------
    def coded(self, il: int, hf: str, name: str, vax: str | None):
        g = self.g
        code = np.asarray(g.get(name + ".escha_code"))
        tk, tn, wpt = code.shape
        K, ic, oc = wpt // 16, tk * 16, tn * 16
        assert K in (2, 3), (name, code.shape)
        perm = coded_perm(vax, ic, oc)
        rin = np.asarray(g.get(name + ".escha_rin"))
        rout = np.asarray(g.get(name + ".escha_rout"))
        if perm is not None:
            axis, tile_idx, chan_idx = perm
            code = unpermute(code, tile_idx, 1 if axis == "out" else 0)
            if axis == "out":
                rout = unpermute(rout, chan_idx, 0)
            else:
                rin = unpermute(rin, chan_idx, 0)
        bias = np.asarray(g.get(name + ".bias"))
        if np.any(bias != 0):
            self.nonzero_bias.append(name)
        base = f"{P}layers.{il}.{hf}.weight"
        self.kmap[base] = (K, ic, oc)

        def produce():
            bare = reconstruct_bare(code, ic, oc, K)
            w = fold_effective(bare, rin, rout)  # (out, in)
            return f32_to_bf16_bits(w)

        # Return decoded weight + raw Escha W2 tensors for native XPU path
        items = [
            (base, produce, (oc, ic)),
            (base + ".escha_code", lambda c=code: np.ascontiguousarray(c.view(np.uint16)), code.shape),
            (base + ".escha_rin", lambda r=rin: np.ascontiguousarray(r), rin.shape),
            (base + ".escha_rout", lambda r=rout: np.ascontiguousarray(r), rout.shape),
        ]
        if np.any(bias != 0):
            items.append((base + ".bias", lambda b=bias: np.ascontiguousarray(b), bias.shape))
        return items

    def layer(self, il: int):
        g = self.g
        B, L = f"blk.{il}.", f"{P}layers.{il}."
        items = [
            (L + "input_layernorm.weight", lambda: f32_to_bf16_bits(norm_back(g.get(B + "attn_norm.weight"))), (5120,)),
            (L + "post_attention_layernorm.weight",
             lambda: f32_to_bf16_bits(norm_back(g.get(B + "post_attention_norm.weight"))), (5120,)),
        ]
        if g.has(B + "ssm_a"):
            h1 = blocks(48, 1)
            cidx = blocks(10240, 128, 4096)
            items += [
                (L + "linear_attn.A_log",
                 lambda: f32_to_bf16_bits(unpermute(alog_back(g.get(B + "ssm_a")), h1, 0)), (48,)),
                (L + "linear_attn.dt_bias",
                 lambda: f32_to_bf16_bits(unpermute(plain_back(g.get(B + "ssm_dt.bias")), h1, 0)), (48,)),
                (L + "linear_attn.conv1d.weight",
                 lambda: f32_to_bf16_bits(unpermute(plain_back(g.get(B + "ssm_conv1d.weight")), cidx, 0)
                                          .reshape(10240, 1, 4)), (10240, 1, 4)),
                (L + "linear_attn.norm.weight",
                 lambda: f32_to_bf16_bits(plain_back(g.get(B + "ssm_norm.weight"))), (128,)),
                (L + "linear_attn.in_proj_a.weight",
                 lambda: f32_to_bf16_bits(unpermute(np.asarray(g.get(B + "ssm_alpha.weight")), h1, 0)), (48, 5120)),
                (L + "linear_attn.in_proj_b.weight",
                 lambda: f32_to_bf16_bits(unpermute(np.asarray(g.get(B + "ssm_beta.weight")), h1, 0)), (48, 5120)),
            ]
            for hf, (name, vax) in LIN.items():
                n, prod, shape = self.coded(il, hf, B + name, vax)
                items.append((n, prod, shape))
        else:
            items += [
                (L + "self_attn.q_norm.weight",
                 lambda: f32_to_bf16_bits(norm_back(g.get(B + "attn_q_norm.weight"))), (256,)),
                (L + "self_attn.k_norm.weight",
                 lambda: f32_to_bf16_bits(norm_back(g.get(B + "attn_k_norm.weight"))), (256,)),
            ]
            for hf, name in ATT.items():
                items.extend(self.coded(il, hf, B + name, None))
        for hf, name in MLP.items():
            items.extend(self.coded(il, hf, B + name, None))
        return items

    def q8(self, gname: str, base: str):
        g = self.g
        raw = g.blocks(gname)
        rows, nb = raw.shape[0], raw.shape[1]

        def produce():
            w = q8_0_dequant(raw)
            return f32_to_bf16_bits(w)

        return base + ".weight", produce, (rows, nb * 32)

    def mtp(self):
        g = self.g
        norms = {"nextn.shared_head_norm": ("norm", (5120,)),
                 "nextn.enorm": ("pre_fc_norm_embedding", (5120,)),
                 "nextn.hnorm": ("pre_fc_norm_hidden", (5120,)),
                 "attn_norm": ("layers.0.input_layernorm", (5120,)),
                 "post_attention_norm": ("layers.0.post_attention_layernorm", (5120,)),
                 "attn_q_norm": ("layers.0.self_attn.q_norm", (256,)),
                 "attn_k_norm": ("layers.0.self_attn.k_norm", (256,))}
        items = []
        for gn, (hn, shape) in norms.items():
            items.append((f"mtp.{hn}.weight",
                          lambda gn=gn: f32_to_bf16_bits(norm_back(g.get(f"blk.64.{gn}.weight"))), shape))
        mats = {"nextn.eh_proj": "fc", **{gg: "layers.0." + h for h, gg in list(ATT.items()) + list(MLP.items())}}
        for gn, hn in mats.items():
            raw = g.blocks(f"blk.64.{gn}.weight")

            def produce(raw=raw):
                return f32_to_bf16_bits(q4_0_dequant(raw))

            items.append((f"mtp.{hn}.weight", produce, (raw.shape[0], raw.shape[1] * 32)))
        return items

    def vision(self):
        from safetensors import safe_open
        import torch
        base_index = json.load(open(os.path.join(self.base_dir, "model.safetensors.index.json")))["weight_map"]
        shapes = {}
        for sh in sorted({base_index[k] for k in base_index if k.startswith("model.visual")}):
            path = os.path.join(self.base_dir, sh)
            with safe_open(path, framework="pt") as f:
                for k in f.keys():
                    if k.startswith("model.visual"):
                        shapes[(path, k)] = tuple(f.get_slice(k).get_shape())
        items = []
        for (path, k), shape in shapes.items():
            def produce(path=path, k=k):
                with safe_open(path, framework="pt") as f:
                    t = f.get_tensor(k)
                    return np.ascontiguousarray(t.view(torch.uint16).numpy())
            items.append((k, produce, shape))
        return items


def build(args):
    conv = Converter(args.gguf, args.base, not args.no_vision)
    items = []
    items.append(conv.q8("token_embd.weight", P + "embed_tokens"))
    for il in range(N_LAYERS):
        items += conv.layer(il)
    items.append((P + "norm.weight",
                  lambda: f32_to_bf16_bits(norm_back(conv.g.get("output_norm.weight"))), (5120,)))
    items.append(conv.q8("output.weight", "lm_head"))
    items += conv.mtp()
    if not args.no_vision:
        items += conv.vision()
    return conv, items


def write_shards(items, out_dir, shard_bytes, dtype="BF16"):
    os.makedirs(out_dir, exist_ok=True)
    shards, cur, cur_bytes = [], [], 0
    for it in items:
        nbytes = int(np.prod(it[2])) * 2
        if cur and cur_bytes + nbytes > shard_bytes:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(it)
        cur_bytes += nbytes
    if cur:
        shards.append(cur)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        path = os.path.join(out_dir, fname)
        t0 = time.time()
        n = write_safetensors(path, [(nm, dtype, sh, pr) for nm, pr, sh in shard], {"format": "pt"})
        total += n
        for nm, _, _ in shard:
            weight_map[nm] = fname
        print(f"  {fname}: {len(shard)} tensors, {n / 2**30:.2f} GiB ({time.time() - t0:.0f} s)", flush=True)
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/home/fra/data/models/gguf/Kintsugi-27B/Kintsugi-27B-12G.gguf")
    ap.add_argument("--base", default="/home/fra/data/models/safetensors/Qwen3.8-27B")
    ap.add_argument("--out", default="/home/fra/data/models/safetensors/Kintsugi-27B")
    ap.add_argument("--shard-gib", type=float, default=4.0)
    ap.add_argument("--no-vision", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    conv, items = build(args)
    print(f"{len(items)} tensors, K map {len(conv.kmap)} projections", flush=True)
    if conv.nonzero_bias:
        print("WARNING: non-zero biases:", conv.nonzero_bias[:10])
    total = write_shards(items, args.out, int(args.shard_gib * 2**30))
    print(f"wrote {total / 2**30:.2f} GiB to {args.out} in {time.time() - t0:.0f} s", flush=True)

    cfg = json.load(open(os.path.join(args.base, "config.json"), encoding="utf-8"))
    cfg["_name_or_path"] = "Kintsugi-27B"
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    for fn in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        src = os.path.join(args.base, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, fn))
    kmap = {k: {"K": v[0], "in_features": v[1], "out_features": v[2]} for k, v in conv.kmap.items()}
    with open(os.path.join(args.out, "escha_kmap.json"), "w", encoding="utf-8") as f:
        json.dump(kmap, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
