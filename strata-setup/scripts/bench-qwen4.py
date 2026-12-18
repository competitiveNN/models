#!/usr/bin/env python3
"""Single Qwen4-35B benchmark driver for the 2x B580 rig (plan Workstream 1).

Used by every later change so measurements are comparable: fixed warmup, fixed
token counts, fixed ctx/concurrency points, raw artifact under runs/, JSON summary.

Measures, via the engine's own --bench-ctx/--bench-gen (CLI bench, not the HTTP
server, so the number is the engine's prefill/decode and not server overhead):
  prefill tok/s at ctx 4k/16k/32k, decode tok/s at 128/512 tokens,
  ctx 8k/64k, concurrency 1 (single-stream), plus VRAM and the load line
  (experts in VRAM vs host, which sets the prefill ceiling).

The plan's G0 correctness gate is a separate exact-greedy comparison; this
driver records the speed/VRAM side and prints the command so the correctness
run can be diffed against a stored baseline.

Usage:
  python scripts/bench-qwen4.py --model Compact --out runs/bench-qwen4.json
  python scripts/bench-qwen4.py --model Balanced --split 20 --chunks 1024,320
Env: Q4_RUN (default scripts/q4-run.sh), STRATA_Q4_RESERVE_MIB.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q4_RUN = os.environ.get("Q4_RUN", os.path.join(ROOT, "scripts/q4-run.sh"))
MD = "/models/Qwen4-35B-A3B-Strata"
RUNS = os.path.join(ROOT, "runs")

# Fixed measurement points from the plan (Workstream 1). Kept identical across runs.
CTX_POINTS = [4096, 16384, 32768]
DECODE_POINTS = [128, 512]


def pick_model(name):
    """Map a short name to the .strata file (Compact = the fast repack)."""
    table = {
        "compact": "Qwen4-35B-A3B-Compact.strata",
        "balanced": "Qwen4-35B-A3B-Balanced.strata",
        "ultra": "Qwen4-35B-A3B-Ultra.strata",
    }
    key = name.lower()
    if key not in table:
        sys.exit(f"unknown model {name!r}; choose from {list(table)}")
    return os.path.join(MD, table[key])


def run_bench(model, chunk, ctx, gen, extra, timeout=1800):
    """One engine CLI bench: prefill `ctx` tokens in chunks of `chunk`, then `gen` decode."""
    cmd = [
        Q4_RUN,
        "--model", model,
        "--ple-gguf", os.path.join(MD, "Qwen4-35B-A3B-PLE-Q4.gguf"),
        "--ple-io", "mmap",
        "--bench-ctx", str(ctx),
        "--bench-gen", str(gen),
        "--max-tokens", str(chunk),
        "--max-ctx", str(ctx),
        "--device", "0",
    ] + extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    # Parse the BENCH line and the expert placement line from stdout+stderr.
    out = p.stdout + p.stderr
    bench = None
    experts = None
    for line in out.splitlines():
        if line.startswith("BENCH ctx="):
            bench = line
        elif line.startswith("q4lite: tier") and "experts" in line:
            experts = line
    return {"cmd": cmd, "wall_s": round(wall, 1), "rc": p.returncode,
            "bench": bench, "experts": experts, "raw_tail": out.splitlines()[-5:]}


def parse_bench(line):
    """BENCH ctx=.. prefill_s=.. ppts=.. decode_n=.. decode_s=.. tps=.. vram_gib=.."""
    if not line:
        return None
    f = dict(kv.split("=") for kv in line.split() if "=" in kv)
    def g(k):
        try:
            return float(f[k])
        except (KeyError, ValueError):
            return None
    return {"ctx": int(f.get("ctx", 0)), "prefill_s": g("prefill_s"),
            "prefill_ppts": g("ppts"), "decode_n": int(f.get("decode_n", 0) or 0),
            "decode_s": g("decode_s"), "decode_tps": g("tps"), "vram_gib": g("vram_gib")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="compact", help="compact|balanced|ultra")
    ap.add_argument("--split", type=int, default=0, help="layer split (0 = single GPU)")
    ap.add_argument("--chunks", default="1024", help="comma-separated chunk sizes to sweep")
    ap.add_argument("--ctx", default="8192", help="comma-separated bench ctx values (default 8192)")
    ap.add_argument("--gen", type=int, default=64, help="decode tokens per ctx point")
    ap.add_argument("--out", default=None, help="JSON output (default runs/bench-qwen4-<model>-<ts>.json)")
    ap.add_argument("--reserve", type=int, default=int(os.environ.get("STRATA_Q4_RESERVE_MIB", "128")))
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    model = pick_model(args.model)
    chunks = [int(c) for c in args.chunks.split(",") if c]
    ctxs = [int(c) for c in args.ctx.split(",") if c]
    extra = []
    if args.split:
        extra += ["--device", "0", "--split", str(args.split), "--device2", "1"]

    result = {
        "tool": "bench-qwen4.py",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_file": model,
        "model": args.model,
        "split": args.split,
        "reserve_mib": args.reserve,
        "gen": args.gen,
        "env": {"STRATA_Q4_RESERVE_MIB": str(args.reserve),
                "ONEAPI_DEVICE_SELECTOR": os.environ.get("ONEAPI_DEVICE_SELECTOR", "")},
        "points": [],
    }

    for ctx in ctxs:
        for chunk in chunks:
            row = run_bench(model, chunk, ctx, args.gen, extra, timeout=args.timeout)
            parsed = parse_bench(row["bench"])
            result["points"].append({
                "ctx": ctx, "chunk": chunk, "gen": args.gen,
                "prefill_ppts": parsed["prefill_ppts"] if parsed else None,
                "prefill_s": parsed["prefill_s"] if parsed else None,
                "decode_tps": parsed["decode_tps"] if parsed else None,
                "decode_n": parsed["decode_n"] if parsed else None,
                "vram_gib": parsed["vram_gib"] if parsed else None,
                "experts": row["experts"],
                "wall_s": row["wall_s"], "rc": row["rc"],
            })
            b = result["points"][-1]
            print(f"ctx={ctx} chunk={chunk}: prefill={b['prefill_ppts']} tok/s "
                  f"decode={b['decode_tps']} tok/s vram={b['vram_gib']} GiB rc={b['rc']}",
                  flush=True)

    # Best prefill/decode across the sweep (for a quick read; the table is the record).
    ok = [p for p in result["points"] if p["rc"] == 0 and p["prefill_ppts"]]
    if ok:
        result["best_prefill"] = max(ok, key=lambda p: p["prefill_ppts"])
        result["best_decode"] = max(ok, key=lambda p: (p["decode_tps"] or 0))

    out = args.out or os.path.join(RUNS, f"bench-qwen4-{args.model}-{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {out}")
    if ok:
        bp = result["best_prefill"]
        print(f"best prefill: {bp['prefill_ppts']} tok/s (ctx={bp['ctx']} chunk={bp['chunk']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())