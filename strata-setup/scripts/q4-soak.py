#!/usr/bin/env python3
"""Long-run stability soak for the Qwen4-35B q4lite engine on the 2x B580 rig.

Runs repeated prefill+decode bench iterations for a target wall duration and
checks for device loss, crashes, throughput drift and VRAM growth. This is the
G3 stability gate ("10-minute soak with no device loss").

Usage:
  python scripts/q4-soak.py --seconds 600 --out runs/soak10min.json
  python scripts/q4-soak.py --seconds 600 --split 20 --gen 512 --ctx 8192
Env: Q4_RUN (default scripts/q4-run.sh).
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

FAIL_PATTERNS = ("error", "failed", "device lost", "lost device", "abort",
                 "segfault", "exception", "out of memory", "zebus")


def model_path(name):
    table = {
        "compact": "Qwen4-35B-A3B-Compact.strata",
        "balanced": "Qwen4-35B-A3B-Balanced.strata",
        "ultra": "Qwen4-35B-A3B-Ultra.strata",
    }
    return os.path.join(MD, table[name.lower()])


def parse_bench(line):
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
            "decode_s": g("decode_s"), "decode_tps": g("tps"),
            "vram_gib": g("vram_gib")}


def run_once(model, ctx, gen, chunk, split, max_ctx, timeout):
    cmd = [
        Q4_RUN, "--model", model,
        "--ple-gguf", os.path.join(MD, "Qwen4-35B-A3B-PLE-Q4.gguf"),
        "--ple-io", "mmap",
        "--bench-ctx", str(ctx), "--bench-gen", str(gen),
        "--max-tokens", str(chunk), "--max-ctx", str(max_ctx),
        "--device", "0",
    ]
    if split:
        cmd += ["--split", str(split), "--device2", "1"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "")
        rc = 124
    wall = time.time() - t0
    bench = None
    for line in out.splitlines():
        if line.startswith("BENCH ctx="):
            bench = line
    low = out.lower()
    bad = [pat for pat in FAIL_PATTERNS if pat in low]
    return {"rc": rc, "wall_s": round(wall, 2), "bench": bench,
            "parsed": parse_bench(bench), "bad": bad,
            "tail": out.splitlines()[-3:]}


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"min": min(vals), "max": max(vals),
            "mean": round(sum(vals) / len(vals), 2),
            "spread_pct": round(100.0 * (max(vals) - min(vals)) / max(1e-9, (sum(vals) / len(vals))), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="compact")
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--iter-timeout", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model = model_path(args.model)

    t_start = time.time()
    iters = []
    failures = 0
    i = 0
    while True:
        now = time.time()
        if i > 0 and now - t_start >= args.seconds:
            break
        i += 1
        r = run_once(model, args.ctx, args.gen, args.chunk, args.split,
                     args.max_ctx, args.iter_timeout)
        r["iter"] = i
        r["elapsed_s"] = round(time.time() - t_start, 1)
        p = r["parsed"]
        if r["rc"] != 0 or p is None or r["bad"]:
            failures += 1
        iters.append(r)
        tag = f"iter={i} t={r['elapsed_s']}s rc={r['rc']} wall={r['wall_s']}s"
        if p:
            tag += f" ppts={p['prefill_ppts']} tps={p['decode_tps']} vram={p['vram_gib']}"
        if r["bad"]:
            tag += f" bad={r['bad']}"
        print(tag, flush=True)
        if failures >= 3:
            print("SOAK_ABORT: 3 failures", flush=True)
            break

    elapsed = round(time.time() - t_start, 1)
    ppts = stats([r["parsed"]["prefill_ppts"] for r in iters if r["parsed"]])
    tps = stats([r["parsed"]["decode_tps"] for r in iters if r["parsed"]])
    vram = stats([r["parsed"]["vram_gib"] for r in iters if r["parsed"]])
    stable = failures == 0 and elapsed >= args.seconds * 0.95
    result = {
        "tool": "q4-soak.py",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "target_seconds": args.seconds,
        "elapsed_s": elapsed, "iterations": len(iters),
        "failures": failures, "stable": stable,
        "split": args.split, "ctx": args.ctx, "gen": args.gen,
        "chunk": args.chunk, "max_ctx": args.max_ctx,
        "prefill_ppts": ppts, "decode_tps": tps, "vram_gib": vram,
        "iter_results": [{"iter": r["iter"], "elapsed_s": r["elapsed_s"],
                          "rc": r["rc"], "wall_s": r["wall_s"],
                          "bad": r["bad"],
                          "parsed": r["parsed"]} for r in iters],
    }
    os.makedirs(RUNS, exist_ok=True)
    out = args.out or os.path.join(RUNS, f"soak{args.seconds}-{args.model}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"SOAK {'PASS' if stable else 'FAIL'} elapsed={elapsed}s iters={len(iters)} "
          f"failures={failures} ppts={ppts and ppts['mean']} tps={tps and tps['mean']} "
          f"vram={vram and vram['mean']}", flush=True)
    print(f"wrote {out}")
    return 0 if stable else 1


if __name__ == "__main__":
    sys.exit(main())
