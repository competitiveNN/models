#!/usr/bin/env python3
"""Exact-greedy parity harness for Qwen4-35B across execution configs.

Runs the engine's --ids/--gen greedy loop in several configs on the same
prompt and compares the decoded token sequences token-for-token. This is the
G0/TP2/split20 numerical parity check the plan asks for.

The engine prints `ids: <tok> <tok> ...` for the greedy decode loop, so the
comparison is exact (no float tolerance).

Usage:
  python scripts/q4-parity.py --prompt "555 666 777 888 999 111 222 333" --gen 24
  python scripts/q4-parity.py --prompt "..." --gen 24 --configs single,split20,tp2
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

DEFAULT_PROMPT = "555 666 777 888 999 111 222 333"

# Each config -> extra CLI flags on top of the common args.
CONFIG_FLAGS = {
    "single": ["--device", "0"],
    "split20": ["--device", "0", "--split", "20", "--device2", "1"],
    "tp2": ["--device", "0", "--tp", "2", "--device2", "1"],
}


def model_path(name):
    table = {
        "compact": "Qwen4-35B-A3B-Compact.strata",
        "balanced": "Qwen4-35B-A3B-Balanced.strata",
        "ultra": "Qwen4-35B-A3B-Ultra.strata",
    }
    return os.path.join(MD, table[name.lower()])


def parse_ids(out):
    """Return the last `ids:` line as a list of ints, or None."""
    seq = None
    for line in out.splitlines():
        if line.startswith("ids:"):
            seq = [int(t) for t in line.split()[1:]]
    return seq


def run_config(cfg, model, prompt, gen, max_tokens, max_ctx, mtp, timeout):
    cmd = [
        Q4_RUN,
        "--model", model,
        "--ple-gguf", os.path.join(MD, "Qwen4-35B-A3B-PLE-Q4.gguf"),
        "--ple-io", "mmap",
        "--ids", prompt,
        "--gen", str(gen),
        "--max-tokens", str(max_tokens),
        "--max-ctx", str(max_ctx),
    ] + CONFIG_FLAGS[cfg]
    if mtp:
        cmd += ["--mtp", os.path.join(MD, "Qwen4-35B-A3B-MTP.strata")]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout + p.stderr, ""
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, (e.stdout or "") + (e.stderr or ""), "timeout"
    wall = round(time.time() - t0, 1)
    return {"cmd": cmd, "rc": rc, "wall_s": wall, "error": err,
            "ids": parse_ids(out), "tail": out.splitlines()[-5:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="compact")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--configs", default="single,split20,tp2")
    ap.add_argument("--mtp", action="store_true", help="also load the MTP drafter")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    bad = [c for c in configs if c not in CONFIG_FLAGS]
    if bad:
        sys.exit(f"unknown config(s): {bad}")

    model = model_path(args.model)
    prompt = args.prompt
    results = {}
    for cfg in configs:
        print(f"[{cfg}] running ...", flush=True)
        results[cfg] = run_config(cfg, model, prompt, args.gen, args.max_tokens,
                                  args.max_ctx, args.mtp, args.timeout)
        r = results[cfg]
        print(f"[{cfg}] rc={r['rc']} wall={r['wall_s']}s ids={r['ids']}", flush=True)

    ref_cfg = configs[0]
    ref = results[ref_cfg]["ids"]
    checks = {}
    all_pass = ref is not None
    for cfg in configs[1:]:
        ids = results[cfg]["ids"]
        ok = ref is not None and ids is not None and ids == ref
        # find first mismatch position for diagnostics
        diverge = None
        if ref is not None and ids is not None:
            for i, (a, b) in enumerate(zip(ref, ids)):
                if a != b:
                    diverge = i
                    break
            if diverge is None and len(ref) != len(ids):
                diverge = min(len(ref), len(ids))
        checks[cfg] = {"match": ok, "same_len": len(ids) == len(ref) if ids else False,
                       "diverge_at": diverge}
        all_pass = all_pass and ok

    result = {
        "tool": "q4-parity.py",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "prompt": prompt, "gen": args.gen,
        "mtp": args.mtp, "reference": ref_cfg,
        "pass": all_pass, "checks": checks,
        "runs": {c: {"rc": r["rc"], "wall_s": r["wall_s"], "error": r["error"],
                     "ids": r["ids"], "tail": r["tail"]}
                 for c, r in results.items()},
    }
    os.makedirs(RUNS, exist_ok=True)
    out = args.out or os.path.join(RUNS, f"q4-parity-{args.model}-{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    for cfg in configs[1:]:
        c = checks[cfg]
        print(f"PARITY {cfg} vs {ref_cfg}: {'PASS' if c['match'] else 'FAIL'}"
              + ("" if c["match"] else f" (diverge_at={c['diverge_at']})"))
    print(f"wrote {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
