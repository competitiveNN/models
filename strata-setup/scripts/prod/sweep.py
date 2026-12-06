#!/usr/bin/env python3
"""Configuration sweep for the production Strata server.

For every variant it starts `deploy.sh` with the variant's environment
overrides, discards one warmup request, measures N repeats of a fixed
decode/prefill prompt pair and records the medians. Variants are run
sequentially (one server at a time) so the numbers are comparable.

Usage:
  sweep.py --runs 3 --out runs/prod/sweep.json [--variants variants.json]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

PROD = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(PROD))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from json_io import load_json  # noqa: E402
PROMPT = ("Explain how a transformer neural network works, covering self-attention, "
          "multi-head attention, positional encoding and the feed-forward layers, "
          "in about six sentences.")
MAX_TOKENS = 200

DEFAULT_VARIANTS = [
    {"name": "base", "env": {}},
    {"name": "headroom0-k26", "env": {"STRATA_SPLIT_HEADROOM": "0"}},
    {"name": "prefill-mmq1", "env": {"STRATA_PREFILL_MMQ": "1"}},
    {"name": "split-groups1", "env": {"STRATA_SPLIT_GROUPS": "1"}},
    {"name": "miss-ms54", "env": {"STRATA_SPLIT_MISS_MS": "54"}},
    {"name": "reserve768", "env": {"VRAM_RESERVE": "768"}},
]


def ask(url, timeout=900):
    payload = {"model": "swift", "messages": [{"role": "user", "content": PROMPT}],
               "max_tokens": MAX_TOKENS, "temperature": 0}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode())


def measure(url, runs):
    rows = []
    for _ in range(runs):
        try:
            t = ask(url)["timings"]
            rows.append({"prefill": t.get("prompt_per_second"),
                         "decode": t.get("predicted_per_second"),
                         "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n")})
        except Exception as e:  # noqa: BLE001
            rows.append({"error": str(e)})
    return rows


def med(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(statistics.median(vals), 2) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(REPO, "runs/prod/sweep.json"))
    ap.add_argument("--variants", default=None)
    ap.add_argument("--port", default="1235")
    args = ap.parse_args()

    variants = DEFAULT_VARIANTS
    if args.variants:
        loaded = load_json(args.variants)
        if not isinstance(loaded, list) or not all(isinstance(v, dict) for v in loaded):
            print(f"ERROR: variants file must be a list of objects: {args.variants}", file=sys.stderr)
            return 2
        variants = loaded
    results = []
    for v in variants:
        env = dict(os.environ)
        env.update({k: str(x) for k, x in (v.get("env") or {}).items()})
        env["PORT"] = args.port
        print(f"=== {v['name']} {v.get('env') or ''}", flush=True)
        subprocess.run([os.path.join(PROD, "deploy.sh"), "start"], env=env,
                       cwd=REPO, check=False, capture_output=True, text=True)
        try:
            try:
                ask(f"http://127.0.0.1:{args.port}/v1/chat/completions")
            except Exception:  # noqa: BLE001
                pass
            rows = measure(f"http://127.0.0.1:{args.port}/v1/chat/completions", args.runs)
        finally:
            subprocess.run([os.path.join(PROD, "deploy.sh"), "stop"], env=env,
                           cwd=REPO, check=False, capture_output=True, text=True)
        rec = {"name": v["name"], "env": v.get("env") or {},
               "decode_median": med(rows, "decode"), "prefill_median": med(rows, "prefill"),
               "rows": rows}
        results.append(rec)
        print(f"    decode={rec['decode_median']} prefill={rec['prefill_median']}", flush=True)
        time.sleep(2)

    best = max((r for r in results if r["decode_median"]), key=lambda r: r["decode_median"], default=None)
    report = {"variants": results, "winner": best["name"] if best else None,
              "winner_env": best["env"] if best else None}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps({"winner": report["winner"], "winner_env": report["winner_env"],
                      "table": [{k: r[k] for k in ("name", "decode_median", "prefill_median")} for r in results]},
                     indent=2))
    print(f"sweep -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())