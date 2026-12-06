#!/usr/bin/env python3
"""Production benchmark client for the Strata OpenAI-compatible endpoint.

Measures per-request prefill/decode from the server's own `timings` block,
with a discarded warmup, N measured repeats per case, medians/ranges, a
coherence gate (non-empty, non-truncated answers) and optional throughput
floors. Writes a JSON report suitable for CI.

Usage:
  bench.py --url http://127.0.0.1:1235/v1/chat/completions \
           --runs 3 --json runs/prod/bench.json \
           [--min-decode 10] [--min-prefill 800]
"""
import argparse
import json
import statistics
import sys
import urllib.request

CASES = [
    ("short", "What is 2+2?", 96),
    ("medium", "Summarise the main ideas of Newton's Principia in a short paragraph.", 256),
    ("code", "Write a Python function that returns the n-th prime number, efficient for large n, with a short explanation.", 384),
    ("long", "Explain how a transformer neural network works, covering self-attention, multi-head attention, positional encoding, and the feed-forward layers, in about six sentences.", 512),
]


def ask(url, prompt, max_tokens, timeout=600):
    payload = {"model": "swift", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode())


def med(vals):
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1235/v1/chat/completions")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--json", default=None)
    ap.add_argument("--min-decode", type=float, default=None)
    ap.add_argument("--min-prefill", type=float, default=None)
    args = ap.parse_args()

    rows = []
    for _ in range(args.warmup):
        try:
            ask(args.url, CASES[0][1], CASES[0][2])
        except Exception as e:
            print(f"warmup ERROR: {e}", file=sys.stderr)

    for name, prompt, mt in CASES:
        for i in range(args.runs):
            try:
                d = ask(args.url, prompt, mt)
            except Exception as e:
                rows.append({"case": name, "run": i + 1, "error": str(e)})
                print(f"[{name}] run {i+1} ERROR: {e}", flush=True)
                continue
            t = d.get("timings") or {}
            text = (d["choices"][0].get("message") or {}).get("content") or ""
            row = {
                "case": name, "run": i + 1,
                "prompt_tokens": t.get("prompt_n"),
                "prefill_tok_s": t.get("prompt_per_second"),
                "predicted_tokens": t.get("predicted_n"),
                "decode_tok_s": t.get("predicted_per_second"),
                "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                "finish_reason": d["choices"][0].get("finish_reason"),
                "coherent": bool(text.strip()) and d["choices"][0].get("finish_reason") != "length",
            }
            rows.append(row)
            print(f"[{name}] pt={row['prompt_tokens']} prefill={row['prefill_tok_s']} "
                  f"pred={row['predicted_tokens']} decode={row['decode_tok_s']} "
                  f"draft={row['draft_n']}/{row['draft_accepted']} ok={row['coherent']}", flush=True)

    prefill = [r["prefill_tok_s"] for r in rows if r.get("prefill_tok_s")]
    decode = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s")]
    coherent = [r for r in rows if r.get("coherent")]
    summary = {
        "cases": len(CASES), "runs": args.runs,
        "requests": len(rows), "errors": sum(1 for r in rows if "error" in r),
        "coherent": len(coherent),
        "prefill_median": med(prefill), "prefill_min": min(prefill) if prefill else None,
        "prefill_max": max(prefill) if prefill else None,
        "decode_median": med(decode), "decode_min": min(decode) if decode else None,
        "decode_max": max(decode) if decode else None,
    }
    ok = summary["errors"] == 0 and summary["coherent"] == summary["requests"]
    if args.min_decode is not None:
        ok = ok and summary["decode_median"] is not None and summary["decode_median"] >= args.min_decode
    if args.min_prefill is not None:
        ok = ok and summary["prefill_median"] is not None and summary["prefill_median"] >= args.min_prefill
    summary["pass"] = ok
    report = {"url": args.url, "summary": summary, "rows": rows}
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print("saved ->", args.json)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()