"""Run a small verified benchmark against a running Strata endpoint.

Measures a couple of fixed prompts and writes per-case timings to
runs/verified-run.json. Network access happens only when invoked as a script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = os.environ.get("STRATA_URL", "http://127.0.0.1:1235/v1/chat/completions")
DEFAULT_OUTPUT = "runs/verified-run.json"
PROMPTS = [
    ("short", "What is 2+2?", 32),
    ("medium", "Explain gravity in one sentence.", 48),
]


def run_verified(url: str, output: str, timeout: float) -> int:
    results = []
    for name, prompt, mt in PROMPTS:
        payload = {"model": "swift", "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": mt}
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as res:
            d = json.loads(res.read().decode())
        t = d.get("timings", {})
        results.append({
            "case": name,
            "prompt_tokens": t.get("prompt_n"),
            "prompt_per_second": t.get("prompt_per_second"),
            "predicted_tokens": t.get("predicted_n"),
            "predicted_per_second": t.get("predicted_per_second"),
            "draft_accepted": t.get("draft_n_accepted"),
            "draft_n": t.get("draft_n"),
        })

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"verified_results": results}, indent=2) + "\n", encoding="utf-8")
    print("SUCCESS:", results)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()
    try:
        return run_verified(args.url, args.output, args.timeout)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
