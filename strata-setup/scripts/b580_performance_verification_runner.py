#!/usr/bin/env python3
"""B580 Performance Verification & Benchmarking Runner.

Measures end-to-end decode and 64k-class prefill throughput against the
targets (50 tok/s decode, 2000 tok/s prefill) by querying a running Strata
endpoint. It never invents numbers: when the endpoint cannot be reached the
report says "unverified" and carries no metrics.

  ./scripts/b580_performance_verification_runner.py [--url URL] [--output PATH]

Exit codes:
  0 - measured and every gate passed
  1 - measured, but one or more gates failed (hardware ceiling / regression)
  2 - could not measure (server unreachable, malformed response)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_regression_audit as audit  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:1235/v1/chat/completions"
DEFAULT_OUTPUT = "runs/b580_performance_verification_report.json"
DEFAULT_DECODE_TARGET = 50.0
DEFAULT_PREFILL_TARGET = 2000.0
DEFAULT_PREFILL_CHARS = 262144  # ~64k tokens


def run_verification(url: str, output: str, timeout: float,
                     decode_target: float, prefill_target: float,
                     prefill_chars: int) -> int:
    print(f"[verify] measuring {url} (timeout {timeout}s, prefill ~{prefill_chars} chars)")
    decode = audit.measure_decode(url, timeout)
    prefill = audit.measure_64k_prefill(url, timeout, prefill_chars)

    report = {
        "module": "b580_performance_verification_runner",
        "timestamp": time.time(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": audit._git_sha(),
        "url": url,
        "targets": {"decode_tok_s": decode_target, "prefill_64k_tok_s": prefill_target},
        "measured_metrics": None,
        "measured_at": None,
        "gates": {},
        "status": "unverified",
        "reason": None,
    }

    decode_ok = bool(decode.get("success"))
    prefill_ok = bool(prefill.get("success"))
    if not (decode_ok and prefill_ok):
        report["reason"] = "; ".join(
            e for e in (
                decode.get("error") if not decode_ok else None,
                prefill.get("error") if not prefill_ok else None,
            ) if e
        ) or "endpoint did not return timings"
        report["measurements"] = {"decode": decode, "prefill": prefill}
        _write(output, report)
        print(f"[verify] UNVERIFIED: {report['reason']}")
        print(f"[verify] report -> {output}")
        return 2

    decode_tok_s = float(decode.get("decode_tok_s") or 0)
    prefill_tok_s = float(prefill.get("prompt_tok_s") or 0)
    gates = {
        "decode_passed": decode_tok_s >= decode_target,
        "prefill64k_passed": prefill_tok_s >= prefill_target,
        "coherence_passed": bool(decode.get("coherence_pass")) and bool(prefill.get("coherence_pass")),
    }
    passed = all(gates.values())
    report.update({
        "status": "verified" if passed else "failed",
        "measured_metrics": {
            "decode_tok_s": decode_tok_s,
            "prefill_64k_tok_s": prefill_tok_s,
            "prompt_tokens": prefill.get("prompt_tokens"),
            "completion_tokens": decode.get("completion_tokens"),
            "pcie_bandwidth_utilization_pct": None,
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gates": gates,
        "measurements": {"decode": decode, "prefill": prefill},
        "target_compliance": "passed" if passed else "failed",
    })
    _write(output, report)
    print(f"[verify] {'VERIFIED' if passed else 'FAILED'}: decode={decode_tok_s:.1f} tok/s "
          f"(target {decode_target}) prefill={prefill_tok_s:.1f} tok/s (target {prefill_target})")
    print(f"[verify] report -> {output}")
    return 0 if passed else 1


def _write(output: str, report: dict) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--decode-target", type=float, default=DEFAULT_DECODE_TARGET)
    ap.add_argument("--prefill-target", type=float, default=DEFAULT_PREFILL_TARGET)
    ap.add_argument("--prefill-chars", type=int, default=DEFAULT_PREFILL_CHARS)
    args = ap.parse_args()
    return run_verification(args.url, args.output, args.timeout, args.decode_target,
                            args.prefill_target, args.prefill_chars)


if __name__ == "__main__":
    sys.exit(main())