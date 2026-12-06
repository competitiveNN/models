#!/usr/bin/env python3
"""
B580 Automated Asymmetric Optimization Verification Harness.
Checks that the real hardware/runtime reports exist; the harness claims only
what it actually found.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import status_from_checks, write_report  # noqa: E402

REQUIRED_REPORTS = [
    "runs/b580_real_hardware_inspection.json",
    "runs/b580_runtime_verification_report.json",
    "runs/b580_performance_verification_report.json",
]


def verify_all_artifacts():
    results = {}
    for rel in REQUIRED_REPORTS:
        path = ROOT / rel
        results[rel] = "present" if path.exists() else "missing"

    checks = {rel: state == "present" for rel, state in results.items()}
    harness_report = {
        "status": status_from_checks(checks),
        "verified_artifacts": results,
        "checks": checks,
    }

    out_path = ROOT / "runs" / "b580_verification_harness_report.json"
    write_report(out_path, harness_report)

    print(f"Verification harness report saved to {out_path}")
    print(json.dumps(harness_report, indent=2))
    return 0 if harness_report["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(verify_all_artifacts())
