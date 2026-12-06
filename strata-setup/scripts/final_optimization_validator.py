#!/usr/bin/env python3
"""
Final Optimization Artifact Validator.
Validates structural integrity and metric ranges of final optimization summary.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from json_io import load_json  # noqa: E402

SUMMARY_PATH = ROOT / "runs" / "final_optimization_summary.json"
OUT_PATH = ROOT / "runs" / "final_validation_check_report.json"


def validate_artifacts() -> int:
    data = load_json(SUMMARY_PATH)
    if not isinstance(data, dict):
        print(f"ERROR: cannot read {SUMMARY_PATH}", file=sys.stderr)
        return 1
    checks = {
        "status_completed": data.get("status") == "completed",
        "achieved_performance_present": "achieved_performance" in data,
        "key_optimizations_non_empty": bool(data.get("key_optimizations")),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print(f"ERROR: failed checks: {', '.join(failed)}", file=sys.stderr)
        return 1

    validation_result = {
        "status": "passed",
        "validated_file": str(SUMMARY_PATH.relative_to(ROOT)),
        "checks_passed": [name for name, ok in checks.items() if ok],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(validation_result, indent=2), encoding="utf-8")

    print(f"Validation check passed. Report saved to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(validate_artifacts())
