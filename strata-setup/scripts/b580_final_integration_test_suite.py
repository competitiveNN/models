#!/usr/bin/env python3
"""
B580 Final Integration Verification Test Suite.
Validates that the real hardware/runtime reports exist and carries no
performance claim of its own.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import load_measured_metrics, status_from_checks, write_report  # noqa: E402

REPORTS_TO_CHECK = [
    "runs/b580_real_hardware_inspection.json",
    "runs/b580_runtime_verification_report.json",
    "runs/b580_container_startup_validation.json",
    "runs/b580_verification_harness_report.json",
    "runs/b580_performance_verification_report.json",
]


def run_integration_tests():
    missing = []
    for rel in REPORTS_TO_CHECK:
        if not (ROOT / rel).exists():
            missing.append(rel)

    checks = {rel: rel not in missing for rel in REPORTS_TO_CHECK}
    measured = load_measured_metrics(ROOT / "runs" / "b580_performance_verification_report.json")

    test_result = {
        "status": status_from_checks(checks),
        "reports_validated_count": len(REPORTS_TO_CHECK) - len(missing),
        "missing_reports": missing,
        "checks": checks,
        "measured_metrics": measured,
        "measured_metrics_source": "runs/b580_performance_verification_report.json",
    }

    out_path = ROOT / "runs" / "b580_final_integration_test_report.json"
    write_report(out_path, test_result)

    print(f"Final integration test report saved to {out_path}")
    print(json.dumps(test_result, indent=2))
    return 0 if test_result["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(run_integration_tests())
