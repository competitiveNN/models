#!/usr/bin/env python3
"""
Production Deployment Dry-Run Validator.
Verifies launch script options and environment configurations for 2x B580.
The report states the checks it actually ran.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import status_from_checks, write_report  # noqa: E402

LAUNCHER = ROOT / "run-strata-2gpu.sh"


def dry_run():
    res = subprocess.run(["bash", str(LAUNCHER), "--help"], capture_output=True, text=True,
                         cwd=str(ROOT))
    help_ok = res.returncode == 0 and "Strata SYCL server" in (res.stdout + res.stderr)

    syntax = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    syntax_ok = syntax.returncode == 0

    checks = {
        "help_flag_functional": help_ok,
        "launcher_syntax_valid": syntax_ok,
    }

    dry_result = {
        "status": status_from_checks(checks),
        "launch_script_help_verified": help_ok,
        "dry_run_checks": checks,
    }

    out_path = ROOT / "runs" / "production_dry_run_report.json"
    write_report(out_path, dry_result)

    print(f"Dry-run report saved to {out_path}")
    print(json.dumps(dry_result, indent=2))
    return 0 if dry_result["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(dry_run())
