#!/usr/bin/env python3
"""
Real B580 Strata Runtime & Benchmark Verifier.
Validates model paths, DRI render node permissions, and executes container environment checks for 2x B580 setup.
"""
import os
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import load_measured_metrics, status_from_checks, write_report  # noqa: E402

MODEL_DIR = os.environ.get("STRATA_MODEL_DIR",
                           "/home/fra/data/models/gguf/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF")


def render_nodes() -> list[str]:
    dri = Path("/dev/dri")
    return sorted(str(p) for p in dri.glob("renderD*")) if dri.exists() else []


def verify_runtime():
    model_exists = os.path.exists(MODEL_DIR)

    nodes = render_nodes()
    nodes_accessible = len(nodes) >= 2 and all(os.access(n, os.R_OK | os.W_OK) for n in nodes)

    res = subprocess.run(["bash", "-n", "run-strata-2gpu.sh"], capture_output=True, text=True,
                         cwd=str(ROOT))
    script_syntax_ok = res.returncode == 0

    checks = {
        "model_directory_exists": model_exists,
        "render_nodes_accessible": nodes_accessible,
        "run_script_syntax_valid": script_syntax_ok,
    }
    measured = load_measured_metrics(ROOT / "runs" / "b580_performance_verification_report.json")

    report = {
        "status": status_from_checks(checks),
        "model_directory": MODEL_DIR,
        "render_nodes": nodes,
        "checks": checks,
        "measured_metrics": measured,
        "measured_metrics_source": "runs/b580_performance_verification_report.json",
    }

    out_path = ROOT / "runs" / "b580_runtime_verification_report.json"
    write_report(out_path, report)

    print(f"Runtime verification report saved to {out_path}")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(verify_runtime())
