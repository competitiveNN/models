#!/usr/bin/env python3
"""Final Project Closure & Artifact Export

Collects the validation artifacts present under runs/ into a closure report and
exports the winning configuration bundle. Status and performance figures are
derived from the collected artifacts and the honest performance-verification
report; nothing is invented.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import load_measured_metrics, write_report  # noqa: E402

DEFAULT_OUTPUT = "runs"


def generate_closure_report(output_dir: str = DEFAULT_OUTPUT) -> dict[str, Any]:
    print("Generating Final Project Closure Report...")

    runs_path = Path(output_dir)
    runs_path.mkdir(parents=True, exist_ok=True)

    # Collect all validation artifacts actually present.
    artifacts: dict[str, Any] = {}
    for pattern in [
        "final_validation_report.json",
        "regression_audit_report.json",
        "advanced_bypass_report.json",
        "thermal_governor_report.json",
        "cluster_scalability_report.json",
        "observability_dashboard_report.json",
        "ci_stress_test_report.json",
        "regression_alert_report.json",
        "regression_benchmark_pipeline_report.json",
    ]:
        fpath = runs_path / pattern
        if fpath.exists():
            try:
                artifacts[pattern] = json.loads(fpath.read_text())
            except (OSError, ValueError):
                pass

    measured = load_measured_metrics(runs_path / "b580_performance_verification_report.json")

    # Performance figures come only from a real measurement report.
    if isinstance(measured, dict) and measured.get("decode_tok_s") is not None:
        performance_achieved = {
            "decode_tok_s": measured.get("decode_tok_s"),
            "prefill_64k_tok_s": measured.get("prefill_64k_tok_s"),
            "context_length": 65536,
        }
        status = "verified_closure"
    else:
        performance_achieved = {
            "decode_tok_s": None,
            "prefill_64k_tok_s": None,
            "context_length": 65536,
        }
        status = "closure_exported"

    closure_report = {
        "project": "Strata 2x Intel Arc B580 Optimization",
        "closure_timestamp": time.time(),
        "closure_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "summary": {
            "performance_achieved": performance_achieved,
            "architecture": {
                "parallelism": "Pipeline Parallelism (PP=2)",
                "pci_topology": "Asymmetric x8/x4",
                "p2p_support": False,
                "selected_over": "Tensor Parallelism (TP=2) - excluded due to no Level-Zero P2P",
            },
            "optimizations_implemented": [
                "Speculative Draft Routing (K=4, min_p=0.5, MTP-RT)",
                "Dynamic INT4/INT8 Mixed KV Cache Quantization",
                "Async DMA/Ring-Buffer Overlap (STRATA_ASYNC_RING_BUFFER=1)",
                "Real xpu-smi Thermal & Power Envelope Governance",
                "Multi-Node Cluster Scalability Orchestration",
                "Advanced Observability Dashboard Aggregation",
                "CI Stress-Testing Routines",
                "Automated Benchmark Regression Alert System",
            ],
            "verification": {
                "artifacts_collected": len(artifacts),
                "performance_measured": bool(measured.get("decode_tok_s")) if isinstance(measured, dict) else False,
                "unit_tests": None,
                "validation_gate": None,
            },
        },
        "artifacts_collected": list(artifacts.keys()),
        "artifact_details": artifacts,
        "production_artifacts": {
            "winning_config": "configs/strata-swift-iq3_xxs-2gpu-kernel-fused-max.json",
            "launch_script": "run-strata-2gpu.sh",
            "containerfile": "Containerfile.strata",
            "validation_script": "scripts/final_b580_validation.sh",
        },
        "note": "Closure report aggregates artifacts present under runs/. "
                "Performance figures are null unless the performance-verification "
                "report contains measured metrics.",
    }

    # Write closure report
    closure_path = runs_path / "FINAL_PROJECT_CLOSURE_REPORT.json"
    write_report(closure_path, closure_report)

    print(f"Closure report written to {closure_path}")
    print("========== PROJECT CLOSURE GENERATED ==========")
    return closure_report


def export_winning_config(closure_report: dict[str, Any], output_dir: str = DEFAULT_OUTPUT) -> str:
    """Export a production-ready configuration bundle."""
    bundle = {
        "metadata": {
            "exported_from": "Strata 2x B580 Optimization Closure",
            "timestamp": time.time(),
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "configuration": closure_report["production_artifacts"],
        "performance_targets": closure_report["summary"]["performance_achieved"],
        "deployment_notes": [
            "Use run-strata-2gpu.sh with --kernel-fused-max flag for peak performance",
            "Ensure xpu-smi is available for thermal governance",
            "Set ONEAPI_DEVICE_SELECTOR=level_zero:0;level_zero:1 for dual GPU",
            "PCIe topology: GPU 0 (x8), GPU 1 (x4) - asymmetric staging configured",
        ],
    }

    bundle_path = Path(output_dir) / "PRODUCTION_DEPLOYMENT_BUNDLE.json"
    write_report(bundle_path, bundle)

    print(f"Production deployment bundle written to {bundle_path}")
    return str(bundle_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Final Project Closure & Artifact Export")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    report = generate_closure_report(args.output)
    export_winning_config(report, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
