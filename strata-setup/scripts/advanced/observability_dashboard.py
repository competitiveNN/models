#!/usr/bin/env python3
"""Advanced Telemetry Monitoring Dashboard & Continuous Benchmarking Aggregator.

Aggregates the report snapshots found under runs/ into a single dashboard view.
No metric is invented: throughput and VRAM figures are copied only when a
measurement source in runs/ supplies them, otherwise they stay null and the
report says so.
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

DEFAULT_OUTPUT = "runs/observability_dashboard_report.json"
PERF_REPORT = "runs/b580_performance_verification_report.json"
TELEMETRY_SNAPSHOT = "runs/b580_telemetry_snapshot.json"


class ObservabilityDashboard:
    def __init__(self, runs_dir: str = "runs") -> None:
        self.runs_dir = runs_dir

    def generate_dashboard(self) -> dict[str, Any]:
        runs_path = Path(self.runs_dir)
        runs_path.mkdir(parents=True, exist_ok=True)

        reports: dict[str, Any] = {}
        for fname in [
            "final_validation_report.json",
            "regression_audit_report.json",
            "advanced_bypass_report.json",
            "thermal_governor_report.json",
            "cluster_scalability_report.json",
        ]:
            fpath = runs_path / fname
            if fpath.exists():
                try:
                    reports[fname] = json.loads(fpath.read_text())
                except (OSError, ValueError):
                    pass

        # Throughput only from a real measurement report.
        measured = load_measured_metrics(runs_path / "b580_performance_verification_report.json")
        decode_tok_s = measured.get("decode_tok_s") if isinstance(measured, dict) else None
        prefill_tok_s = measured.get("prefill_64k_tok_s") if isinstance(measured, dict) else None

        # Cluster node count from render nodes (evidence), not a guess.
        cluster_nodes = None
        telemetry_path = runs_path / "b580_telemetry_snapshot.json"
        if telemetry_path.exists():
            try:
                snap = json.loads(telemetry_path.read_text())
                render = snap.get("render") if isinstance(snap, dict) else None
                if isinstance(render, dict):
                    nodes = render.get("render_nodes")
                    if isinstance(nodes, list):
                        cluster_nodes = len(nodes)
            except (OSError, ValueError):
                cluster_nodes = None

        dashboard = {
            "timestamp": time.time(),
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "aggregated",
            "collected_reports": list(reports.keys()),
            "metrics_summary": {
                "decode_tok_s": decode_tok_s,
                "prefill_64k_tok_s": prefill_tok_s,
                "vram_usage_pct": None,
                "thermal_status": None,
                "cluster_nodes": cluster_nodes,
            },
            "metrics_source": "runs/b580_performance_verification_report.json",
            "note": "Throughput/VRAM/thermal values are null unless a measurement "
                    "source in runs/ supplies them.",
            "reports_data": reports,
        }
        return dashboard


def run_dashboard_generator(output_path: str = DEFAULT_OUTPUT, runs_dir: str = "runs") -> int:
    print("Initializing Advanced Telemetry Monitoring Dashboard & Continuous Benchmarking Aggregator...")
    dash = ObservabilityDashboard(runs_dir=runs_dir)
    report = dash.generate_dashboard()

    out_abs = os.path.abspath(output_path)
    write_report(out_abs, report)

    print(f"[Dashboard] Observability dashboard written to {out_abs}")
    print(f"[Dashboard] Aggregated {len(report['collected_reports'])} subsystem reports successfully.")
    print("========== ADVANCED TELEMETRY DASHBOARD GENERATION PASSED ==========")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Advanced Telemetry Monitoring Dashboard & Continuous Benchmarking Aggregator")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()
    return run_dashboard_generator(output_path=args.output, runs_dir=args.runs_dir)


if __name__ == "__main__":
    sys.exit(main())
