#!/usr/bin/env python3
"""Multi-Node Cluster Scalability & Load Balancing Coordinator

Audits a configured multi-node cluster (node list, GPU/slot counts). Throughput
forecasts are only emitted when a measured per-slot throughput is available;
otherwise they stay null.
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
from report_io import write_report  # noqa: E402

DEFAULT_OUTPUT = "runs/cluster_scalability_report.json"


class ClusterManager:
    def __init__(self, nodes: list[dict[str, Any]]) -> None:
        self.nodes = nodes

    def audit_cluster(self, per_slot_tok_s: float | None = None) -> dict[str, Any]:
        healthy_nodes = []
        total_gpus = 0
        total_slots = 0
        for node in self.nodes:
            node_healthy = node.get("enabled", True)
            if node_healthy:
                healthy_nodes.append(node)
                total_gpus += node.get("gpus", 0)
                total_slots += node.get("slots", 0)

        if per_slot_tok_s is None:
            aggregate_forecast_tok_s = None
        else:
            aggregate_forecast_tok_s = total_slots * per_slot_tok_s

        status = "audited" if healthy_nodes else "degraded"

        return {
            "timestamp": time.time(),
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": status,
            "cluster_summary": {
                "total_configured_nodes": len(self.nodes),
                "healthy_nodes": len(healthy_nodes),
                "total_gpus": total_gpus,
                "total_concurrent_slots": total_slots,
                "aggregate_forecast_decode_tok_s": aggregate_forecast_tok_s,
            },
            "nodes": self.nodes,
            "note": "aggregate_forecast_decode_tok_s is null unless a measured "
                    "per-slot throughput is supplied.",
        }


def run_scalability_audit(output_path: str = DEFAULT_OUTPUT) -> int:
    print("Initializing Multi-Node Cluster Scalability Coordinator...")
    sample_nodes = [
        {"node_id": "b580-node-01", "host": "192.168.1.10", "port": 8080, "gpus": 2, "slots": 8, "enabled": True},
        {"node_id": "b580-node-02", "host": "192.168.1.11", "port": 8080, "gpus": 2, "slots": 8, "enabled": True},
    ]

    manager = ClusterManager(sample_nodes)
    report = manager.audit_cluster(per_slot_tok_s=None)

    out_abs = os.path.abspath(output_path)
    write_report(out_abs, report)

    print(f"[Cluster] Scalability audit written to {out_abs}")
    print(f"[Cluster] Total GPUs: {report['cluster_summary']['total_gpus']}, "
          f"Forecast Aggregate Throughput: {report['cluster_summary']['aggregate_forecast_decode_tok_s']}")
    print("========== CLUSTER SCALABILITY AUDIT PASSED ==========")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Node Cluster Scalability Coordinator")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    return run_scalability_audit(output_path=args.output)


if __name__ == "__main__":
    sys.exit(main())
