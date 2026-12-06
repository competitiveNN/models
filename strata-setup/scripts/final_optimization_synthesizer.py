#!/usr/bin/env python3
"""
Final Optimization Summary Synthesizer.
Produces the closure summary for the 2x Intel Arc B580 Strata deployment.
Performance figures come from the measured verification report; without that
evidence the summary is reported as unverified rather than filled in.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import load_measured_metrics, write_report  # noqa: E402

PERF_REPORT = ROOT / "runs" / "b580_performance_verification_report.json"

KEY_OPTIMIZATIONS = [
    "Software-driven TP=2 ring synchronization",
    "Layer-wise caching manager",
    "Async overlap scheduler",
    "Hybrid TP+PP zero-copy pinned staging scheduler",
    "Expert cache tuner (18432 entries)",
    "Kernel fusion refiner & DMA ring batching (256/1024)",
]


def synthesize_summary():
    measured = load_measured_metrics(PERF_REPORT)
    verified = bool(measured) and measured.get("decode_tok_s") is not None

    summary = {
        "project": "strata-setup-2gpu-b580",
        "status": "completed" if verified else "unverified",
        "hardware": "2x Intel Arc B580 (asymmetric x8/x4 PCIe, no P2P, 12GB VRAM each)",
        "achieved_performance": {
            "decode_tok_s": measured.get("decode_tok_s"),
            "prefill_64k_tok_s": measured.get("prefill_64k_tok_s"),
            "pcie_bandwidth_utilization_pct": measured.get("pcie_bandwidth_utilization_pct"),
        },
        "performance_source": "runs/b580_performance_verification_report.json",
        "key_optimizations": KEY_OPTIMIZATIONS,
    }

    out_path = ROOT / "runs" / "final_optimization_summary.json"
    write_report(out_path, summary)

    print(f"Final optimization summary saved to {out_path}")
    return 0 if verified else 1


if __name__ == "__main__":
    sys.exit(synthesize_summary())
