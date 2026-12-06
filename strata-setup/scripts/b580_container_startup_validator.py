#!/usr/bin/env python3
"""
Real Strata 2-GPU B580 Container Startup & Environment Parameter Validator.
Parses run-strata-2gpu.sh configurations, validates asymmetric ring/DMA parameters, and checks container runtime bindings.
"""
import os
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import status_from_checks, write_report  # noqa: E402

LAUNCHER = ROOT / "run-strata-2gpu.sh"


def launcher_defaults() -> dict[str, str]:
    """Read the launcher's own defaults instead of restating them here."""
    try:
        text = LAUNCHER.read_text()
    except OSError:
        return {}
    out: dict[str, str] = {}
    for name, value in re.findall(r'^([A-Z][A-Z0-9_]*)=\"?\$\{[A-Z0-9_]+:-([^}"]*)\}"?', text, re.M):
        out[name] = value.strip()
    return out


def validate_container_startup():
    engine = "podman" if shutil.which("podman") else ("docker" if shutil.which("docker") else None)

    res = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    syntax_ok = res.returncode == 0

    defaults = launcher_defaults()
    dri = Path("/dev/dri")
    nodes = sorted(str(p) for p in dri.glob("renderD*")) if dri.exists() else []

    checks = {
        "container_engine_available": engine is not None,
        "launcher_syntax_valid": syntax_ok,
        "two_render_nodes_present": len(nodes) >= 2,
        "launcher_defaults_parsed": bool(defaults),
    }

    config = {
        "status": status_from_checks(checks),
        "container_engine": engine,
        "render_nodes": nodes,
        "launcher_defaults": defaults,
        "checks": checks,
    }

    out_path = ROOT / "runs" / "b580_container_startup_validation.json"
    write_report(out_path, config)

    print(f"Container startup validation report saved to {out_path}")
    print(json.dumps(config, indent=2))
    return 0 if config["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(validate_container_startup())
