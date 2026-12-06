#!/usr/bin/env python3
"""The test suite must not mutate tracked repository files.

Reports under runs/ are tracked artifacts; a test that rewrites them turns every
local `git status` into noise and can silently overwrite real measurements.
This check runs the suite's side-effecting helpers in isolation and asserts the
tracked files are byte-identical afterwards.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

TRACKED_REPORTS = (
    "runs/advanced_bypass_report.json",
    "runs/b580_telemetry_snapshot.json",
    "runs/performance_history.jsonl",
    "runs/regression-alert.json",
    "runs/alert-state.json",
)


def _snapshot() -> dict[str, str | None]:
    out = {}
    for rel in TRACKED_REPORTS:
        p = ROOT / rel
        out[rel] = p.read_text() if p.exists() else None
    return out


@pytest.mark.parametrize("script,args", [
    (SCRIPTS / "advanced" / "ci_stress_test.py", ["--iterations", "1"]),
])
def test_helper_does_not_rewrite_tracked_reports(script: Path, args, tmp_path):
    before = _snapshot()
    r = subprocess.run(
        [sys.executable, str(script), *args, "--output", str(tmp_path / "out.json")],
        cwd=ROOT, text=True, capture_output=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _snapshot() == before, "tracked reports were rewritten by the helper"
