"""Honest report helpers.

A report may only claim a verified status when the evidence it names exists
and supports the claim. Numbers that were never measured are not written, and
a missing source is named instead of being glossed over.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def status_from_checks(checks: dict[str, bool]) -> str:
    """verified when every check passed, failed otherwise."""
    return "verified" if checks and all(checks.values()) else "failed"


def load_measured_metrics(path: str | Path, key: str = "measured_metrics") -> dict[str, Any]:
    """Read a measured-metric block from a report; empty when it is absent."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    block = data.get(key)
    return block if isinstance(block, dict) else {}
