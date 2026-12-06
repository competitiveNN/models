"""Tolerant readers for the run artifacts this tree produces.

A benchmark run can be killed mid-write, leaving a truncated report or a
half-written JSON-lines record. The tools that consume those files must skip
the bad record, not crash the pipeline behind it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path, default: Any = None) -> Any:
    """Parse a JSON file; return `default` when it is missing or malformed."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def load_jsonl(path: str | Path) -> list[Any]:
    """Parse a JSON-lines file, skipping blank and malformed lines."""
    try:
        text = Path(path).read_text()
    except OSError:
        return []
    out: list[Any] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out
