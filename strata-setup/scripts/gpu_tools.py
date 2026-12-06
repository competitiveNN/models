"""Locate the Intel GPU tools.

xpu-smi ships with the oneAPI runtime. It is not always on PATH: flatpak hosts
keep it in /run/host/usr/bin, containers in /opt/intel/oneapi/bin. A bare
"xpu-smi" call then fails and the callers report a missing sensor as a
hardware fault, so every script that reads the cards resolves it here.
"""
from __future__ import annotations

import os
import shutil

XPU_SMI_CANDIDATES = (
    "/usr/bin/xpu-smi",
    "/usr/local/bin/xpu-smi",
    "/opt/intel/oneapi/bin/xpu-smi",
    "/run/host/usr/bin/xpu-smi",
)


def _usable(path: str | None) -> bool:
    if not path:
        return False
    try:
        return os.path.isfile(path) and os.access(path, os.X_OK)
    except OSError:
        return False


def find_xpu_smi() -> str | None:
    """Path to xpu-smi, or None when it is not installed."""
    candidates = [os.environ.get("XPU_SMI"), shutil.which("xpu-smi"), *XPU_SMI_CANDIDATES]
    for c in candidates:
        if _usable(c):
            return c
    return None
