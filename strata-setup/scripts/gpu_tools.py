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


def find_xpu_smi() -> str | None:
    """Path to xpu-smi, or None when it is not installed."""
    candidates = [os.environ.get("XPU_SMI"), shutil.which("xpu-smi"), *XPU_SMI_CANDIDATES]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None
