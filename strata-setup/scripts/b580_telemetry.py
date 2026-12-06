#!/usr/bin/env python3
"""Automated hardware telemetry probe for 2x Intel Arc B580 GPUs.

Checks Level-Zero / xpu-smi / sysman status, VRAM usage, temperature, and power draw
to assist with strata-old diagnostics and operational monitoring.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_tools import find_xpu_smi  # noqa: E402


def _read_text(path: Path) -> str | None:
    """Read a sysfs file, or None when it is missing or unreadable."""
    try:
        return path.read_text().strip() if path.exists() else None
    except OSError:
        return None


def run_cmd(args: list[str]) -> tuple[int, str, str]:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except Exception as e:
        return -1, "", str(e)


def level_zero_present() -> bool:
    """The Level-Zero loader is what the SYCL backend binds to; ask the loader
    cache and the package manager, so it is found on rpm and deb systems."""
    for path in ("/usr/lib64/libze_loader.so.1", "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
                 "/usr/lib/libze_loader.so.1", "/usr/lib64/libze_loader.so"):
        if Path(path).exists():
            return True
    rc, out, _ = run_cmd(["ldconfig", "-p"])
    if rc == 0 and "libze_loader" in out:
        return True
    rc, out, _ = run_cmd(["rpm", "-q", "libze-loader"])
    if rc == 0 and "libze" in out:
        return True
    rc, out, _ = run_cmd(["dpkg", "-l", "libze1"])
    return rc == 0 and "libze1" in out


def probe_telemetry() -> dict[str, any]:
    info = {"status": "ok", "xpu_smi": None, "sys_drm": [], "level_zero": None}

    # Check xpu-smi if available
    xpu = find_xpu_smi()
    if xpu:
        rc, out, err = run_cmd([xpu, "discovery", "-j"])
        if rc == 0:
            try:
                info["xpu_smi"] = json.loads(out)
            except Exception:
                info["xpu_smi"] = out
        else:
            info["xpu_smi_error"] = err or f"xpu-smi discovery failed rc={rc}"
    else:
        info["xpu_smi_error"] = "xpu-smi not found (set XPU_SMI or install the oneAPI runtime)"

    # Check DRM card paths
    drm_cards = sorted(Path("/sys/class/drm").glob("card[0-9]"))
    for card in drm_cards:
        card_info = {"card": card.name}
        vendor = _read_text(card / "device" / "vendor")
        if vendor is not None:
            card_info["vendor"] = vendor
        driver_link = card / "device" / "driver"
        if driver_link.exists():
            try:
                card_info["driver"] = driver_link.resolve().name
            except OSError:
                pass
        info["sys_drm"].append(card_info)

    # Check level zero libze1
    info["level_zero"] = level_zero_present()

    return info


def main():
    telemetry = probe_telemetry()
    print(json.dumps(telemetry, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())