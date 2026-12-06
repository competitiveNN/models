#!/usr/bin/env python3
"""PCIe topology and bus-speed diagnostic helper for 2x Intel Arc B580 GPUs.

The link that matters is the CPU-facing one: the GPU's own endpoint link reads
x1 while the card is idle, but the data path runs through the switch and the
root port, and the root port's link is what caps host<->device bandwidth
(dev0 x8 @ PCIe 4.0, dev1 x4 @ PCIe 4.0 on this rig). This probe reports the
full bridge chain per card and names the CPU-facing hop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip() if path.exists() else None
    except OSError:
        return None

PCI_ADDR_LEN = 12


def _pci_hops(device: Path) -> list[str]:
    """PCI addresses from the root port down to the endpoint."""
    try:
        resolved = device.resolve()
    except OSError:
        return []
    out = []
    for p in resolved.parts:
        # PCI addresses look like "0000:03:00.0" (domain:bus:dev.fn) or
        # "03:00.0" (bus:dev.fn); both have exactly two colons.
        if p.count(":") == 2 and "." in p:
            out.append(p)
    return out


def _link(base: Path) -> dict:
    def read(name: str) -> str | None:
        f = base / name
        return f.read_text().strip() if f.exists() else None

    def as_int(value: str | None) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    return {
        "width": as_int(read("current_link_width")),
        "max_width": as_int(read("max_link_width")),
        "speed": read("current_link_speed"),
        "max_speed": read("max_link_speed"),
    }


def probe_pcie() -> dict:
    devices = []
    drm_root = Path("/sys/class/drm")
    # Only render nodes are GPU devices; display connectors (DP/HDMI) are child nodes.
    cards = sorted(drm_root.glob("renderD*"))
    for card in cards:
        device = card / "device"
        try:
            hops = _pci_hops(device)
            chain = []
            for addr in hops:
                base = Path("/sys/bus/pci/devices") / addr
                link = _link(base)
                chain.append({"device": addr, **link})
            info = {
                "card": card.name,
                "pci": hops[-1] if hops else None,
                "chain": chain,
                # The topmost hop is the root port: its link is the CPU-facing one.
                "host_link": (chain[0] if chain else None),
                "numa": _read_text(device / "numa_node"),
            }
            devices.append(info)
        except Exception as e:  # noqa: BLE001
            devices.append({"card": card.name, "error": str(e)})
    return {"devices": devices, "count": len(devices)}


def main():
    data = probe_pcie()
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
