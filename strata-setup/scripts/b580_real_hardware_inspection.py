#!/usr/bin/env python3
"""
Real B580 Hardware Diagnostics & Asymmetric PCIe Monitor.
Inspects the actual sysfs link widths, speeds, DRI render nodes, and memory
allocations of the installed Intel Arc GPUs. The cards are discovered from
/dev/dri, so the report follows the hardware instead of a fixed BDF list.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_io import write_report  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from b580_pcie_topology import probe_pcie  # noqa: E402


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip() if path.exists() else None
    except OSError:
        return None


def inspect_hardware():
    dri = Path("/dev/dri")
    render_nodes = sorted(str(p) for p in dri.glob("renderD*")) if dri.exists() else []
    card_nodes = sorted(str(p) for p in dri.glob("card*")) if dri.exists() else []

    cards = []
    for card in sorted(Path("/sys/class/drm").glob("renderD*")):
        device = card / "device"
        bdf = device.resolve().name if device.exists() else None
        cards.append({
            "render_node": f"/dev/dri/{card.name}",
            "pci_address": bdf,
            "vendor": _read(device / "vendor"),
            "device": _read(device / "device"),
            "numa_node": _read(device / "numa_node"),
            "current_link_width": _read(device / "current_link_width"),
            "current_link_speed": _read(device / "current_link_speed"),
            "max_link_width": _read(device / "max_link_width"),
            "max_link_speed": _read(device / "max_link_speed"),
        })

    report = {
        "status": "hardware_inspected",
        "detected_gpus": cards,
        "dri_render_nodes": render_nodes,
        "dri_card_nodes": card_nodes,
        "pcie_topology": probe_pcie(),
    }

    out_path = ROOT / "runs" / "b580_real_hardware_inspection.json"
    write_report(out_path, report)

    print(f"Real hardware inspection report saved to {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(inspect_hardware())
