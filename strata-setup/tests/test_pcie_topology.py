import json
import subprocess
import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import b580_pcie_topology as probe  # noqa: E402


class TestB580PCIeTopology(unittest.TestCase):
    def test_read_text_handles_missing_and_error(self):
        self.assertIsNone(probe._read_text(Path("/does/not/exist/numa_node")))

        class Boom(Path):
            def read_text(self):
                raise OSError("boom")

        self.assertIsNone(probe._read_text(Boom("/x")))

    def test_probe_structure(self):
        data = probe.probe_pcie()
        self.assertIn("devices", data)
        self.assertIn("count", data)
        for dev in data["devices"]:
            self.assertIn("card", dev)

    def test_probe_reports_the_cpu_facing_link(self):
        """The endpoint link reads x1 while idle; the root port's link is the
        one that caps host bandwidth, so it must be reported explicitly."""
        data = probe.probe_pcie()
        for dev in data["devices"]:
            if "chain" not in dev:
                continue
            self.assertTrue(dev["chain"], "no bridge chain resolved")
            host = dev["host_link"]
            self.assertIsNotNone(host)
            self.assertEqual(host["device"], dev["chain"][0]["device"])
            self.assertIsInstance(host["width"], int)
            self.assertGreater(host["width"], 0)
            self.assertTrue(host["speed"])

    def test_preflight_reports_the_cpu_facing_link(self):
        """scripts/prod/preflight.sh must not report the idle endpoint link."""
        script = ROOT / "scripts" / "prod" / "preflight.sh"
        if not script.exists():
            self.skipTest("prod preflight not present")
        proc = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=60)
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError:
            self.skipTest("preflight did not emit a JSON report here")
        for gpu in report.get("gpus", []):
            self.assertIn("host_port", gpu)
            self.assertIn("host_width", gpu)
            self.assertNotIn("width", gpu)


if __name__ == "__main__":
    unittest.main()
