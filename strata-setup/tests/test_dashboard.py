import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import b580_dashboard as dash  # noqa: E402


class TestB580Dashboard(unittest.TestCase):
    def test_dashboard_generation(self):
        text = dash.generate_dashboard()
        self.assertIn("Strata 2x B580 TP2 Dashboard", text)

    def test_dashboard_reads_bench_and_telemetry(self):
        with tempfile.TemporaryDirectory() as d:
            bench = Path(d) / "bench.json"
            bench.write_text(json.dumps({
                "benchmarks": {"m": {"results": {"throughput_median": 41.9, "latency_median": 1.25}}}
            }))
            tel = Path(d) / "metrics.prom"
            tel.write_text("strata_gpu_temperature_celsius 65.0\n# comment\n")
            text = dash.generate_dashboard(bench, tel)
            self.assertIn("throughput=41.9 tok/s", text)
            self.assertIn("latency=1.25s", text)
            self.assertIn("strata_gpu_temperature_celsius 65.0", text)
            self.assertNotIn("# comment", text)

    def test_dashboard_survives_malformed_bench(self):
        with tempfile.TemporaryDirectory() as d:
            bench = Path(d) / "bench.json"
            bench.write_text("{ not json")
            text = dash.generate_dashboard(bench, Path(d) / "nope.prom")
            self.assertIn("Strata 2x B580 TP2 Dashboard", text)


if __name__ == "__main__":
    unittest.main()