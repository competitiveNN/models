import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_trend as bt  # noqa: E402
import vram_balancer as vb  # noqa: E402


class TestBenchTP2Integration(unittest.TestCase):
    def test_benchmark_trend_tracker(self):
        tracker = bt.BenchmarkTrendTracker()
        self.assertTrue(hasattr(tracker, "add_run"))
        self.assertTrue(hasattr(tracker, "detect_regression"))
        self.assertTrue(hasattr(tracker, "generate_report"))

    def test_vram_balancer_fits(self):
        result = vb.estimate_vram_allocation(65536, 8, 2, 12.0)
        self.assertTrue(result["fits"])
        self.assertGreater(result["estimated_reserve_gb"], 0)


class TestPackedS8Source(unittest.TestCase):
    def test_packed_s8_excludes_s6(self):
        text = (ROOT / "strata-src/engine/src/q4lite/sycl/port/q4_model.cu").read_text()
        self.assertIn("m.code == 8", text)
        self.assertNotIn("m.code == 8 || m.code == 6", text)

    def test_pack_is_opt_in(self):
        text = (ROOT / "strata-src/engine/src/q4lite/sycl/port/q4_main.cpp").read_text()
        self.assertIn("STRATA_Q4_PACK_FORCE", text)
        self.assertIn("STRATA_Q4_NO_PACK", text)

    def test_tp_split_cli_validation(self):
        text = (ROOT / "strata-src/engine/src/q4lite/sycl/port/q4_main.cpp").read_text()
        self.assertIn("--tp and --split are mutually exclusive", text)
        self.assertIn("--device2 must differ from --device", text)


if __name__ == "__main__":
    unittest.main()