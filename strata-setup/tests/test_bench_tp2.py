import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_trend as bt  # noqa: E402
import vram_balancer as vb  # noqa: E402
import verify_packed_s8 as vps  # noqa: E402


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


class TestPackedS8Verifier(unittest.TestCase):
    """The hardware check that guards the packed-S8 fix (scripts/verify_packed_s8.py)."""

    def test_greedy_ids_are_parsed(self):
        self.assertEqual(vps.greedy_ids("noise\nids: 4 5 31\nmore"), [4, 5, 31])
        self.assertIsNone(vps.greedy_ids("no ids here"))

    def test_packed_flag_only_when_packed(self):
        model = Path("/models/Qwen4-35B-A3B-Compact.strata")
        ple = Path("/models/Qwen4-35B-A3B-PLE-Q4.gguf")
        binary = Path("/opt/strata-q4-lite")
        plain = " ".join(vps.build_command(binary, model, ple, "tp", False, "1,2,3", 8, None))
        packed = " ".join(vps.build_command(binary, model, ple, "tp", True, "1,2,3", 8, None))
        self.assertNotIn("STRATA_Q4_PACK_FORCE", plain)
        self.assertIn("STRATA_Q4_PACK_FORCE=1", packed)
        for cmd in (plain, packed):
            self.assertIn("--tp 2", cmd)
            self.assertIn("--device2 1", cmd)

    def test_split_mode_is_a_layer_split_not_tp(self):
        model = Path("/m/Qwen4-35B-A3B-Compact.strata")
        ple = Path("/m/Qwen4-35B-A3B-PLE-Q4.gguf")
        cmd = " ".join(vps.build_command(Path("/b"), model, ple, "split", False, "1", 4, None))
        self.assertIn("--split 20", cmd)
        self.assertNotIn("--tp", cmd)

    def test_container_runs_through_podman(self):
        cmd = vps.build_command(Path("/b"), Path("/m/a"), Path("/m/b"), "tp", False, "1", 4, "box")
        self.assertEqual(cmd[:3], ["podman", "exec", "box"])

    def test_missing_hardware_skips_instead_of_failing(self):
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_packed_s8.py"), "--binary", "/nonexistent/engine"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("SKIP", proc.stdout)


if __name__ == "__main__":
    unittest.main()