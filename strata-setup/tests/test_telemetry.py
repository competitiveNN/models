import importlib.util
import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import b580_telemetry  # noqa: E402
import gpu_tools  # noqa: E402

TestTele = b580_telemetry


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestB580Telemetry(unittest.TestCase):
    def test_probe_telemetry_structure(self):
        data = TestTele.probe_telemetry()
        self.assertIn("status", data)
        self.assertIn("sys_drm", data)
        self.assertIn("level_zero", data)

    def test_read_text_handles_missing_and_error(self):
        self.assertIsNone(TestTele._read_text(Path("/does/not/exist/vendor")))

        class Boom(Path):
            def read_text(self):
                raise OSError("boom")

        self.assertIsNone(TestTele._read_text(Boom("/x")))

    def test_missing_xpu_smi_is_reported_not_silent(self):
        """A missing tool must be named, not reported as a healthy probe."""
        original = TestTele.find_xpu_smi
        try:
            TestTele.find_xpu_smi = lambda: None
            data = TestTele.probe_telemetry()
        finally:
            TestTele.find_xpu_smi = original
        self.assertIsNone(data["xpu_smi"])
        self.assertIn("xpu-smi", data["xpu_smi_error"])

    def test_level_zero_detection_is_a_bool(self):
        self.assertIsInstance(TestTele.level_zero_present(), bool)


class TestGpuTools(unittest.TestCase):
    def test_xpu_smi_env_override(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "xpu-smi"
            fake.write_text("#!/bin/sh\n")
            fake.chmod(0o755)
            import os

            old = os.environ.get("XPU_SMI")
            os.environ["XPU_SMI"] = str(fake)
            try:
                self.assertEqual(gpu_tools.find_xpu_smi(), str(fake))
            finally:
                if old is None:
                    os.environ.pop("XPU_SMI", None)
                else:
                    os.environ["XPU_SMI"] = old

    def test_finds_a_runnable_tool_or_none(self):
        found = gpu_tools.find_xpu_smi()
        self.assertTrue(found is None or Path(found).is_file())


class TestProfilingTelemetryCollection(unittest.TestCase):
    def test_gpu_query_failure_is_reported(self):
        pt = _load(SCRIPTS_DIR / "advanced" / "profiling_telemetry.py", "profiling_telemetry")
        original = pt.find_xpu_smi
        try:
            pt.find_xpu_smi = lambda: None
            sample = pt.ProfilingTelemetry(history_dir="/tmp/profiling_history_test").collect_sample()
        finally:
            pt.find_xpu_smi = original
        for dev in ("gpu_0", "gpu_1"):
            self.assertIn(dev, sample)
            self.assertEqual(sample[dev]["error"], "xpu_smi_not_found")


if __name__ == "__main__":
    unittest.main()
