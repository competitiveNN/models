"""Tests for the native production deployment kit (no GPU required)."""
import json
import os
import re
import stat
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "scripts" / "prod"


class TestProdScripts(unittest.TestCase):
    def test_scripts_exist_and_executable(self):
        for name in ["env.sh", "bench.py", "gpu-matrix.sh"]:
            p = PROD / name
            self.assertTrue(p.is_file(), name)
            mode = p.stat().st_mode
            if name != "env.sh":
                self.assertTrue(mode & stat.S_IXUSR, f"{name} not executable")

    def test_shell_syntax(self):
        for name in ["env.sh", "gpu-matrix.sh"]:
            r = subprocess.run(["bash", "-n", str(PROD / name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")

    def test_bench_help(self):
        r = subprocess.run(["python3", str(PROD / "bench.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--min-decode", r.stdout)

    def test_gpu_matrix_rejects_unknown_option(self):
        """The matrix harness must fail fast on a bad flag, not silently run."""
        env = dict(os.environ, REPO_ROOT="/tmp/repo", STRATA_SRC="/tmp/src")
        r = subprocess.run(["bash", str(PROD / "gpu-matrix.sh"), "--bogus"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("unknown option", r.stderr)

    def test_sweep_help(self):
        r = subprocess.run(["python3", str(PROD / "sweep.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--variants", r.stdout)

    def test_env_sets_required_runtime_vars(self):
        r = subprocess.run(
            ["bash", "-c", f"source {PROD / 'env.sh'}; echo $ONEAPI_DEVICE_SELECTOR; echo $IGC_EnableGEPSimplification"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("level_zero:0", r.stdout)
        self.assertIn("0", r.stdout)


if __name__ == "__main__":
    unittest.main()