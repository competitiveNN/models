#!/usr/bin/env python3
"""Tests for scripts/json_io.py and the run-artifact readers that use it.

A benchmark run can be killed mid-write, so a truncated report must not take
down the tool that consumes it.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import json_io  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestJsonIo(unittest.TestCase):
    def test_load_json_valid(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text('{"a": 1}')
            self.assertEqual(json_io.load_json(p), {"a": 1})

    def test_load_json_missing_returns_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(json_io.load_json(Path(d) / "nope.json"))
            self.assertEqual(json_io.load_json(Path(d) / "nope.json", default={}), {})

    def test_load_json_malformed_returns_default(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text('{"a": 1')  # truncated
            self.assertIsNone(json_io.load_json(p))
            self.assertEqual(json_io.load_json(p, default={}), {})

    def test_load_jsonl_skips_blank_and_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text('{"i": 1}\n\n{"i": 2}\n{"i":\n{"i": 4}\n')
            self.assertEqual(json_io.load_jsonl(p), [{"i": 1}, {"i": 2}, {"i": 4}])

    def test_load_jsonl_missing_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(json_io.load_jsonl(Path(d) / "nope.jsonl"), [])


class TestArtifactReaders(unittest.TestCase):
    def test_deployed_defaults_skips_malformed_summary_lines(self):
        mod = _load(SCRIPTS_DIR / "check_deployed_defaults.py", "check_deployed_defaults")
        with tempfile.TemporaryDirectory() as d:
            summary = Path(d) / "sweep-summary.jsonl"
            summary.write_text('{"tag": "a"}\n{"tag":\n{"tag": "b"}\n')
            original = mod.SUMMARY
            mod.SUMMARY = summary
            try:
                entries = mod.load_entries()
            finally:
                mod.SUMMARY = original
            self.assertEqual([e.get("tag") for e in entries], ["a", "b"])

    def test_variance_ci_tolerates_malformed_summary(self):
        mod = _load(SCRIPTS_DIR / "compute_variance_ci.py", "compute_variance_ci")
        with tempfile.TemporaryDirectory() as d:
            summary = Path(d) / "sweep-summary.jsonl"
            summary.write_text('{"tag": "a", "per_run_decode": [1, 2, 3]}\n{"tag":\n')
            original_summary, original_argv = mod.SUMMARY, sys.argv
            mod.SUMMARY = summary
            sys.argv = ["compute_variance_ci.py", "--json-out", str(Path(d) / "out.json")]
            try:
                rc = mod.main()
            finally:
                mod.SUMMARY, sys.argv = original_summary, original_argv
            self.assertEqual(rc, 0)
            out = json.loads((Path(d) / "out.json").read_text())
            self.assertEqual([r["tag"] for r in out], ["a"])

    def test_bench_automation_load_results_tolerates_truncated_file(self):
        mod = _load(SCRIPTS_DIR / "bench-automation.py", "bench_automation")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bench-results.json"
            p.write_text('{"benchmarks": {')
            self.assertIsNone(mod.load_results(p))

    def test_perf_monitor_baseline_tolerates_truncated_file(self):
        mod = _load(SCRIPTS_DIR / "advanced" / "performance_regression_monitor.py",
                    "performance_regression_monitor")
        with tempfile.TemporaryDirectory() as d:
            baseline = Path(d) / "performance_baseline.json"
            baseline.write_text('{"decode_tok_s": 40')
            original = mod.BASELINE_FILE
            mod.BASELINE_FILE = str(baseline)
            try:
                self.assertEqual(mod.load_baseline(), {})
            finally:
                mod.BASELINE_FILE = original

    def test_optimizers_report_a_malformed_config(self):
        for name, fn in (("kernel_fusion_optimizer.py", "optimize_kernel_fusion"),
                         ("tp2_asymmetric_optimizer.py", "optimize_config")):
            mod = _load(SCRIPTS_DIR / name, name.replace(".py", ""))
            with tempfile.TemporaryDirectory() as d:
                cfg = Path(d) / "config.json"
                cfg.write_text("{ not json")
                original = mod.CONFIG_PATH
                mod.CONFIG_PATH = cfg
                try:
                    getattr(mod, fn)()  # must not raise
                finally:
                    mod.CONFIG_PATH = original

    def test_expert_cache_tuner_survives_a_malformed_config(self):
        mod = _load(SCRIPTS_DIR / "b580_expert_cache_tuner.py", "b580_expert_cache_tuner")
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "configs").mkdir()
            (Path(d) / "configs" / "strata-swift-iq3_xxs-2gpu-kernel-fused-max.json").write_text("{ not json")
            import os
            os.chdir(d)
            try:
                mod.optimize_profile()  # must not raise
            finally:
                os.chdir(cwd)

    def test_final_optimization_validator_reports_a_missing_summary(self):
        mod = _load(SCRIPTS_DIR / "final_optimization_validator.py", "final_optimization_validator")
        with tempfile.TemporaryDirectory() as d:
            original = mod.SUMMARY_PATH
            mod.SUMMARY_PATH = Path(d) / "missing.json"
            try:
                self.assertEqual(mod.validate_artifacts(), 1)
            finally:
                mod.SUMMARY_PATH = original


class TestCliErrorPaths(unittest.TestCase):
    def test_sweep_plan_rejects_malformed_knobs(self):
        with tempfile.TemporaryDirectory() as d:
            knobs = Path(d) / "knobs.json"
            knobs.write_text("{ not json")
            r = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "sweep_plan.py"),
                 "--knobs", str(knobs), "--output", str(Path(d) / "plan.json")],
                capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("cannot read knob file", r.stderr)

    def test_prod_sweep_rejects_malformed_variants(self):
        with tempfile.TemporaryDirectory() as d:
            variants = Path(d) / "variants.json"
            variants.write_text("{ not json")
            r = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "prod" / "sweep.py"),
                 "--variants", str(variants)],
                capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("variants file must be a list of objects", r.stderr)

    def test_tdr_safe_config_rejects_malformed_template(self):
        with tempfile.TemporaryDirectory() as d:
            tpl = Path(d) / "tpl.json"
            tpl.write_text("{ not json")
            r = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "tdr_safe_config.py"),
                 "--template", str(tpl)],
                capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("not a JSON object", r.stderr)


if __name__ == "__main__":
    unittest.main()
