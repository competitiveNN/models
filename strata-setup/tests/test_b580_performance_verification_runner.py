#!/usr/bin/env python3
"""Tests for scripts/b580_performance_verification_runner.py (no fabricated metrics)."""

import importlib.util
import json
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "b580_performance_verification_runner.py"
AUDIT = Path(__file__).resolve().parents[1] / "scripts" / "strata_regression_audit.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_fabricated_metrics_in_source():
    src = SCRIPT.read_text()
    for bad in ("48.2", "2150.4", "99.1"):
        assert bad not in src, f"fabricated metric {bad} leaked into runner"


def test_unreachable_returns_exit_2_and_unverified(tmp_path):
    runner = _load("b580_perf_verify", SCRIPT)
    out = tmp_path / "report.json"
    rc = runner.run_verification(
        "http://127.0.0.1:59999/v1/chat/completions", str(out), 2.0, 50.0, 2000.0, 100,
    )
    assert rc == 2
    data = json.loads(out.read_text())
    assert data["status"] == "unverified"
    assert data["measured_metrics"] is None
    assert data["reason"]


def test_measured_pass_returns_exit_0(tmp_path, monkeypatch):
    runner = _load("b580_perf_verify2", SCRIPT)
    audit = runner.audit

    def fake_decode(url, timeout):
        return {"success": True, "decode_tok_s": 60.0, "completion_tokens": 5,
                "coherence_pass": True}

    def fake_prefill(url, timeout, prompt_chars):
        return {"success": True, "prompt_tok_s": 2500.0, "prompt_tokens": 100,
                "coherence_pass": True, "prompt_chars": prompt_chars}

    monkeypatch.setattr(audit, "measure_decode", fake_decode)
    monkeypatch.setattr(audit, "measure_64k_prefill", fake_prefill)

    out = tmp_path / "report.json"
    rc = runner.run_verification("http://x", str(out), 2.0, 50.0, 2000.0, 100)
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["status"] == "verified"
    assert data["measured_metrics"]["pcie_bandwidth_utilization_pct"] is None
    assert data["gates"]["decode_passed"] is True
    assert data["gates"]["prefill64k_passed"] is True
    assert data["gates"]["coherence_passed"] is True


def test_measured_fail_returns_exit_1(tmp_path, monkeypatch):
    runner = _load("b580_perf_verify3", SCRIPT)
    audit = runner.audit

    def fake_decode(url, timeout):
        return {"success": True, "decode_tok_s": 10.0, "completion_tokens": 5,
                "coherence_pass": True}

    def fake_prefill(url, timeout, prompt_chars):
        return {"success": True, "prompt_tok_s": 100.0, "prompt_tokens": 100,
                "coherence_pass": True, "prompt_chars": prompt_chars}

    monkeypatch.setattr(audit, "measure_decode", fake_decode)
    monkeypatch.setattr(audit, "measure_64k_prefill", fake_prefill)

    out = tmp_path / "report.json"
    rc = runner.run_verification("http://x", str(out), 2.0, 50.0, 2000.0, 100)
    assert rc == 1
    data = json.loads(out.read_text())
    assert data["status"] == "failed"
