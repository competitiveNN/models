#!/usr/bin/env python3
"""Tests for scripts/gpu_tools.py (xpu-smi resolution)."""

import os
import stat
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_tools  # noqa: E402


def test_env_override_wins(tmp_path, monkeypatch):
    fake = tmp_path / "xpu-smi"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("XPU_SMI", str(fake))
    assert gpu_tools.find_xpu_smi() == str(fake)


def test_env_override_missing_falls_through(tmp_path, monkeypatch):
    monkeypatch.setenv("XPU_SMI", str(tmp_path / "nope"))
    # Should not raise; may return a real tool or None.
    result = gpu_tools.find_xpu_smi()
    assert result is None or Path(result).is_file()


def test_non_executable_candidate_filtered(tmp_path, monkeypatch):
    fake = tmp_path / "xpu-smi"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o644)  # not executable
    monkeypatch.setenv("XPU_SMI", str(fake))
    # env candidate filtered; result must not be the non-executable fake
    assert gpu_tools.find_xpu_smi() != str(fake)


def test_usable_helper_handles_none():
    assert gpu_tools._usable(None) is False


def test_usable_helper_handles_missing_path():
    assert gpu_tools._usable("/definitely/does/not/exist/xpu-smi") is False
