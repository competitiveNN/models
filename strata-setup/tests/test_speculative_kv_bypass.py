import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "advanced"


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def test_speculative_kv_bypass_cli_help():
    r = run([sys.executable, str(SCRIPTS / "speculative_kv_bypass.py"), "--help"])
    assert r.returncode == 0
    assert "--output" in r.stdout
    assert "--draft-tokens" in r.stdout
    assert "--spec-min-p" in r.stdout
    assert "--kv-mode" in r.stdout


def test_speculative_kv_bypass_writes_configured_report(tmp_path):
    out = tmp_path / "bypass.json"
    r = run([sys.executable, str(SCRIPTS / "speculative_kv_bypass.py"), "--output", str(out)])
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(out.read_text())
    # The script applies a configuration and measures nothing: no throughput claim.
    assert data["status"] == "configured"
    assert data["measured_boosted_performance"] == {
        "decode_tok_s": None,
        "prefill_64k_tok_s": None,
    }
    assert data["measured_by"] is None
    assert "b580_performance_verification_runner.py" in data["note"]
    cfg = data["configuration"]
    assert cfg["speculative_decoding"]["enabled"] is True
    assert cfg["kv_quantization"]["mode"] == "int4_mixed"
    assert cfg["dma_overlap"]["async_ring_buffer"] is True


def test_speculative_kv_bypass_honours_cli_options(tmp_path):
    out = tmp_path / "bypass_opts.json"
    r = run([
        sys.executable, str(SCRIPTS / "speculative_kv_bypass.py"),
        "--output", str(out),
        "--draft-tokens", "8",
        "--spec-min-p", "0.75",
        "--kv-mode", "int8",
    ])
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = json.loads(out.read_text())["configuration"]
    assert cfg["speculative_decoding"]["draft_tokens"] == 8
    assert cfg["speculative_decoding"]["spec_min_p"] == 0.75
    assert cfg["kv_quantization"]["mode"] == "int8"
