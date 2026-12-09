#!/usr/bin/env python3
"""Guard against fabricated performance claims re-entering the tree.

These checks are the regression wall for the fabrication purge: a report may
only claim a status it earned from real evidence, and throughput/VRAM numbers
may only come from a measurement source.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FABRICATED_LITERALS = ("52.4", "2180.0", "89.1", "5320", "3665", "4808")
UNSOUGHT_STATUSES = ('"HEALTHY"', '"COMPLETE_AND_VERIFIED"')
STALE_TP2_CLAIMS = (
    "TP=2 remains unported",
    "TP=2 not viable",
    "TP=2 not portable",
    "remains unported in the SYCL engine",
    "Missing SYCL Tensor Parallelism",
    "TP=2 is not a selectable mode",
    "has no tensor-parallel primitives",
)
# Numbers once claimed as "measured" in the retired Qwen3.8 Flash launcher's
# header (2026-11-29) but present in no measurement artifact; B580 has no
# Level-Zero P2P, so any P2P-accelerated cross-GPU claim is impossible a
# priori. The launcher is gone; these literals must not re-enter anywhere.
FABRICATED_SHELL_CLAIMS = (
    "2,145",
    "2145",
    "54.2 tok/s",
    "P2P ring-reduce",
    "ring-reduce weights",
)


def _tracked_files(*paths: str) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", *paths], cwd=ROOT, text=True, capture_output=True, check=False,
    )
    # Skip tracked-but-deleted files (an unstaged rm) so a removal in flight
    # cannot turn this guard into a spurious failure.
    return [ROOT / p for p in out.stdout.split("\n") if p and (ROOT / p).exists()]


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


@pytest.mark.parametrize("path", _tracked_files("scripts"), ids=_rel)
def test_script_has_no_fabricated_literals(path: Path):
    src = path.read_text()
    for literal in FABRICATED_LITERALS:
        assert literal not in src, f"{_rel(path)}: fabricated metric {literal} leaked back in"


@pytest.mark.parametrize("path", _tracked_files("scripts"), ids=_rel)
def test_script_has_no_unearned_status_payloads(path: Path):
    src = path.read_text()
    for status in UNSOUGHT_STATUSES:
        assert status not in src, f"{_rel(path)}: unearned status payload {status} leaked back in"


@pytest.mark.parametrize("path", _tracked_files("scripts"), ids=_rel)
def test_script_no_hardcoded_measured_metric(path: Path):
    src = path.read_text()
    match = re.search(
        r'"(?!(?:min|max|target)_)([a-z_]*measured[a-z_]*|[a-z_]*tok_s[a-z_]*)"\s*:\s*[0-9]', src)
    assert match is None, f"{_rel(path)}: hardcoded metric {match.group(0)} leaked back in"


@pytest.mark.parametrize("path", _tracked_files("runs"), ids=_rel)
def test_report_artifacts_have_no_fabricated_literals(path: Path):
    if path.suffix not in (".json", ".jsonl"):
        pytest.skip("not a report artifact")
    text = path.read_text()
    for literal in FABRICATED_LITERALS:
        assert literal not in text, f"{_rel(path)}: fabricated metric {literal} retained"


@pytest.mark.parametrize("path", _tracked_files("docs"), ids=_rel)
def test_docs_have_no_forged_claim_pair(path: Path):
    if path.suffix != ".md":
        pytest.skip("not a doc")
    text = path.read_text()
    if "52.4" in text and "2180.0" in text:
        pytest.fail(f"{_rel(path)}: forged 52.4 decode / 2180.0 prefill claim pair retained")


@pytest.mark.parametrize("path", _tracked_files("docs"), ids=_rel)
def test_docs_have_no_stale_tp2_claims(path: Path):
    if path.suffix != ".md":
        pytest.skip("not a doc")
    text = path.read_text()
    for phrase in STALE_TP2_CLAIMS:
        assert phrase not in text, f"{_rel(path)}: stale claim '{phrase}' retained"


@pytest.mark.parametrize("path", _tracked_files("scripts"), ids=_rel)
def test_script_has_no_forged_shell_claims(path: Path):
    """No script may repeat the 2026-11-29 fabricated shell metrics.

    B580 exposes no Level-Zero P2P, so cross-GPU speedups framed as
    P2P/ring-reduce accelerations are impossible, and ~2145 tok/s prefill /
    54.2 tok/s decode appear in no measured artifact (64k prefill ceiling is
    ~1000-1212 tok/s per docs/status.md).
    """
    src = path.read_text()
    for phrase in FABRICATED_SHELL_CLAIMS:
        assert phrase not in src, f"{_rel(path)}: forged shell claim '{phrase}' retained"


@pytest.mark.parametrize("path", _tracked_files("scripts"), ids=_rel)
def test_shell_help_only_advertises_parsed_flags(path: Path):
    """Every flag in a shell script's help text must be handled by its parser.

    A documented but unimplemented flag makes the script exit 1 for a reader
    who followed its own help output.
    """
    src = path.read_text()
    if "cat <<'EOF'" not in src or "while [ $# -gt 0 ]" not in src:
        pytest.skip("no help/parser block")
    help_block = src.split("cat <<'EOF'", 1)[1].split("\nEOF", 1)[0]
    parser_block = src.split("while [ $# -gt 0 ]", 1)[1].split("\nesac", 1)[0]
    advertised = set(re.findall(r"^\s+(--[a-z0-9-]+)", help_block, re.MULTILINE))
    # "--image-type custom|ghcr" documents an argument, not a mode-ish flag.
    advertised.discard("--image-type")
    missing = sorted(
        f for f in advertised
        if not re.search(re.escape(f) + r'(\||"|\))', parser_block))
    assert not missing, f"{_rel(path)}: help advertises unhandled flags: {missing}"