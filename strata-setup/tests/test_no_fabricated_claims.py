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


def _tracked_files(*paths: str) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", *paths], cwd=ROOT, text=True, capture_output=True, check=False,
    )
    return [ROOT / p for p in out.stdout.split("\n") if p]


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