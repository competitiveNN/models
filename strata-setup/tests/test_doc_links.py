#!/usr/bin/env python3
"""Every documentation cross-reference must resolve.

Docs are merged and retired as the project moves on; a link left pointing at a
deleted file is a silent trap for the next reader (and for agents that follow
the references). The merged/removed table in docs/README.md is history and is
exempt: it names files on purpose.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)#]+?)(?:#[^)]*)?\)")
INLINE_RE = re.compile(r"`(docs/[A-Za-z0-9_.-]+\.md)`")

# docs/README.md documents retired files in its merge table; those names are
# historical records, not live links.
HISTORY_TABLE = re.compile(r"^\|\s*docs/[A-Za-z0-9_.-]+\.md\s*\|", re.MULTILINE)


def _markdown_files() -> list[Path]:
    return sorted(DOCS.glob("*.md")) + sorted(ROOT.glob("*.md"))


def _targets(path: Path) -> set[str]:
    text = path.read_text()
    if path == DOCS / "README.md":
        text = HISTORY_TABLE.sub("", text)
    out = set(LINK_RE.findall(text)) | set(INLINE_RE.findall(text))
    return {t for t in out if not t.startswith(("http://", "https://", "mailto:"))}


@pytest.mark.parametrize("path", _markdown_files(), ids=lambda p: p.name)
def test_doc_references_resolve(path: Path):
    missing = []
    for target in sorted(_targets(path)):
        candidate = (path.parent / target).resolve()
        if not candidate.exists():
            candidate = (ROOT / target).resolve()
        if not candidate.exists():
            missing.append(target)
    assert not missing, f"{path.name} references missing files: {missing}"
