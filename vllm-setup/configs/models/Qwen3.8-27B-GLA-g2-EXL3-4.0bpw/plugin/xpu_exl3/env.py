"""Environment variable reader for xpu_exl3."""

from __future__ import annotations

import os


def getenv(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)
