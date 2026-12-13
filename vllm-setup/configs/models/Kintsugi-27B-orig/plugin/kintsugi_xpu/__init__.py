"""Kintsugi-27B Escha W2 quantization support for vLLM on Intel XPU.

Discovered through the ``vllm.general_plugins`` entry point; calls
:func:`register` to make ``quant_method: "kintsugi"`` checkpoints loadable.
"""

from __future__ import annotations

__version__ = "1.0.0"

_REGISTERED = False


def register() -> None:
    """Register the Kintsugi quantization method with vLLM. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    from kintsugi_xpu import config as _config  # noqa: F401
    _REGISTERED = True


__all__ = ["register", "__version__"]
