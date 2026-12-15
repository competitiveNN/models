"""Env-gated EXL3 stage profiling for Intel XPU. Disabled by default.

``XPU_EXL3_PROFILE=1`` enables it, ``XPU_EXL3_PROFILE_INTERVAL=<calls>``
(default 200) sets the aggregation window and ``XPU_EXL3_PROFILE_TOP=<n>``
(default 4) how many shapes each summary lists. Stage timings use
``torch.xpu.Event`` when that API is available and fall back to host clocks
otherwise; when events are used the call is synchronized once, at the end.

Every hook swallows its own errors: a missing/broken event API degrades to
host timing instead of raising inside the decode path. With profiling off the
only cost is one ``begin_call`` call plus one ``is not None`` test per stage.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque

import torch

ENV_ENABLE = "XPU_EXL3_PROFILE"
ENV_INTERVAL = "XPU_EXL3_PROFILE_INTERVAL"
ENV_TOP = "XPU_EXL3_PROFILE_TOP"

# Stage names are also the reported column order.
STAGES = ("had_in", "gemm", "had_out", "svh")

_TRUE = frozenset({"1", "true", "yes", "on", "y", "t"})
_SAMPLES = 256        # per-shape ring buffer for percentiles
_MAX_SHAPES = 1024
_POOL_MAX = 8

_POOL: list = []
_SHAPES: dict = {}
_CALLS = 0
_FAULTS = 0
_TLS = threading.local()


def _truthy(v: str | None) -> bool:
    return v is not None and v.strip().lower() in _TRUE


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _events_supported() -> bool:
    """True if torch.xpu.Event can be created and queried. Never raises."""
    if not hasattr(torch, "xpu"):
        return False
    try:
        ev = torch.xpu.Event(enable_timing=True)
    except Exception:
        return False
    return callable(getattr(ev, "record", None)) and callable(getattr(ev, "elapsed_time", None))


def _new_event():
    return torch.xpu.Event(enable_timing=True)


def _sync() -> None:
    torch.xpu.synchronize()


# --- logging ---------------------------------------------------------------

_LOGGER = None
_LOGGER_TRIED = False


def _log(msg: str) -> None:
    global _LOGGER, _LOGGER_TRIED
    if not _LOGGER_TRIED:
        _LOGGER_TRIED = True
        try:
            from vllm.logger import init_logger

            _LOGGER = init_logger("xpu_exl3.profiling")
        except Exception:
            _LOGGER = None
    if _LOGGER is not None and _LOGGER.isEnabledFor(20):  # logging.INFO
        _LOGGER.info(msg)
    else:
        print(msg, flush=True)


# --- per-call timer -------------------------------------------------------


class _Call:
    """Timers for one ``ops.exl3_linear`` call; recycled through ``_POOL``."""

    __slots__ = ("key", "use_ev", "_ev", "_hs", "_hms", "_cur", "_t0", "_broken",
                 "cpu_gemm")

    def __init__(self) -> None:
        self.key = (0, 0, 0, 0)
        self.use_ev = False
        self._ev: dict = {}
        self._hs: dict = {}
        self._hms: dict = {}
        self._cur = ""
        self._t0 = 0.0
        self._broken = False
        self.cpu_gemm = 0.0

    def reset(self) -> None:
        self.use_ev = _EVENTS_OK
        self._cur = ""
        self._t0 = 0.0
        self._broken = False
        self.cpu_gemm = 0.0

    # -- event plumbing --
    def _pair(self, name: str) -> list:
        p = self._ev.get(name)
        if p is None:
            p = [None, None]
            self._ev[name] = p
        return p

    def _rec(self, name: str, idx: int) -> None:
        p = self._pair(name)
        ev = p[idx]
        if ev is None:
            ev = _new_event()
            p[idx] = ev
        ev.record()

    # -- call lifecycle --
    def begin(self) -> None:
        try:
            self._t0 = time.perf_counter()
            if self.use_ev:
                self._rec("total", 0)
        except Exception:
            self._broken = True

    def enter(self, name: str) -> None:
        try:
            self._cur = name
            self._hs[name] = time.perf_counter()
            if self.use_ev:
                self._rec(name, 0)
        except Exception:
            self._broken = True

    def leave(self) -> None:
        try:
            name = self._cur
            if not name:
                return
            self._hms[name] = self._hms.get(name, 0.0) + (
                time.perf_counter() - self._hs.get(name, self._t0)
            ) * 1e3
            if self.use_ev:
                self._rec(name, 1)
        except Exception:
            self._broken = True

    def end(self):
        """Returns ``({stage: ms}, total_ms, wall_ms)`` or ``None``."""
        try:
            wall = (time.perf_counter() - self._t0) * 1e3
            if self.use_ev and not self._broken:
                self._rec("total", 1)
                _sync()
                p = self._ev["total"]
                total = p[0].elapsed_time(p[1])
                stages = {
                    n: (self._ev[n][0].elapsed_time(self._ev[n][1])
                        if n in self._ev else 0.0)
                    for n in STAGES
                }
            else:
                total = wall
                stages = {n: self._hms.get(n, 0.0) for n in STAGES}
            return stages, total, wall
        except Exception:
            return None

    def note_gemm_host(self, ms: float) -> None:
        self.cpu_gemm += ms


# --- aggregation ----------------------------------------------------------


class _Agg:
    __slots__ = ("n", "dev", "wall", "st", "mx", "warm", "warm_dev", "cpu_gemm",
                 "cpu_n", "samples")

    def __init__(self) -> None:
        self.n = 0
        self.dev = 0.0
        self.wall = 0.0
        self.st = [0.0] * len(STAGES)
        self.mx = 0.0
        self.warm = 0
        self.warm_dev = 0.0
        self.cpu_gemm = 0.0
        self.cpu_n = 0
        self.samples: deque = deque(maxlen=_SAMPLES)


def _record(call: _Call, stages: dict, total: float, wall: float) -> None:
    global _CALLS
    key = call.key
    agg = _SHAPES.get(key)
    if agg is None:
        if len(_SHAPES) >= _MAX_SHAPES:
            return
        agg = _Agg()
        _SHAPES[key] = agg
        # First sighting of a shape pays the Triton JIT / lazy-init cost.
        agg.warm = 1
        agg.warm_dev = total
        return

    _CALLS += 1
    agg.n += 1
    agg.dev += total
    agg.wall += wall
    agg.mx = max(agg.mx, total)
    for i, name in enumerate(STAGES):
        agg.st[i] += stages.get(name, 0.0)
    cb = call.cpu_gemm
    if cb:
        agg.cpu_gemm += cb
        agg.cpu_n += 1
    agg.samples.append(tuple(stages.get(n, 0.0) for n in STAGES) + (total,))


def _pct(rows: list, q: float) -> float:
    if not rows:
        return 0.0
    return rows[min(len(rows) - 1, int(q * len(rows)))]


# --- faults ---------------------------------------------------------------


def _fault(where: str) -> None:
    global _FAULTS, _EVENTS_OK
    _FAULTS += 1
    if _FAULTS == 1:
        _EVENTS_OK = False
        _log(f"xpu_exl3: profiling fault at {where}; falling back to host timing")


def _current() -> _Call | None:
    return getattr(_TLS, "call", None)


# --- public API -----------------------------------------------------------


def note_gemm_host(ms: float) -> None:
    """Record the host-side cost of the last Triton launch (kernel.py)."""
    call = _current()
    if call is not None:
        try:
            call.note_gemm_host(ms)
        except Exception:
            _fault("note")


def begin_call(M: int, K: int, N: int, groups: int):
    """Start a profiled ``exl3_linear`` call; returns ``None`` when disabled."""
    if not enabled:
        return None
    try:
        call = _POOL.pop() if _POOL else _Call()
        call.reset()
        call.key = (M, K, N, groups)
        _TLS.call = call
        call.begin()
        return call
    except Exception:
        _fault("begin")
        return None


def end_call(call) -> None:
    """Close the call, fold it into the aggregates and recycle the timer."""
    try:
        _TLS.call = None
        res = call.end()
        if res is not None:
            stages, total, wall = res
            _record(call, stages, total, wall)
        else:
            _fault("end")
    except Exception:
        _fault("end")
    finally:
        try:
            call.reset()
            if len(_POOL) < _POOL_MAX:
                _POOL.append(call)
        except Exception:
            pass
        if _CALLS >= _INTERVAL:
            _report()


# --- report ---------------------------------------------------------------


def _fmt(agg: _Agg, key, rank: int) -> str:
    M, K, N, groups = key
    n = max(agg.n, 1)
    dev = agg.dev / n
    st = [s / n for s in agg.st]
    tot = sum(st) or 1.0
    parts = " ".join(
        f"{name} {_ms(v)} {100.0 * v / tot:.0f}%" for name, v in zip(STAGES, st)
    )
    p50 = _pct(sorted(s[-1] for s in agg.samples), 0.5)
    cpu = f" gemm_cpu {_ms(agg.cpu_gemm / max(agg.cpu_n, 1))}ms" if agg.cpu_n else ""
    warm = f" warm {agg.warm}x {_ms(agg.warm_dev)}ms" if agg.warm else ""
    return (
        f"  [{rank}] M={M} K={K} N={N} g={groups} n={agg.n} "
        f"total {_ms(dev)}ms p50 {_ms(p50)} max {_ms(agg.mx)} | {parts} |{cpu} "
        f"wall {_ms(agg.wall / n)}ms{warm}"
    )


def _report() -> None:
    global _CALLS
    _CALLS = 0
    if not _SHAPES:
        return
    rows = sorted(_SHAPES.items(), key=lambda kv: -kv[1].dev)
    rows = [(k, a) for k, a in rows if a.n][:_TOP]
    if not rows:
        return
    lines = [
        f"xpu_exl3: prof {sum(a.n for _, a in rows)}+ calls over "
        f"{len(_SHAPES)} shapes (interval {_INTERVAL}, timing "
        f"{'events' if _EVENTS_OK else 'host'}); top {len(rows)} by device ms"
    ]
    lines += [_fmt(a, k, i) for i, (k, a) in enumerate(rows, 1)]
    _log("\n".join(lines))


def _ms(v: float) -> str:
    return f"{v:.3f}"


# --- module state (read once at import; env must be set before startup) ----


def _reset() -> None:
    _SHAPES.clear()


enabled = _truthy(os.environ.get(ENV_ENABLE))
_INTERVAL = _int_env(ENV_INTERVAL, 200)
_TOP = max(1, _int_env(ENV_TOP, 4))
_EVENTS_OK = _events_supported()

if enabled:
    _log(
        f"xpu_exl3: XPU profiling enabled (interval={_INTERVAL} calls, "
        f"timing={'events' if _EVENTS_OK else 'host'})"
    )