# Intel Arc B580 — real-engine validation status

_Last updated 2026-12-18. Figures come from measured engine runs; per-run breakdown and
reproduction commands: `QWEN4_35B_B580_RESULTS.md` (Qwen4-35B-A3B, SYCL AOT) and
`runs/` artifacts. Pre-fix history is summarised in §History._

**Hardware:** 2× Intel Arc Pro B580 (12 GiB each, ~11.93 GiB usable), PCIe 4.0 x8 (dev0) / x4
(dev1), Core Ultra 7 265KF, 64 GB DDR5
**Software:** Strata SYCL AOT (`strata-q4-lite`, `bmg_g21`), Level-Zero, oneAPI 2026.2
**Models:** Qwen4-35B-A3B (Compact/Balanced/Ultra + MTP + PLE-Q4 + Vision); Swift-Qwen3.8-Flash-Next IQ3_XXS (48 layers)

## Executive summary

Real-engine inference runs on 1 and 2 GPUs, is lossless under layer split, TP=2 and MTP, and the
2× B580 topology (asymmetric x8/x4, no P2P) — not the software — sets the throughput ceiling.

| Metric | Target | Measured | Status |
|---|---|---|---|
| Decode (1×B580, Qwen4-35B Compact ctx64/256) | ≥ 50 tok/s | 52.75 / 55.39 tok/s | PASS |
| Decode (2×B580 split 20) | ≥ 45 tok/s | 48.68 / 49.15 tok/s | PASS |
| Decode (2×B580 TP=2) | — | 36.94 / 37.43 tok/s | VRAM-capacity mode |
| Prefill (2×B580 split 20, ctx256) | ≥ 90 tok/s | 91.5 tok/s | PASS |
| 64k prefill (IQ3_XXS 72B, PP=2) | ≥ 1400 tok/s | ~1000–1212 tok/s | FAIL (bandwidth-bound) |
| Losslessness (split / TP=2 / MTP) | exact tokens | PASS | PASS |
| Verify-window stability | no device loss | 5 s TDR limit; mitigations in `tdr-mitigation.md` | PARTIAL |

### 2026-12-18 update (Qwen4-35B prefill/decode ceiling, G0)

CLI bench (not HTTP) on the 2× B580, Compact split20, ctx 8192: prefill **~520–528 tok/s**,
decode **~54 tok/s** (see `G0_ROOFLINE_QWEN4_PREFILL.md`, `runs/bench-qwen4-*.json`). The 4000
tok/s prefill target is unreachable by configuration — ~7.6× short, multi-bottleneck
(MoE 22%, attention 21%, GDN 31%, hyper-connections 16% of prefill), with routed experts
~20× off their compute roofline (underfilled grouped-expert tiles). `xmxmon` shows decode is
latency-bound, not DRAM-bandwidth-bound (mean ~20 GB/s, GPU_BUSY ~30%). The Balanced repack is
slower single-GPU and has the opposite chunk optimum (smaller is faster) because it keeps
~11.5 GiB of experts in host RAM streamed over PCIe. No G3 claim.

MTP (`--mtp ... --spec 2`) adds 1.56× (1-GPU) / 1.69× (2-GPU split) and stays lossless.

The Qwen4-35B build is served over the OpenAI API by the engine's own server mode
(`strata-q4-lite --serve`): `./run-qwen4-35b-2gpu.sh --mode split|tp|single`
(strata-src/terminal/serve/server.py wraps the engine). Measured through HTTP on
2× B580 (layer split 20): 47.6 tok/s decode, 111 tok/s prefill. The context
window is 256k by default (`--ctx 64k` for less); at 256k the KV state is
resident on both cards (10.15 / 9.92 of 11.93 GiB) and a 10.6k-token prompt
prefills at 338 tok/s.

### 2026-12-19 update (tooling/infra; no throughput change)

- build-prof profiler FIXED: the engine stream is now created with a profiling-enabled
  queue under STRATA_SY_PROFILE (cuda_runtime.h cudaStreamCreate), so per-kernel SYCL
  profiling works (was ~8920 failed profiling-info / zero times). Now attributes decode
  and prefill per kernel. No throughput change.
- STRATA_Q4_FUSED gate fixed to be value-based (=0 now truly disables fused; previously
  getenv!=nullptr so =0 still enabled it).
- The hand-written moe_experts_fused kernel DEADLOCKS on Level Zero (gdb: main thread
  blocked in a Level Zero USM memcpy after all 40 layer launches; not a launch-count or
  bandwidth issue; USM scratch did not fix). Reverted to a disabled stub; the gate falls
  through to the working non-blocking moe_gu+moe_act+moe_dn path (~61 tok/s decode
  ctx64/gen255). Fused is NOT re-enabled until an on-device trace fixes the deadlock.
- Committed locally as e4713ed574. Push blocked: origin is HTTPS (github.com/Niko1221/
  Strata) and `git push` cannot read credentials (terminal prompts disabled) — external
  blocker, not retried blindly.

## Why prefill is not the only limit

Prefill on the 2× PP=2 path rests on 3 qualifying samples; the 64k figure (~1000–1212 tok/s) is
bounded by the x4 inter-stage link (~7 GB/s sustained), not by PCIe-in general — see
`prefill-ceiling.md`. Decode on the IQ3_XXS model measured 42.1 tok/s median (2-GPU `miss108`)
and 35.2 tok/s (1-GPU) over 284 requests.

## TDR failure mode

The 5 s Xe job timeout (`job_timeout_ms=5000`, root-owned sysfs) is the dominant cause of hard
failures; it fires during window sync (`queues_wait_and_throw`) at head sampling, after the GPU
runs kernels > 5 s without yielding.

| Component | Value | Impact |
|---|---|---|
| `job_timeout_ms` | 5000 ms (default, root-only) | GPU context killed after 5 s |
| Strata verify window (48 layers) | ~4400–6500 ms | Exceeds TDR → `DEVICE_LOST` (Level-Zero error 20) |

Mitigations and the remaining gap: `tdr-mitigation.md`. Raising the timeout needs root and is
capped by `job_timeout_max` (10000).

## Flag hygiene

`docs/B580_CEILING_AUDIT.md` records the flags that are absent from the shipped engine binary
(12 removed: `STRATA_ADAPT_ASYNC`, `STRATA_CKPT_ASYNC`, `STRATA_CKPT_GATHER`, `STRATA_GDN_TC`,
`STRATA_KVA`, `STRATA_PARK_ASYNC`, `STRATA_PLE_AUTO_RAM`, `STRATA_PREFILL_FUSED`,
`STRATA_PREFILL_LAYER_MAJOR`, `STRATA_SPLIT_OVERLAP`, `STRATA_SPLIT_WAIT_MS`,
`STRATA_VERIFY_DRAIN_TIMEOUT_MS`). 18 verified-in-binary flags remain wired in
`run-qwen4-35b-2gpu.sh`; `scripts/audit_env_flags.py` audits their source presence.

## History (corrections)

- Earlier notes said inference was "BLOCKED" and that dual-GPU runs achieved 0.0 tok/s: wrong.
  Real 1-GPU is 35.2 tok/s decode / 643.9 tok/s prefill (284 reqs, IQ3_XXS); real 2-GPU reached
  42.1 tok/s decode median with hundreds of requests per session.
- `STRATA_VERIFY_STEPPED=1` (20.3 tok/s) was a regression, not the best mode.
- "TP=2 is unavailable in the SYCL engine" was true until 2026-12-06 and is now obsolete: the port
  implements `--tp 2 --device2 1` with expert sharding and host-staged all-reduce, verified lossless.
- The "5000+ tok/s prefill / 80+ tok/s decode" claim belongs to `nicejunjie/Strata-rdna3` on 2×
  AMD RX 7900 XTX and does not transfer to this rig (`PERFORMANCE_CLAIM_VERIFICATION.md`).

## Patches applied (diagnostics + reliability)

| File | Change |
|---|---|
| `sycl/serve/strata-sycl.sh` | env propagation: pass explicit `0` values, skip only empty |
| `serve/server.py` | `_raise_if_fatal_gpu`: map DEVICE_LOST/device lost/level_zero → 503 |
| `sycl/src/core/verify.cpp` | try/catch around `queues_wait_and_throw`, `record_window`; `queue_wait_diag` rewrite |

The SYCL port's local patches (CLI flags, split/TP/MTP, packed-S8 fix, PCIe micro-benchmark) are
listed in `QWEN4_35B_B580_RESULTS.md` §"Local patches to `port/`".
