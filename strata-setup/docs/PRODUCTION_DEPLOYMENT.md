# Production Deployment — Strata on 2× Intel Arc B580 (native host)

This kit replaces the container workflow (podman storage on this host is
broken and the engine images were pruned). The engine runs **natively on the
host** with the oneAPI runtime staged under
`/var/home/fra/.local/lib/strata-runtime`, supervised by `systemd --user`.

## Layout

| Path | Purpose |
|---|---|
| `scripts/prod/env.sh` | runtime env (LD_LIBRARY_PATH, device selector, IGC fix) |
| `scripts/prod/preflight.sh` | GPU/PCIe/TDR/model checks, JSON report |
| `scripts/prod/deploy.sh` | generate config, start/stop/status via systemd |
| `scripts/prod/bench.py` | OpenAI-endpoint benchmark with coherence gate + floors |
| `scripts/prod/gpu-matrix.sh` | 1-GPU vs 2-GPU (PP=2) comparison |
| `scripts/prod/sweep.py` | sequential config sweep (decode/prefill medians) |
| `scripts/prod/strata-prod.service` | reference systemd unit |
| `runs/prod/config.json` | generated engine config (gitignored) |

## Host requirements

- Fedora 45 host, kernel 7.2.x, `intel-compute-runtime` /
  `intel-level-zero` / `intel-igc` installed (verified: L0 1.33.1, driver
  26.35.39758, IGC 2.41.9).
- `/dev/dri/renderD128` + `renderD129` accessible by the service user.
- oneAPI 2026.2 runtime libs staged once (see `scripts/prod/env.sh`).
- Model: `Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS),
  pack `Strata-data/packs/swift-iq3_xxs`, MTP head `Strata-data/mtp/rt`.

## Usage (on the host, e.g. via `flatpak-spawn --host`)

```bash
cd /var/home/fra/dev/models/strata-setup
./scripts/prod/preflight.sh            # JSON; "ok": true required
./scripts/prod/deploy.sh start --bench # unit strata-prod, port 1235
./scripts/prod/deploy.sh status
journalctl --user -u strata-prod -f
./scripts/prod/deploy.sh stop
./scripts/prod/gpu-matrix.sh --runs 3  # 1gpu vs 2gpu-pp2
```

## Configuration (measured winner on this host)

Derived from the historical `miss108` winner (`strata-swift-iq3_xxs-2gpu-miss108.json`)
and re-tuned with `scripts/prod/sweep.py`:

`SPEC=4`, `EXPERT_CACHE=auto`, `POOL_WORKERS=4`, `PREFILL_MMQ=0`, `--prefill 1`,
`--kv int8`, `--max-context 65536`, `--vram-reserve-mib 512`,
`--expert-cache-per-layer`, `--stream-experts`, layer split over both cards,
`STRATA_SPLIT_GROUPS=2`, `STRATA_SPLIT_MISS_MS=108`, **`STRATA_SPLIT_HEADROOM=0`**
(K=26, +15% decode over the K=28 default in the sweep), `STRATA_VERIFY_NO_HOST=0`,
`STRATA_VERIFY_DEVICE_PLAN=0`, `STRATA_WINDOW_SYNC=0`, `STRATA_COPY_ENGINE=0`,
`STRATA_VERIFY_STEPPED=0`.

Measured with `scripts/prod/sweep.py --runs 3` (2×B580, IQ3_XXS, 200-token decode):

| variant | decode tok/s | prefill tok/s |
|---|---|---|
| base (K=28) | 29.3 | 34.1 |
| **headroom0 (K=26)** | **33.8** | **36.6** |
| prefill-mmq1 | 24.7 | 23.7 |
| split-groups1 | 30.7 | 26.5 |
| miss-ms54 | 17.9 | 18.7 |
| reserve768 | 27.1 | 24.4 |

Tuning knobs are environment overrides read by `deploy.sh` (`EXPERT_CACHE`,
`PREFILL`, `MAX_CONTEXT`, `POOL_WORKERS`, `VRAM_RESERVE`, `SPLIT_GROUPS`,
`SPLIT_MISS_MS`, `STRATA_SPLIT_HEADROOM`, `STRATA_VERIFY_EAGER`,
`STRATA_VERIFY_STEPPED`).

## Backend note (Level Zero vs OpenCL)

Level Zero is the working backend. It needs `libumf.so.1` on the library path:
the staged runtime must contain `oneapi/umf/1.2/lib` (package
`intel-oneapi-umf-1.2`). Without it the UR Level-Zero adapter fails to load
and the engine reports the misleading `No device of requested type available`.
Diagnose with `UR_LOG_LOADER=level:debug` (it prints
`failed to load adapter ... libumf.so.1: cannot open shared object file`).

The OpenCL backend also enumerates both cards, but it has no
`ext_intel_free_memory` and no SYCL command-graph capture: a layer split then
fails with `expert cache: no room` / `opencl backend failed with error: 4`, and
generation fails with `verify: begin capture failed`. `BACKEND=opencl` is kept
only as a diagnostic path.

## Measured results (2×B580, IQ3_XXS, native host, Level Zero)

`scripts/prod/gpu-matrix.sh --runs 3` (12 requests per mode, 200-token decodes):

| mode | decode tok/s (median) | decode range | prefill tok/s | errors |
|---|---|---|---|---|
| 1 GPU | 22.2 | 7.2 – 27.9 | 41.7 | 3 (`#879` non-finite logits) |
| **2 GPU PP=2** | **31.5** | 19.2 – 48.2 | 38.4 | 0 |

PP=2 is **1.42× the decode throughput** of one card; prefill is 0.92× (the
layer split adds one hand-off per window). The 1-GPU arm is also unstable on
this build: engine bug `#879` (non-finite logits) drops the session mid-request,
which is why its coherence count is 0.

These are the locally achievable, evidence-backed numbers. The 5000+ prefill /
80+ decode report belongs to 2× RX 7900 XTX and is not reachable here (see
`docs/PERFORMANCE_CLAIM_VERIFICATION.md`).

## TDR

`job_timeout_ms=5000` on all engines (root-owned sysfs). The deployed
profile keeps verify windows short (SPEC=4) and leaves VRAM headroom via
`--vram-reserve-mib 512` with `--expert-cache auto`. Raising the TDR requires
root and is capped at 10000 ms.