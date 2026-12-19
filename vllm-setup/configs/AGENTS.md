# AGENTS.md — vLLM Qwen3.8 on 2x Intel Arc Pro B580

## Project objective

optimize our vllm qwen3.8 setup in this directory for our hardware:
2xb580 intel arc pro gpus (total vram 12G+12G) (b580-specs.md)
1 gpu on x16(x8) lanes and 1 gpu on x4 lanes
265kf intel core ultra II cpu
64G ddr5 RAM 6400mt/s

for profiling use the utility https://github.com/meatposes/xmxmon

Keep changes aligned to this objective: measured quality/throughput on this exact hardware.
Do not claim results for untested configurations, other hardware, or unmeasured hypotheses.

## Hardware envelope (hard constraints)

- GPUs: 2x Arc B580, 12 GB GDDR6 each, ~456 GB/s, 160 XMX cores, PCIe 4.0 x8 per card
  (`b580-specs.md`). Host slots are asymmetric: one GPU is on x16(x8) lanes, the other on x4;
  do not assume balanced PCIe links between PP stages.
- Host: Core Ultra 265KF, 64 GB DDR5-6400. Host RAM is not a substitute for VRAM: full host swap
  turns a large mlocked/RAM KV tier into a livelock.
- VRAM is the primary constraint. Across PP2 the weights alone are ~21.4 GiB of 24 GiB
  (PP0 ~9.97 GiB, PP1 ~11.43 GiB incl. the fp16 lm_head). Verified stable defaults in `run.sh`:
  `MAX_MODEL_LEN=24576`, `KV_CACHE_BYTES=536870912` (0.5 GiB per card),
  `--gpu-memory-utilization 0.75`, `--pipeline-parallel-size 2`, `--kv-cache-dtype fp8`,
  `--enforce-eager` (graphs are opt-in via `VLLM_GRAPH=1`).
- 49,152 context / 1 GiB KV only when card0's desktop/other VRAM is free; otherwise it OOMs with
  `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` (39) / `..._OUT_OF_RESOURCES` (40) at first warmup.
- Keep P2P/IPC disabled: `CCL_TOPO_P2P_ACCESS=0`, `CCL_SYCL_P2P_LEVEL=0`; other values hit
  `zeMemOpenIpcHandle ZE_RESULT_ERROR_INVALID_ARGUMENT`.
- Keep the RAM KV tier at 2 GiB (`cpu_bytes_to_use:2147483648`); larger mlocked tiers livelock.
  Disk tier is `/kvcache` on the host's `/home/fra/data/kvcache`.
- Media is broken under UR Level Zero V2 (image requests hang or fail in
  `_merge_multimodal_embeddings`), and XPU graphs require UR V2 but gave no B580 decode speedup.
  Keep `VLLM_GRAPH=0` unless the task is specifically graph validation.
- Profiling uses xmxmon (upstream above; local checkout `/var/home/fra/dev/xmxmon`). Never use
  `xpu-smi`/`xpumcli` for VRAM or counters: `xpu-smi` memory reads ~99% even when healthy, and
  Arc B-series EU/XMX/bandwidth counters are broken/unsupported in this driver generation.

## Layout and sources of truth

- `run.sh` — the launcher actually used for serving; runtime defaults belong here.
- `compose.yaml` — static eager mirror only, **not** used to start the server: podman-compose
  1.6.0 ignores `ipc: host` and forces a 64 MiB `/dev/shm`, too small for vLLM. Keep it in sync
  with shared default changes, but start with `run.sh`.
- `README.md` — the runbook: current server state, env knobs, measurements, known limits,
  troubleshooting. Read before changing runtime behavior; update after verified changes.
- `b580-specs.md` — hardware reference; keep unchanged.
- `SESSION_SUMMARY.md` and `log/` — historical state and experiment logs; not current config.
- `models/<model>/` — per-model configs/docs/logs. `models/Qwen3.8-27B-AWQ-INT4/AGENTS.md` and
  `models/inkling2-mini/AGENTS.md` define scoped tasks for those subtrees; don't apply one model's
  changes to another. `models/inkling2-mini/compose.yaml` mounts
  `/var/home/fra/data/models:/models:ro` and loads
  `/models/safetensors/Inkling-2-Mini-Unbound` (host path
  `/var/home/fra/data/models/safetensors/Inkling-2-Mini-Unbound`).
- `models/Qwen3.8-27B-AWQ-INT4/vllm/patches/edge/` — patch files bind-mounted into the image.
  Only the five wired by `run.sh`/`compose.yaml` are active:
  `vllm__wna16_xpu.py`, `vllm__multiproc_executor.py`, `vllm__xpu_worker.py`,
  `vllm__mamba_utils.py`, `vllm__qwen3_5.py`. Other files there (kvo_*, v2_*, gdn_attn,
  schedulers, etc.) are unmounted; do not assume or silently wire them.
- Image is pinned and must already be local:
  `ghcr.io/greglechin/vllm-xpu@sha256:ca166ccbb3fab58de2002f0a982eae12cc4b7d6ba81887c7e582a8a4db875a7a`
  with `--pull never`. Model `/home/fra/data/models/safetensors/Qwen3.8-27B-AWQ-INT4` is mounted
  read-only at `/models`; the image runs with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## Operational guidelines

### Start / stop / verify

- The container name `vllm` is not auto-replaced. Free it first with `podman rm -f vllm` only
  after confirming no live session depends on it. Default restart policy is `unless-stopped`.
- Launch with the absolute launcher path; a relative `./run.sh` under `systemd-run` from the wrong
  cwd picks a different model's launcher:
  `bash /var/home/fra/dev/models/vllm-setup/configs/run.sh`
  (from the configs dir: `VLLM_GRAPH=1 bash run.sh` for graph mode; default is eager).
- This environment is a Fedora Kinoite Toolbox sandbox: `/dev/dri` is not visible and `podman` is
  not on PATH. Launch podman/launcher commands through the host user manager:
  `systemd-run --user --unit=maki-<n> --collect --quiet -- bash -c '<command>'`
  (host context has `podman` on PATH and the GPU devices); or invoke
  `/run/host/usr/bin/podman` explicitly where appropriate. Never fall back to bare `podman` inside
  the toolbox. If the user bus is unavailable, use `systemd-run --system --uid=fra --gid=fra
  --setenv=HOME=/home/fra --setenv=XDG_RUNTIME_DIR=/run/user/1000
  --setenv=PATH=/usr/bin:/bin -- bash -c '<command>'` with host `podman`.
- Health/warmup: `/health` returns 200 after ~60 s (eager) or ~120–200 s (graphs). `run.sh`
  fires a serial warmup then a 4-way warmup in the background; wait for warmup completion before
  real traffic. A cold engine compiles kernels per batch layout; a burst before that finishes
  exceeds the step timeout (~120 s) and kills the engine.
- Verify with `curl -s -m 2 http://127.0.0.1:8000/health` and a deterministic chat request
  (`temperature=0`, `enable_thinking=false` where supported). Check coherent content and a normal
  finish reason. Health 200 alone is insufficient: a dead engine can leave the API server
  answering health checks.
- Stop with `podman stop vllm`; replace with `podman rm -f vllm`. After SIGKILL wait >=5 s
  before restarting (stale XPU memory). Use `VLLM_RESTART=no` for test containers.
- Logs: `VLLM_LOG` defaults to `vllm.k8s.log` next to the launcher; archived/experiment logs live
  in `log/` and model directories. Quote the relevant stderr lines; do not dump multi-megabyte
  logs into responses.

### Change and experiment protocol

- State a hypothesis and expected metric before an experiment. Change one variable per run; record
  the baseline, result, prompt/context/generation settings, and quality status. Keep the verified
  baseline recoverable and restore it on a regression.
- After a verified config change, update `README.md` (and `compose.yaml` when the default is
  shared) and rerun health + deterministic quality + benchmark. Do not leave `run.sh` and
  `compose.yaml` diverged.
- Known dead ends — do not repeat without new evidence: MTP (`VLLM_MTP=*`, throughput collapses to
  ~0.2 tok/s); `VLLM_GRAPH=2` (hangs at startup); graphs for decode speedup; media under UR V2;
  `B70_DECODE_SHARE`, `B70_CE_*`, `vllm__kvo_*` mounts, and int8 lm_head switches are silent no-ops
  in this image; `B70_WORKER_AFFINITY=1` is the only live B70 switch.
- Disk KV cache (`/home/fra/data/kvcache`): wipe contents only with the server stopped and only
  after changing image, model, KV dtype, or drafter; stored files don't record those.
- Stale tmpfs: only when the target container is not running, prune
  `/dev/shm/vllm_offload_*.mmap` and `/dev/shm/psm_*` (as `run.sh` does). Never delete a live
  engine's files.
- Startup hang `No available shared memory broadcast block` means stale `/dev/shm/psm_*` /
  `sem.loky-*`; clean via a stopped-container `podman run --rm --ipc host ... rm -f
  /dev/shm/psm_*` path rather than killing a live engine. Repeated `DEVICE_LOST` throttles GPU1;
  recover with a clean stop/wait/restart.
- Troubleshooting checklist: `EngineDeadError`/dead engine (health may still be 200), KV pool
  smaller than context (`To serve at least one request...`), OOM 39/40 at first warmup (free
  desktop VRAM or lower context/KV), graph probe fallback (check `XPU graph probe failed` and UR
  adapter selection). See `README.md` §7.

### Profiling with xmxmon

- Local CLI `/var/home/fra/dev/xmxmon/xmxmon`; read `/var/home/fra/dev/xmxmon/AGENTS.md`,
  `README.md`, and `docs/metric-groups.md` before novel usage. Discover with `--list` and
  `--group <Group> --list-metrics`.
- Example capture while the workload runs separately (xmxmon does not attach, LD_PRELOAD, or ptrace):
  `/var/home/fra/dev/xmxmon/xmxmon --device 0 --group MemoryProfile --period-ms 20 --duration 90 --out runs/xmxmon-dev0-memory.csv`
  Start conservative (one device, one group, bounded duration) and keep CSV + summary + command
  together under the experiment's `runs/` or `log/` directory.
- Requires host `dev.xe.observation_paranoid=0` (currently 0; a sysctl change needs explicit
  operator approval). Without it `zetMetricStreamerOpen` fails.
- Hardware rule: one metric group and one streamer per device at a time. Never sample two groups
  on one device concurrently (including daemon + standalone CLI). Do not tight-retry an OA open —
  that can wedge the OA session toward a card reset. One device per process is safest.
- Interpretation traps: a decode-only capture shows near-zero XMX because per-token GEMV is
  matrix-vector; capture a prefill/batch-heavy phase before concluding XMX usage. `GPU_MEMORY_BYTE_*`
  is device VRAM only; host/PCIe traffic is `SYSMEM_TRANSACTION_*`, cache is `L3_*`. The driver may
  round `--period-ms` (report the actual period). For decode bandwidth derive rates from `*_RATE`
  columns, not cumulative counters. Mixed-precision DPAS is bucketed under the wider operand.
- Also follow xmxmon's own security posture: never add `--privileged`, host PID, or host network;
  keep web UI/Prometheus off/loopback unless explicitly authorized; only `--device /dev/dri`.

## Agent boundaries

- Task scope: root `configs/` docs/launcher/compose as needed, plus the specific model directory
  named in the task. Do not edit unrelated model directories, vendored upstream sources (`vllm/`),
  or the pinned container image.
- Documentation-only requests touch docs (`AGENTS.md`, `README.md`, etc.) only; do not modify
  `run.sh`, `compose.yaml`, patch files, or runtime state.
- Runtime ownership: never stop, remove, or restart containers you did not start for this task
  (other models use their own names/ports). Check `podman ps` / `podman inspect` before touching
  `vllm`. Never kill unrelated GPU workers or processes.
- Host/hardware: no kernel, driver, global sysctl, or power/PCIe changes without explicit approval;
  no `--privileged`, host PID, or host network mounts. No image pulls, model downloads, or
  external network dependencies (`--pull never`, offline env flags must remain).
- Data: never modify/delete model weights or `/home/fra/data/models`; never delete `kvcache` or
  logs belonging to a running container; don't modify other repos (e.g. `/var/home/fra/dev/xmxmon`)
  unless the task targets them.
- Git: do not commit or push unless explicitly asked. When asked, commit atomically with focused
  messages; never push (remote push is blocked/read-only in this environment); never run
  `git remote -v` (may expose tokens). Parallel worktrees only under `worktrees/` at repo root.
- Escalate / stop rather than guess when: an operation is destructive or unrecoverable (cache or
  weight deletion, image change, reboot, sysctl/driver), instructions conflict, hardware safety is
  at risk, or the computer is in use (check before heavy GPU benchmarks).
- Parallel/subagent splits: partition only non-overlapping files/directories, one owner per file,
  review and merge diffs. Never have two agents edit `run.sh`, `compose.yaml`, or `README.md`
  concurrently. Small single-file tasks do not need fan-out.

## Communication protocols

- Be concise and factual in markdown. Status updates state what changed, the command/result, and
  the next step. Final summaries state files changed, verification commands/results, measurements
  with config/conditions, and any failures or blockers.
- Evidence over claims: separate measured facts from expectations, cite `file:line` for code facts,
  include the exact config and benchmark conditions, and never call a task successful from only
  `/health` or an unverified server start.
- Experiment report: hypothesis, single variable changed, baseline, result (decode tok/s, e2e tok/s,
  aggregate concurrent throughput), quality outcome, log/artifact path, next action.
- Failure report: error class/code (`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` 39,
  `..._OUT_OF_RESOURCES` 40, `DEVICE_LOST`, `EngineDeadError`, hang), config/launch delta, container
  state, relevant log excerpt, and whether any runtime was stopped or changed.
- Handoffs: leave reproducible commands and runtime state (container running/stopped, name, port,
  config) in the relevant README/session doc or final message. Do not leave undocumented live
  processes behind. Persist reusable findings to project docs or memory, not chat alone.
- Artifact hygiene: don't pollute repo root with temp logs/tests/reports; put experiment artifacts
  under the relevant `log/`/model directory and remove temporary files immediately.
- State assumptions explicitly when clarification is unavailable; ask when requirements conflict.

## Tool usage standards

- Read before edit; prefer `index` and targeted `grep`/`read` over full-file dumps. Use absolute
  paths or `workdir`; avoid brute-force `$tool /` searches and unnecessary `/tmp` usage. Match
  existing style; keep code comments minimal and non-verbose; never write secrets/credentials into
  files, logs, or output.
- Podman: in the toolbox use `systemd-run` host context or `/run/host/usr/bin/podman`, not bare
  `podman`. Keep `VLLM_NAME`/`VLLM_PORT` distinct for parallel tests, pass `--pull never`, set
  `VLLM_LOG` explicitly for tests, and inspect container state before `rm`/`stop`.
- Runtime checks: `podman inspect -f '{{.State.Running}}' <name>`, log inspection via the k8s-file
  log path, `curl -m` bounded health/chat requests, and `torch.xpu.mem_get_info()` inside the
  image for real VRAM (not `xpu-smi`).
- Benchmarking: deterministic `temperature=0` (and thinking off where applicable), fixed
  prompt/context/generation lengths, warm engine first, report single-stream and concurrent
  aggregate separately, compare A/B with identical image/model/flags, and include xmxmon evidence
  for bottleneck claims.
- Git: inspect `git status`/`git diff` before and after; never `git remote -v`; commit only when
  requested; no force-push, no rewriting others' commits; keep generated/tmp artifacts untracked.
- Shell scripts: prefer `set -euo pipefail`, absolute launcher paths when backgrounded; do not
  rely on `podman-compose` for this stack (known `/dev/shm` bug).
- xmxmon: use documented flags (`--list`, `--device`, `--group`, `--period-ms`, `--duration`,
  `--out`), verify `dev.xe.observation_paranoid=0`, respect one group/streamer per device, and save
  CSV + summary. Do not modify xmxmon source/data unless the task targets it.

## Safety frameworks

- Treat the verified VRAM envelope as a hard limit (`MAX_MODEL_LEN=24576`,
  `KV_CACHE_BYTES=536870912` per card, `--gpu-memory-utilization 0.75`, PP2, fp16, fp8 KV, 2 GiB
  RAM tier, P2P/IPC disabled). Raise one variable at a time only with explicit headroom checks and
  a rollback plan. OOM 39/40 at warmup means free desktop VRAM or reduce context/KV — never push
  through it.
- Prevent GPU wedges: one experiment per GPU at a time, wait for teardown before restart (>=5 s
  after SIGKILL), bound xmxmon captures, don't storm OA opens, and never delete live `/dev/shm`
  files. On repeated `DEVICE_LOST`/hang: stop, clean stale tmpfs only while stopped, verify the
  container is gone, restart cleanly; report if the GPU stays throttled.
- Protect data and reproducibility: keep the pinned image digest, offline env, and read-only
  `/models`; preserve logs and measurement records; record before/after config; restore the
  verified baseline after failed experiments; never overwrite a working config without a working
  copy/diff.
- Security: no image pulls, model downloads, or external network dependencies unless explicitly
  authorized; no secrets in configs/logs/commits; don't read `~/.secrets` or `~/.wallets`; never
  add `--privileged` or expose unauthenticated telemetry surfaces beyond loopback.
- Stop conditions: hardware/config unavailable (no `/dev/dri`, missing model, card busy),
  computer in use (skip heavy GPU benchmarks), safety conflict, or repeated failure after
  documented recovery → stop and report the blocker instead of guessing or faking results.
- Rollback: failed experiment = stop container, restore previous `run.sh`/`compose.yaml` values,
  wipe kvcache only if image/model/KV dtype/drafter changed (with server stopped), restart, and
  verify health + deterministic request; document the revert.

## Quick reference

- Runbook: `README.md` (running config, env knobs, measured behavior, troubleshooting).
- Hardware: `b580-specs.md`.
- Profiling: https://github.com/meatposes/xmxmon — local `/var/home/fra/dev/xmxmon`, docs
  `AGENTS.md`, `README.md`, `docs/metric-groups.md`.
- Launcher: `run.sh`; model subtree: `models/Qwen3.8-27B-AWQ-INT4/`.
