# Performance Claim Verification: "5000+ tok/s prefill, 80+ tok/s decode"

_Date: 2026-12-03. Target rig: Intel Core Ultra 7 265KF, 2× Intel Arc Pro B580
(BMG-G21, 12 GiB each, PCIe 4.0 x8 + x4 asymmetric, no Level-Zero P2P),
64 GiB DDR5-6400, Fedora 45 (kernel 7.2.13), Strata SYCL engine 0.1.7x._

## 1. Identification of the report

An exhaustive search of the six named community forks
(`MistVVK/XeStrata`, `Jumbomuffin777/XeMaya`, `Indras-Mirror/Xolotl`,
`jesdga95/basalt`, `sangharshadhyeta/Strata-HotRod`,
`rocktboy1982/pancake-strata`) plus upstream `Niko1221/Strata` issues and
release notes found **no 5000+ prefill / 80+ decode claim for any Intel Arc
B580 configuration**. The closest B580-class results are:

| Source | Hardware | Prefill | Decode |
|---|---|---|---|
| xlwang1188, upstream #1552 | 1× B580 12 GB, IQ3_XXS | ~700 (batched) | 21.0 |
| Sciencetastic, upstream #1552 | 2× Arc Pro B60 24 GB, all experts in VRAM | 601–708 | 48.5–50.2 |
| XeMaya README | B70 + B65, 26.8K prompt | 1,864–1,940 | 79.2–79.4 (code) |
| XeStrata bench (JP-devv) | 4× Arc Pro B70 32 GB, UD-Q4_K_XL | 2,233 @128K | 78.5 |
| Fett2, upstream #5759 | B70 x16 + B60 x8, IQ2_XS | 2,519 @47K | 77.9 |

The report that actually claims **5000+ tok/s prefill and 80+ tok/s decode**
is `nicejunjie/Strata-rdna3` (README table dated 2026-12-01):

> "At 16K on 2 GPUs prefill is IQ3_S 5,933, UD-IQ4_XS 6,004 and
> UD-Q4_K_XL 5,781 tok/s (English; 1.84x / 2.00x / 2.00x one GPU)."
> 2× RX 7900 XTX: prefill 6,322–7,106 tok/s at 32K–128K; decode 121–170 tok/s
> (prose/code), peak 194 tok/s (IQ3_S, 4K context, code).

## 2. Authenticity assessment

**Authentic as a measurement, not transferable to this rig.**

- Provenance: the fork is a real, active Strata derivative with full source,
  a tensor-parallel implementation (`--tensor-parallel 2`, `STRATA_TP_PREFILL`,
  `STRATA_TP_ALIAS_MAP`), per-cell raw data in `bench/results/`, and a
  documented harness (fresh 32K uncached prompts, medians, draft-acceptance
  counts). The numbers are internally consistent (2-GPU ≈ 1.7–2.6× 1-GPU).
- Hardware: **2× AMD RX 7900 XTX 24 GB** (48 GiB VRAM total), Ryzen
  9 9950X3D2, 128 GiB DDR5-6000, PCIe 4.0 x8 per card, ROCm/HIP.
- Model: Qwen3.8-Flash-Next IQ3_S / UD-IQ4_XS / UD-Q4_K_XL, 32K–256K context.
- Why it does not transfer to 2× B580:
  1. **VRAM residency.** 48 GiB holds 60–80% of the expert arena; 2×12 GiB
     holds ~35%. The B580 rig streams ~65% of experts over PCIe every token.
  2. **Interconnect.** RDNA3 has symmetric x8 links and (on this report's
     box) working peer access; B580 has x8+x4 and `zeDeviceCanAccessPeer`
     = NO, so every TP exchange is host-staged at ~7 GB/s on the x4 leg.
  3. **Runtime.** The SYCL engine has no TP primitives at all (only layer
     split / pipeline parallel); the fork's TP is CUDA/HIP code. Multi-GPU here
     is PP=2, not TP=2.
  4. **TDR.** `job_timeout_ms=5000` on this host kills long verify windows.
- Conclusion: the 5000/80 numbers are **real for 2× 7900 XTX** and
  **physically unreachable on 2× B580** with this model. They must not be
  used as acceptance targets for this rig. Locally achievable, evidence-backed
  targets are decode ≥ 10 tok/s and 64K prefill ≥ 900 tok/s (see
  `docs/B580_CEILING_AUDIT.md`, `runs/prod/bench-*.json`).

## 3. Forks: what is actually transferable

| Fork | Transferable to SYCL/B580 | Evidence |
|---|---|---|
| XeStrata | `STRATA_PREFILL_MMQ=1` (int8 XMX expert path), `IGC_EnableGEPSimplification=0`, `--prefill auto:8192`, `--pipeline-windows 2`, `XESTRATA_HANDOFF_PIPE` concept | +12–21% prefill on B70 (upstream INTEL.md); measured **slower** on this B580 rig (sweep: MMQ=1 24.7 vs MMQ=0 29.3 tok/s decode), so the deployed default is `STRATA_PREFILL_MMQ=0` |
| XeMaya | pinned prompt reads / tier-fill batching (expert streaming); layer-split planner | B70+B65 prefill 35→92 tok/s on DS4.1; concept only, DS4.1 paths absent locally |
| Xolotl | prompt-tail / checkpoint-tail caching, K-miss tier admission, n-gram draft chain | exact-output gates; host-side logic, portable |
| Basalt | pool-worker autotune, warm-resume via host snapshot, `--kv-resident` | 8 ms warm resume vs 135–511 ms; portable concepts |
| Strata-HotRod | conversation-cache reuse, co-prefill | 45K next-turn 0.4–0.5 s; portable |
| pancake-strata | ECAP (`STRATA_VERIFY_ECAP`) — **lossy**, needs token-forcing + task gates; arena/overlap — **negative on non-P2P xe** | +40–92% edit decode but −3 pts task gate; overlap regresses on B580 |
| Strata-rdna3 | TP=2 design reference only; WMMA/ROCm kernels not portable | see §2 |

Deployed defaults (`scripts/prod/deploy.sh`) use only exact-output,
evidence-backed settings: SPEC=4, EXPERT_CACHE=8192, POOL_WORKERS=20,
PREFILL_MMQ=1, KV int8, pipeline-windows 2, layer split across both cards.
Lossy ECAP and async-overlap flags are deliberately excluded.