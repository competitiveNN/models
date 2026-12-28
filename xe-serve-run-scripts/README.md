# xe-serve run scripts (2x Intel Arc B580, TP2 where supported, >=128k context)

Created for `/var/home/fra/dev/models/xe-serve` (commit `6fa4cf86`, v0.19.x tree).

## Hardware assumed
- 2x Intel Arc B580 12GB (24GB total), Xe2 BMG-G21, no P2P (host-staged collectives)
- 64GB DDR5 host RAM
- Linux + Intel `xe`/Level Zero runtime, user in `render`/`video`

## Scripts

| Script | Model | Mode | 128k | Notes |
|---|---|---:|---:|---|
| `run-qwen4-35b-tp2-128k.sh` | Qwen4-35B-A3B (EXL3/XeBit safetensors) | TP2 (`--devices 0,1 --tp 2`) | yes (`--max-seq 131072`) | **Model format matters:** xe-serve does NOT load GGUF/Strata/B-Line Qwen4. Needs EXL3 `mul1` (e.g. `turboderp/Qwen4-35B-A3B-exl3` 3.65/3.17bpw). Optional PLE table + MTP sidecar supported. |
| `run-museglimmer-1.5-tp2-128k.sh` | Muse Glimmer 1.5 30B INT4 QAT | TP2 (`--devices 0,1 --tp 2`) | yes (`--max-seq 131072`) | Uses local `/var/home/fra/data/models/b-line/Muse-Glimmer-1.5-30B-INT4`. Attaches DFlash-2 assistant automatically if present (lossless). `--kv-quant int4` keeps KV small (only 13/52 global layers grow with context). |
| `run-inkling2mini-tp2-128k.sh` | Inkling-2-Mini (NVFP4/MXFP8 safetensors) | **single-GPU only** (`--device 0`) | yes (`--max-seq 131072`) | **TP2 NOT supported for `inkling2_loop` in xe-serve** (verified in `src/main.cpp`: no TP path; Muse/Qwen4 TP2 only). Script is pinned to device 0 with 128k KV. For 2nd GPU, run a second independent instance with `ZE_AFFINITY_MASK=1 PORT=8001`. |

## Prerequisites
Build xe-serve (one-time):
```bash
cd /var/home/fra/dev/models/xe-serve
bash kernels/build_all.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## Usage
```bash
# Qwen4 35B TP2 128k (set MODEL_DIR to an EXL3/XeBit safetensors checkpoint)
MODEL_DIR=~/data/models/safetensors/Qwen4-35B-A3B-exl3-3.65bpw \
  ./run-qwen4-35b-tp2-128k.sh

# Muse Glimmer 1.5 TP2 128k (uses local INT4 model by default)
./run-museglimmer-1.5-tp2-128k.sh

# Inkling-2-Mini 128k (single-GPU; TP2 not supported by xe-serve)
./run-inkling2mini-tp2-128k.sh
```

Environment overrides: `XE_SERVE_BIN`, `MODEL_DIR`, `PORT`, `NGRAM_TABLE` (Qwen4), `DRAFT_DIR` (Muse).

## Verification notes (source-checked)
- `--tp 2` supported: Qwen4 MoE, Qwen3.8-Flash-Next, Muse Glimmer 1.5, Mistral/NemoChonk, Qwen3.5/3.8 hybrid (`docs/CLI-REFERENCE.md`, `src/main.cpp`).
- `inkling2_loop`: supports `--prefill-chunk <= 2048`, `--max-concurrent <= 32`, `--dspark 1..7`, `--suffix-draft <= 13`; **no TP/PP path** in main; engine is single-device (`src/inkling2_model.cpp` ctor takes one `L0Runtime`).
- Muse Glimmer TP2: explicitly allowed (`supports 1x GPU, --tp 2, or --pp N|auto`); `--kv-quant bf16|int4`; `--prefill-chunk <= 4096`.
- Qwen4 TP2: supports `--tp 2` with `--tp-collective-dtype int8`; `--max-seq` up to 1,048,576 when memory fits; `--kv-quant int8` recommended for 128k on 24GB.
