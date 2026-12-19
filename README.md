# Mistral 5 Nano on One DGX Spark (Sparkles NVFP4 & HyperFlare FastHead)

Reproducible single-node recipes for serving **Mistral 5 Nano (`95.2B` total / `6.7B` active, native MXFP4/MXFP8, 1M context, 30-layer Pixtral vision)** on one **128 GB NVIDIA DGX Spark (GB10 / SM121)** under stock **Driver 580.173 / CUDA 13.0** without touching host `apt` packages.

Two production recipes are included in this repo:

1. **Sparkles (`--arch m5 --dense-mode nvfp4`, recommended — fastest & zero export):** builds `devteapot/Sparkles@318a697` on **CUDA 13.0** via a 38-site PTX 8.8 compatibility patch (`patches/01-sparkles-cuda130-ptx88-compat.patch`), loads raw Mistral safetensors directly in **17.5 s** (0 extra disk), and delivers **65–89 tok/s solo decode** (`77.6` 4-domain mean), **174.7 tok/s at ×4**, **6,589 tok/s cold prefill**, **4,653 tok/s prefill / 62.3 tok/s decode at 500K cold context**, **8.39M VMM paged FP8 KV tokens** (`8×` 1M), and **49–61 GiB free RAM**.
2. **HyperFlare FastHead (`MTP k=3`, pure-Rust alternative):** stacks `k3wio`'s 7 SM120 `b12x` / Mistral 5 PRs, `sxuff`'s GDP MXFP8 + MTP `k<=7` patches, Blackfrost's `0.25` hybrid prefix-checkpoint tuning, and our MXFP8 target `lm_head` + 32K NVFP4 draft head patch (`patches/04-hyperflare-recipes-mxfp8-lm-head-32k-draft.patch`) for **60–73 tok/s solo**, **144.0 tok/s at ×4**, **5,555 tok/s cold prefill**, and **21.7 s boot**.

Published benchmark datasets on Hugging Face:
- **Mistral 5 Nano full 7-engine ladder:** [`georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks)
- **Cross-model DGX Spark comparison (Mistral 5 vs. Qwen4 vs. Inkling):** [`georgeis55/dgx-spark-gb10-local-llm-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-local-llm-benchmarks)

## Quickstart A: Sparkles SM121a on Driver 580 / CUDA 13.0 (Recommended)

Prerequisites: DGX Spark (GB10, Ubuntu 24.04 arm64, Driver 580+ / CUDA 13.0+, Docker with NVIDIA runtime, ~60 GB NVMe for source weights only — no extra exported core):

```bash
git clone https://github.com/gercollo/mistral5-nano-hyperflare-spark.git
cd mistral5-nano-hyperflare-spark

# 1. Build Sparkles M5 binaries with the CUDA 13.0 PTX 8.8 compatibility patch (~45 s)
./scripts/build-sparkles.sh

# 2. Download any native MXFP4/MXFP8 Mistral 5 Nano checkpoint (stock, Derisked, or Uncensored)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview

# 3. Serve natively on the host (zero Docker/Python at runtime; 17.5 s cold boot, OpenAI + Anthropic API on :8000)
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview \
DENSE_MODE=nvfp4 \
./scripts/serve-sparkles.sh
```

Set `DENSE_MODE=fp8` if you prefer native MXFP8 trunk projections over on-load NVFP4 trunk quantization.

## Quickstart B: HyperFlare FastHead (Pure-Rust Alternative)

Requires Rust `>= 1.88` in `~/.cargo` and ~125 GB free NVMe (source weights + exported 57 GiB core):

```bash
./scripts/build.sh
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview \
REPO_ID=mistralai/NemoChonk-Nano-95B-A7B-Preview \
./scripts/export.sh
./scripts/serve.sh
```

Verify either endpoint:

```bash
curl -s http://127.0.0.1:8000/v1/models
API_URL=http://127.0.0.1:8000/v1/chat/completions MODEL=NemoChonk-Nano-95B-A7B python3 scripts/bench.py
```

## Measured Results on One DGX Spark (Driver 580.173 / CUDA 13.0)

All raw receipts are saved verbatim in [`results/`](results/) on identical `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` weights.

### Head-to-Head Progression (`bench.py` 512 tok + `overnight_suite`)

| Benchmark | HyperFlare OPT2a (`k=3`) | HyperFlare FastHead (`k=3`) | Sparkles FP8 (`k<=7`) | **Sparkles NVFP4 (`k<=7`)** |
| --- | ---: | ---: | ---: | ---: |
| **×1 Code (`T=0`, 512 tok)** | 60.84 tok/s | 64.80 tok/s | 78.66 tok/s | **83.16 tok/s** |
| **×1 Math (`T=0`, 512 tok)** | 60.35 tok/s | 72.80 tok/s | 69.56 tok/s | **88.92 tok/s** |
| **×1 Prose (`T=1`, 512 tok)** | 49.38 tok/s | 60.25 tok/s | 50.30 tok/s | **64.70 tok/s** |
| **×1 Struct JSON (`T=0`, 512 tok)** | 49.83 tok/s | 64.40 tok/s | 65.98 tok/s | **73.75 tok/s** |
| **×1 4-Domain Mean** | 55.10 tok/s | 65.56 tok/s | 66.13 tok/s | **77.63 tok/s** |
| **×1 Vision (`64×64` PNG)** | 49.91 tok/s | 71.67 tok/s | 76.50 tok/s | **76.68 tok/s** |
| **×2 / ×4 Agg (`bench.py`)** | 83.6 / 137.1 tok/s | 87.2 / 144.0 tok/s | 98.5 / 139.3 tok/s | **104.1 / 174.7 tok/s** |
| **Prose ×1–×4 (`overnight`, `T=1.0`)** | — | 54.3 / 92.9 / 116.5 / 138.2 | 60.3 / 89.0 / 119.5 / 138.2 | **73.5 / 107.0 / 135.9 / 150.2** |
| **Code ×1 / ×4 (`overnight`, `T=1.0`)** | — | 57.7 / 142.9 tok/s | 60.7 / 149.1 tok/s | **73.8 / 158.4 tok/s** |
| **Cold Prefill (`4K / 16K / 32K`)** | 5,249 / 5,462 / 5,438 | 5,442 / 5,555 / 5,521 | 5,123 / 6,249 / 6,379 | **5,679 / 6,510 / 6,589** |
| **Overthinking 24 (audited / wall)** | 24/24 · 135.5 s | 24/24 · 96.4 s | 24/24 · 121.7 s | **24/24 · 78.1 s** |
| **Cold Boot / Free RAM (post-500K)** | 21.0 s · ~15 GiB | 21.7 s · ~15 GiB | **17.2 s** · 48 GiB | 17.5 s · **49 GiB** (`61G` idle) |

![Mistral 5 Nano Optimization Ladder](results/chart_mistral5_progression_bw.png)

### Cold Long-Context Scaling (`1K → 500K`, `0%` Prefix Cache, `1M` Boot)

| Cold Prompt | HyperFlare FastHead (TTFT · Prefill / Decode) | Sparkles FP8 (TTFT · Prefill / Decode) | **Sparkles NVFP4 (TTFT · Prefill / Decode)** | Needle |
| ---: | ---: | ---: | ---: | :---: |
| `~1K` | 0.46 s · `2,356` / `67.4` | 0.46 s · `2,360` / `56.9` | **0.40 s · `2,762` / `70.3`** | PASS |
| `~31–37K` | 6.48 s · `5,721` / **`77.7`** | 4.93 s · `6,312` / `57.0` | **4.73 s · `6,580` / `76.7`** | PASS |
| `~124–148K` | 28.49 s · `5,212` / **`73.4`** | 20.43 s · `6,075` / `64.4` | **19.78 s · `6,274` / `64.5`** | PASS |
| `~248–262K` | 55.72 s · `4,704` / `53.0` | 45.13 s · `5,500` / `59.9` | **44.83 s · `5,642` / `76.2`** | PASS |
| `~473–500K` | 127.25 s · `3,929` / `54.5` | **103.16 s** · `4,588` / `54.6` | 105.55 s · **`4,653` / `62.3`** | PASS |

## What's Inside

- `patches/01-sparkles-cuda130-ptx88-compat.patch` — bit-exact PTX 8.8 replacement (`cvt.rn.f16x2.*` → `cvt.f32.f16` → `cvt.rn.bf16x2.f32`) for the 38 PTX 9.1 `cvt.rn.bf16x2.e{4m3,2m1}x2` sites in `devteapot/Sparkles@318a697` so it compiles on CUDA 13.0 / Driver 580.
- `scripts/build-sparkles.sh`, `scripts/serve-sparkles.sh` — build and native host serving scripts for Sparkles (`--arch m5`).
- `patches/02-hyperflare-recipes-gdp-mxfp8.patch`, `03-...-mtp-k7.patch`, `04-...-mxfp8-lm-head-32k-draft.patch` — HyperFlare FastHead patches (`sxuff` + our MXFP8 `lm_head` & 32K NVFP4 draft head).
- `scripts/{build,export,serve}.sh`, `config/flare-dgx-spark.toml`, `tuning/draft-vocab-32768.json`, `docker/Dockerfile` — HyperFlare FastHead build/export/serve stack and shared CUDA 13.0 container.
- `scripts/bench.py` & `results/` — benchmark harness, raw JSON receipts for all HyperFlare & Sparkles runs, and monochrome progression chart.

## Known Limits

- **Sparkles CUDA 13.0 PTX polyfill:** `patches/01-sparkles-cuda130-ptx88-compat.patch` is bit-exact for every E4M3 and E2M1 value (exact in FP16/FP32/BF16), with minor extra conversion instructions compared to CUDA 13.5 PTX 9.1; upgrading Spark's driver/toolkit to CUDA 13.5 removes the need for the patch.
- **Stub `config.json` gotcha:** Sparkles reads `config.json` before `params.json`; `scripts/serve-sparkles.sh` automatically omits minimal stub `config.json` files (e.g. created for HyperFlare export) via a symlink directory so `params.json` (`dsa`, `fp8_kv_cache`, `mtp`, `vision`) loads cleanly.
- **HyperFlare `MISTRAL5_DRAFT_VOCAB_FILE`:** TP=1 only; unset for multi-GPU TP.
- **License:** scripts and patches in this repo are Apache-2.0 (`LICENSE`, `NOTICE`). Mistral 5 Nano weights are governed by the Mistral 5 Ecosystem Open-Weight License.
