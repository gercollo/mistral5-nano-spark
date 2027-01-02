# Mistral 5 Nano on One DGX Spark (Sparkles W21A & HyperFlare FastHead)

Reproducible single-node recipes for serving **Mistral 5 Nano (`95.2B` total / `6.7B` active, native MXFP4/MXFP8, 1M context, 30-layer Pixtral vision)** on one **128 GB NVIDIA DGX Spark (GB10 / SM121)** under stock **Driver 580.173 / CUDA 13.0** without touching host `apt` packages.

Two production recipes are included in this repo:

1. **Sparkles W21A (`d25a4b0`, recommended — fastest, zero export, full MXFP8 prefill fidelity):** builds `devteapot/Sparkles@d25a4b0` (Waves 18–21A: dual-resident MXFP8 prefill + selective MXFP8 dense protection + NVFP4 decode, TMA `OMMA.SF.16864` prefill, ReLU² sparse FC2, Q2/AffQ4 `lm_head`, K=16/32 Q2 suffix big-jump graphs) on **CUDA 13.0** via a 45-site bit-exact PTX 8.8 compatibility patch (`patches/01-sparkles-cuda130-ptx88-compat.patch`). Loads raw Mistral safetensors directly in **18.2 s** (0 extra disk) and delivers **103.0 tok/s code / 101.8 math / 73.1 prose (`T=1`) / 98.0 JSON / 103.5 vision** (`94.0` 4-domain mean), **185.6 tok/s at ×4**, **7,206 tok/s cold prefill**, **5,066 tok/s prefill / 72.4 tok/s decode at 482K cold context (`95.2 s` TTFT)**, **`5/5` executable Python coding**, **16.78M VMM paged FP8 KV tokens** (`16×` 1M), and **52–56 GiB free RAM**.
2. **HyperFlare FastHead (`MTP k=3`, pure-Rust alternative):** stacks `k3wio`'s 7 SM120 `b12x` / Mistral 5 PRs, `sxuff`'s GDP MXFP8 + MTP `k<=7` patches, Blackfrost's `0.25` hybrid prefix-checkpoint tuning, and our MXFP8 target `lm_head` + 32K NVFP4 draft head patch (`patches/04-hyperflare-recipes-mxfp8-lm-head-32k-draft.patch`) for **60–73 tok/s solo**, **144.0 tok/s at ×4**, **5,555 tok/s cold prefill**, and **21.7 s boot**.

Published benchmark datasets on Hugging Face:
- **Mistral 5 Nano full 8-engine ladder:** [`georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks)
- **Cross-model DGX Spark comparison (Mistral 5 vs. Qwen4 vs. Inkling):** [`georgeis55/dgx-spark-gb10-local-llm-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-local-llm-benchmarks)

## Quickstart A: Sparkles W21A on Driver 580 / CUDA 13.0 (Recommended)

Prerequisites: DGX Spark (GB10, Ubuntu 24.04 arm64, Driver 580+ / CUDA 13.0+, Docker with NVIDIA runtime, ~60 GB NVMe for source weights only — no extra exported core):

```bash
git clone https://github.com/gercollo/mistral5-nano-spark.git
cd mistral5-nano-spark

# 1. Build Sparkles M5 with CUDA 13.0 compatibility, packed drafts, prefix sharing and pattern drafting
./scripts/build-sparkles.sh

# 2. Download any native MXFP4/MXFP8 Mistral 5 Nano checkpoint (stock, Derisked, or Uncensored)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview

# 3. Serve natively on the host (zero Docker/Python at runtime; 18.2 s cold boot, OpenAI + Anthropic API on :8000)
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview \
./scripts/serve-sparkles.sh
```

`scripts/serve-sparkles.sh` defaults to `--dense-mode auto` (Wave 20.1 dual-resident MXFP8 prefill + selective MXFP8 dense protection + NVFP4 decode), `--vision-fp8`, `--max-batch 16`, `--max-ctx 1048576`, and `--prefix-cache-slots 64`. Set `DENSE_MODE=fp8` if you want MXFP8 dense decode as well.

### Parallel agents and long follow-ups (patch 07)

Four simultaneous requests with the same 49 tools finished in **2.15 s instead of 8.05 s** on one GB10. After filling the cache, two changed questions on a 162K conversation took **2.97 s instead of 25.80 s** on average, measured through the complete, correct tool call. Cold prompts and prose did not get faster.

[Patch 07](patches/07-sparkles-agent-cache-and-patterns.patch) lets requests with the same large tool catalog wait for the first request to cache it. It also protects long text turn boundaries from eviction by periodic checkpoints. The 64 RAM checkpoints can retain more KV pages. On greedy suffix misses, the model can verify short arithmetic patterns in repeated rows before falling back to MTP. Inspired by [spark-engine v0.5.0](https://github.com/fly9i/spark-engine/releases/tag/v0.5.0).

Use a dedicated Sparkles checkout: the builder force-checks out the engine pin. Rebuild and restart, then run `python3 scripts/check-tool-prefix.py --parallel`. Expect one cold request and three hits with the right cities. No tools are executed. `SPARKLES_M5_SHARE_MS=30000` bounds the wait, `SPARKLES_M5_PATTERN=1` enables pattern proposals. Set either to `0` to disable it. `PREFIX_SLOTS=32` restores the previous capacity only.

[Per-run data](results/agent-cache.json) · [Configuration, changelog and benchmarks](https://github.com/gercollo/mistral5-nano-spark/releases/tag/agent-prefix-reuse). The measurements use the Derisked checkpoint with DankAttn Agent v1, not the stock quickstart. Greedy repetitive JSON rose from 200.72 to 215.16 tok/s. The cold 162K call took 26.03 s versus 25.44 s before.

### Reuse tool definitions across chats (patch 06)

Rebuild with `./scripts/build-sparkles.sh` and restart the server. [Patch 06](patches/06-sparkles-shared-tool-prefix.patch) saves a prefix checkpoint after `[/AVAILABLE_TOOLS]` when the M5 tool block spans at least 512 tokens, including its delimiters. New chats can reuse the same system message and ordered tool definitions even if the question or reasoning effort changes. No new launch flags. The extra checkpoint shares the existing slot budget.

On one GB10, three synthetic catalogs of 49 tools each produced prompts of about 14K tokens. Median times on the same inputs:

| Request | Before | With patch 06 |
|---|---:|---:|
| First complete tool call per catalog (3) | 1.971 s | 2.036 s |
| New question, same catalog: complete tool call (9) | 885 ms | 176 ms |
| New question, same catalog: first visible text (6) | 797 ms | 92 ms |

Cached tokens rose from 8,192 to 13,955. A changed tool definition correctly invalidated the catalog. Both builds passed all 24 scored requests. The gain comes from skipping repeated prefill, not faster decoding. Both benchmark arms used [Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked) with the DankAttn Agent v1 adapter enabled. The adapter is not bundled or required for caching. [Paired timing data](results/shared-tool-prefix.json).

Check a running quickstart server with `python3 scripts/check-tool-prefix.py`. The check sends three independent synthetic requests and validates the tool arguments without executing them. Expect fewer than 100 uncached tokens on the last two requests. This is a smoke test, not the timing suite.

### Packed sampled draft head (default)

Rebuild Sparkles before using this option. Patch 05 packs the **proposal head** in NVFP4 and limits sampled proposals to the first 49,280 Tekken IDs. It does not modify checkpoint files or replace the target verifier. Set `PACKED_SAMPLED_DRAFT=0` when launching to restore the previous draft configuration.

The measured model is [Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked), a derisked Mistral 5 Nano checkpoint. The server loads those files unchanged. Two high-reasoning drawing-app runs (seeds 42/43, 4,096 generated tokens, temperature 1, top_p 1, min_p 0.005) averaged **72.8 tok/s before, 80.4 after, and 78.5 after a fresh restart**. Prose was flat (69.3 vs 69.4 tok/s). The tuned server returned 3/3 correct dry-run tool calls; the cold 162K first token took 22.6 s, and cached follow-ups reached the tool in 2.86 and 5.45 s. These are [fixed-length decode measurements](results/sampled-draft.json), not app-quality or general latency gains. The full engine, draft, config, and changelog are in the [Packed sampled draft head](https://github.com/gercollo/mistral5-nano-spark/releases/tag/packed-sampled-draft) release.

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

| Benchmark | HyperFlare FastHead (`v1.0`, `k=3`) | Sparkles FP8 (`v2.0`, `318a697`) | Sparkles NVFP4 (`v2.0`, `318a697`) | **Sparkles W21A (`v3.0`, `d25a4b0`)** |
| --- | ---: | ---: | ---: | ---: |
| **×1 Code (`T=0`, 512 tok)** | 64.80 tok/s | 78.66 tok/s | 83.16 tok/s | **103.01 tok/s** |
| **×1 Math (`T=0`, 512 tok)** | 72.80 tok/s | 69.56 tok/s | 88.92 tok/s | **101.83 tok/s** |
| **×1 Prose (`T=1`, 512 tok)** | 60.25 tok/s | 50.30 tok/s | 64.70 tok/s | **73.09 tok/s** |
| **×1 Struct JSON (`T=0`, 512 tok)** | 64.40 tok/s | 65.98 tok/s | 73.75 tok/s | **98.03 tok/s** |
| **×1 4-Domain Mean** | 65.56 tok/s | 66.13 tok/s | 77.63 tok/s | **93.99 tok/s** |
| **×1 Vision (`64×64` PNG)** | 71.67 tok/s | 76.50 tok/s | 76.68 tok/s | **103.48 tok/s** |
| **×2 / ×4 Agg (`bench.py`)** | 87.2 / 144.0 tok/s | 98.5 / 139.3 tok/s | 104.1 / 174.7 tok/s | **115.7 / 185.6 tok/s** |
| **Prose ×1–×4 (`overnight`, `T=1.0`)** | 54.3 / 92.9 / 116.5 / 138.2 | 60.3 / 89.0 / 119.5 / 138.2 | 73.5 / 107.0 / 135.9 / 150.2 | **72.1 / 115.8 / 142.4 / 162.4** |
| **Code ×1 / ×4 (`overnight`, `T=1.0`)** | 57.7 / 142.9 tok/s | 60.7 / 149.1 tok/s | 73.8 / 158.4 tok/s | **77.8 / 176.5 tok/s** |
| **Cold Prefill (`4K / 16K / 32K`)** | 5,442 / 5,555 / 5,521 | 5,123 / 6,249 / 6,379 | 5,679 / 6,510 / 6,589 | **6,769 / 7,206 / 7,183** |
| **Executable Coding (`5` tasks, `T=1.0`)** | 5/5 *(OPT2a)* | — | 4/5 *(1 cap)* | **5/5 (`100%`)** |
| **Cold Boot / Free RAM (post-500K)** | 21.7 s · ~15 GiB | **17.2 s** · 48 GiB | 17.5 s · 49 GiB | 18.2 s · **52 GiB** (`56G` idle) |

![Mistral 5 Nano Optimization Ladder](results/chart_mistral5_progression_bw.png)

### Cold Long-Context Scaling (`1K → 500K`, `0%` Prefix Cache, `1M` Boot)

| Cold Prompt | HyperFlare FastHead (`v1.0`) | Sparkles NVFP4 (`v2.0`) | **Sparkles W21A (`v3.0`, `d25a4b0`)** | Needle |
| ---: | ---: | ---: | ---: | :---: |
| `~1K` | 0.46 s · `2,356` / `67.4` | 0.40 s · `2,762` / `70.3` | **0.30 s · `3,647` / `81.2`** | PASS |
| `~31–37K` | 6.48 s · `5,721` / `77.7` | 4.73 s · `6,580` / `76.7` | **4.42 s · `7,180` / `76.1`** | PASS |
| `~124–148K` | 28.49 s · `5,212` / `73.4` | 19.78 s · `6,274` / `64.5` | **18.59 s · `6,803` / `80.4`** | PASS |
| `~248–262K` | 55.72 s · `4,704` / `53.0` | 44.83 s · `5,642` / **`76.2`** | **42.36 s · `6,081` / `69.2`** | PASS |
| `~482–500K` | 127.25 s · `3,929` / `54.5` | 105.55 s · `4,653` / `62.3` | **95.18 s · `5,066` / `72.4`** | PASS |

## What's Inside

- `patches/01-sparkles-cuda130-ptx88-compat.patch` — bit-exact PTX 8.8 replacement (`cvt.rn.f16x2.*` → `cvt.f32.f16` → `cvt.rn.bf16x2.f32`) for the 45 PTX 9.1 `cvt.rn.bf16x2.e{4m3,2m1}x2` sites in `devteapot/Sparkles@d25a4b0` so it compiles on CUDA 13.0 / Driver 580.
- `scripts/build-sparkles.sh`, `scripts/serve-sparkles.sh` — build and native host serving scripts for Sparkles (`--arch m5`).
- `patches/02-hyperflare-recipes-gdp-mxfp8.patch`, `03-...-mtp-k7.patch`, `04-...-mxfp8-lm-head-32k-draft.patch` — HyperFlare FastHead patches (`sxuff` + our MXFP8 `lm_head` & 32K NVFP4 draft head).
- `scripts/{build,export,serve}.sh`, `config/flare-dgx-spark.toml`, `tuning/draft-vocab-32768.json`, `docker/Dockerfile` — HyperFlare FastHead build/export/serve stack and shared CUDA 13.0 container.
- `scripts/bench.py` & `results/` — benchmark harness, raw JSON receipts for all HyperFlare & Sparkles runs, and monochrome progression chart.

## Known Limits

- **Avoid `--kv-disk-dir` during long cold prefills:** enabling `.skv` disk spilling triggered 101 synchronous NVMe writes (`15 GB`) during our 248K/500K cold prefill sweep, throttling 248K prefill from `6,081` down to `1,959 tok/s`. Use in-VRAM `--prefix-cache-slots 64` instead (default in `scripts/serve-sparkles.sh`).
- **Sparkles CUDA 13.0 PTX polyfill:** `patches/01-sparkles-cuda130-ptx88-compat.patch` is bit-exact for every E4M3 and E2M1 value (exact in FP16/FP32/BF16); upgrading Spark's driver/toolkit to CUDA 13.5 removes the need for the patch.
- **Stub `config.json` gotcha:** Sparkles reads `config.json` before `params.json`; `scripts/serve-sparkles.sh` automatically omits minimal stub `config.json` files via a symlink directory so `params.json` (`dsa`, `fp8_kv_cache`, `mtp`, `vision`) loads cleanly.
- **License:** scripts and patches in this repo are Apache-2.0 (`LICENSE`, `NOTICE`). Mistral 5 Nano weights are governed by the Mistral 5 Ecosystem Open-Weight License.
