# Mistral 5 Nano on One DGX Spark (HyperFlare FastHead)

Serve **Mistral 5 Nano (`95.2B` total / `6.7B` active, native MXFP4/MXFP8, 1M context, Pixtral vision)** on a single **128 GB NVIDIA DGX Spark (GB10 / SM121)** at **60–73 tok/s solo decode**, **144 tok/s at 4 concurrent users**, **5,555 tok/s cold prefill**, **54.5 tok/s decode at 500K cold context**, and **21.7 s cold boot** — verified on stock Spark **Driver 580.173 / CUDA 13.0** without modifying host `apt` packages.

This recipe combines pure-Rust **NVIDIA HyperFlare**, `k3wio`'s 7 SM120 `b12x` / Mistral 5 PRs, `sxuff`'s GDP MXFP8 + MTP `k<=7` patches, Blackfrost's `0.25` hybrid prefix-checkpoint tuning, and a new recipe patch (`patches/04-hyperflare-recipes-mxfp8-lm-head-32k-draft.patch`) adding:

1. **Opt-in MXFP8 target `lm_head` (`MISTRAL5_LM_HEAD_QUANT=mxfp8`):** halves target vocabulary head reads from `1.61 GB → 0.81 GB` per decode round while keeping FP32 output logits via `WidenedQuantizedProjection`.
2. **Opt-in 32K-vocab NVFP4 draft head (`MISTRAL5_DRAFT_VOCAB_FILE`):** shrinks the MTP draft head from `432 MB → 56.6 MB` (`7.6×` smaller) and scatters `[b, 32768]` draft logits into `[b, 262144]` `-inf` buffers so HyperFlare's stochastic rejection sampler (`PreparedDraftDistribution` + `PreparedStochasticVerification`) preserves the full 262K target distribution with zero bias.

Published benchmark datasets on Hugging Face:
- **Mistral 5 Nano full optimization ladder:** [`georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-mistral5-nano-benchmarks)
- **Cross-model DGX Spark comparison (Mistral 5 vs. Qwen4 vs. Inkling):** [`georgeis55/dgx-spark-gb10-local-llm-benchmarks`](https://huggingface.co/datasets/georgeis55/dgx-spark-gb10-local-llm-benchmarks)

## Quickstart

Prerequisites on DGX Spark (GB10, Ubuntu 24.04 arm64, Driver 580+ / CUDA 13.0+, Docker with NVIDIA runtime, Rust `>= 1.88` in `~/.cargo`, ~125 GB free NVMe for source weights + exported core):

```bash
git clone https://github.com/gercollo/mistral5-nano-hyperflare-spark.git
cd mistral5-nano-hyperflare-spark

# 1. Build flare CLI and patched HyperFlare + FlashInfer b12x inside a CUDA 13.0 container
./scripts/build.sh

# 2. Download any native MXFP4/MXFP8 Mistral 5 Nano checkpoint (stock, Derisked, or Uncensored)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview

# 3. Export the SM121 native core (runs inside the builder container with io_uring enabled; ~12-18 min cold, ~5 min warm)
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview \
REPO_ID=mistralai/NemoChonk-Nano-95B-A7B-Preview \
./scripts/export.sh

# 4. Serve natively on the host (zero Docker/Python at runtime; 21.7s cold boot, OpenAI API on 127.0.0.1:8000)
./scripts/serve.sh
```

Verify the running endpoint:

```bash
curl -s http://127.0.0.1:8000/v1/models
API_URL=http://127.0.0.1:8000/v1/chat/completions MODEL=NemoChonk-Nano-95B-A7B python3 scripts/bench.py
```

For unattended `systemd` runs of a locally signed development core, pass `FLARE_DEV_KEY_FINGERPRINT=<64-hex-fingerprint>` (printed on first interactive `flare run`) to `scripts/serve.sh`.

## Measured Results on One DGX Spark (Driver 580.173 / CUDA 13.0)

All receipts are saved verbatim in [`results/`](results/).

### Head-to-Head Progression (`MTP k=3`, `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`)

| Benchmark | HyperFlare OPT2a (BF16 head + 262K NVFP4 draft) | **HyperFlare FastHead (MXFP8 head + 32K NVFP4 draft)** | Gain |
| --- | ---: | ---: | ---: |
| **×1 Code (`T=0`, 512 tok)** | 60.84 tok/s | **64.80 tok/s** | +6.5% |
| **×1 Math (`T=0`, 512 tok)** | 60.35 tok/s | **72.80 tok/s** | **+20.6%** |
| **×1 Prose (`T=1`, 512 tok)** | 49.38 tok/s | **60.25 tok/s** | **+22.0%** |
| **×1 Struct JSON (`T=0`, 512 tok)** | 49.83 tok/s | **64.40 tok/s** | **+29.2%** |
| **×1 4-Domain Mean** | 55.10 tok/s | **65.56 tok/s** | **+19.0%** |
| **×1 Vision (64×64 PNG)** | 49.91 tok/s | **71.67 tok/s** (`'Red'`) | **+43.6%** |
| **×2 Aggregate (per stream)** | 83.58 (`44.89`) tok/s | **87.17 (`48.29`) tok/s** | +4.3% |
| **×4 Aggregate (per stream)** | 137.08 (`36.89`) tok/s | **144.00 (`38.21`) tok/s** | **+5.0%** |
| **Cold Prefill (4K / 16K / 32K)** | 5,249 / 5,462 / 5,438 tok/s | **5,442 / 5,555 / 5,521 tok/s** | +1.5–3.7% |
| **Overthinking Audit (24 Qs, audited)** | 24/24 (`0` runaways, `135.5 s`) | **24/24 (`0` runaways, `96.4 s`)** | **-28.9% wall** |

![Mistral 5 Nano Optimization Ladder](results/chart_mistral5_progression_bw.png)

### Cold Long-Context Scaling (`1K → 500K`, `0%` Prefix Cache, `1M` Boot)

| Cold Prompt Length | TTFT | Cold Prefill | Decode | Needle Recall |
| ---: | ---: | ---: | ---: | :---: |
| `1,085` tok | 0.46 s | 2,356 tok/s | 67.4 tok/s | PASS |
| `37,060` tok | 6.48 s | **5,721 tok/s** | 77.7 tok/s | PASS |
| `74,219` tok | 13.35 s | 5,558 tok/s | **86.6 tok/s** | PASS |
| `148,480` tok | 28.49 s | 5,212 tok/s | 73.4 tok/s | PASS |
| `262,104` tok | 55.72 s | 4,704 tok/s | 53.0 tok/s | PASS |
| `499,939` tok | **127.25 s** | **3,929 tok/s** | **54.5 tok/s** | PASS |

- **Warm system-prompt prefix reuse (`config/flare-dgx-spark.toml`, `scheduler_checkpoint_extra_work_fraction = 0.25`):** 10.2K system prompt drops from `2,022 ms` cold → **`261 ms` warm** (`10,225/10,233` tokens cached, `7.7×` speedup).
- **Live memory footprint (`1M` context, `max_concurrency=8`, `--memory-limit -16G`, `--prefix-cache-memory 8G`):** `56.9 GiB` weights · `28.2 GiB` GPU KV (`4,655,040` FP8 tokens = `17.8×` 262K / `4.44×` 1M) + `7.0 GiB` host prefix cache (`14,918` slots) · `~15 GiB` `MemAvailable` · `21.7 s` cold boot.

## What's Inside

- `docker/Dockerfile` — `lmsysorg/sglang:latest` (CUDA 13.0, Python 3.12, `uv`, `protoc`, `ninja`, `libssl-dev`) + `liburing-dev` for clean container-side `ignition export` on Driver 580 hosts.
- `patches/02-hyperflare-recipes-gdp-mxfp8.patch` — opt-in `MISTRAL5_GDP_QUANT=mxfp8` for the 32 GDP projections (`sxuff`).
- `patches/03-hyperflare-recipes-mtp-k7.patch` — unlocks `max_draft_tokens=7` graphs so `MTP_DRAFT_TOKENS=0..7` is selectable at launch (`sxuff`).
- `patches/04-hyperflare-recipes-mxfp8-lm-head-32k-draft.patch` — opt-in `MISTRAL5_LM_HEAD_QUANT=mxfp8` (`1.61 GB → 0.81 GB`) and `MISTRAL5_DRAFT_VOCAB_FILE` (`432 MB → 56.6 MB` 32K NVFP4 draft head with exact `-inf` scatter).
- `tuning/draft-vocab-32768.json` — frequency-ranked 32,768-token Tekken subset (`sojufx`).
- `config/flare-dgx-spark.toml` — `reserve = "8G"` + `scheduler_checkpoint_extra_work_fraction = 0.25` (`Blackfrost`).
- `scripts/{build,export,serve}.sh` & `scripts/bench.py` — reproducible build, export, serve, and benchmark entry points.
- `results/` — raw JSON benchmark receipts and monochrome progression chart.

## Known Limits

- **TP=1 only for `MISTRAL5_DRAFT_VOCAB_FILE`:** the 32K draft-head slice currently guards `world_size == 1`. Unset `MISTRAL5_DRAFT_VOCAB_FILE` for multi-GPU TP.
- **`MTP_DRAFT_TOKENS=3` is recommended at `T=1.0`:** the exported core includes `k=0..7` graphs; `k=3` avoids `k=7` variance on `T=1.0` prose and multi-stream batches while keeping `60–73 tok/s` solo and `144 tok/s` at `×4`.
- **32K draft vocabulary bias:** non-English or rare technical tokens outside `tuning/draft-vocab-32768.json` cannot be drafted by MTP (they are still sampled cleanly by the full 262K target head via exact rejection sampling, just without speculative speedup on those specific tokens).
- **Driver 580 / CUDA 13.0 export:** `scripts/export.sh` pins `CUDA_HOME=/usr/local/cuda-13.0` and `TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas` inside the container and passes `--security-opt seccomp=unconfined` so `b12x`'s `io_uring` loader runs cleanly on host Driver 580.
- **License:** scripts and patches in this repo are Apache-2.0 (`LICENSE`, `NOTICE`). Mistral 5 Nano weights are governed by the Mistral 5 Ecosystem Open-Weight License.
