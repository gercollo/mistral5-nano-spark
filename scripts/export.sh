#!/usr/bin/env bash
set -euo pipefail

# Export an SM121 HyperFlare core with GDP MXFP8 + MXFP8 lm_head + 32K NVFP4 draft head.
# Runs inside the builder container with --security-opt seccomp=unconfined so b12x's
# io_uring weight loader builds and runs cleanly on DGX Spark Driver 580 / CUDA 13.0.

ROOT="${FLARE_WORK_DIR:-$HOME/mistral5-hyperflare}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${BUILDER_IMAGE:-mistral5-hyperflare-builder:latest}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}"
REPO_ID="${REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-2}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
GDP_QUANT="${MISTRAL5_GDP_QUANT:-mxfp8}"
LM_HEAD_QUANT="${MISTRAL5_LM_HEAD_QUANT:-mxfp8}"
DRAFT_VOCAB_FILE="${MISTRAL5_DRAFT_VOCAB_FILE:-$REPO_DIR/tuning/draft-vocab-32768.json}"
CUDA_HOME_IN_CONTAINER="${CUDA_HOME_IN_CONTAINER:-/usr/local/cuda-13.0}"

if [[ ! -f "$MODEL_DIR/params.json" ]]; then
  echo "Model directory missing params.json: $MODEL_DIR" >&2
  echo "Download a Mistral 5 Nano MXFP4/MXFP8 checkpoint first (e.g. mistralai/NemoChonk-Nano-95B-A7B-Preview)." >&2
  exit 1
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  printf '{"architectures": ["Mistral5ForConditionalGeneration"]}\n' > "$MODEL_DIR/config.json"
fi
if [[ -f "$MODEL_DIR/consolidated.safetensors.index.json" && ! -e "$MODEL_DIR/model.safetensors.index.json" ]]; then
  ln -s consolidated.safetensors.index.json "$MODEL_DIR/model.safetensors.index.json"
fi

docker run --rm \
  --gpus all \
  --ipc=host \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=65536:65536 \
  --user "$(id -u):$(id -g)" \
  -v "$HOME:$HOME" \
  -v "$REPO_DIR:$REPO_DIR:ro" \
  -e HOME="$HOME" \
  -e MISTRAL5_GDP_QUANT="$GDP_QUANT" \
  -e MISTRAL5_LM_HEAD_QUANT="$LM_HEAD_QUANT" \
  -e MISTRAL5_DRAFT_VOCAB_FILE="$DRAFT_VOCAB_FILE" \
  -e CUDA_HOME="$CUDA_HOME_IN_CONTAINER" \
  -e TRITON_PTXAS_PATH="$CUDA_HOME_IN_CONTAINER/bin/ptxas" \
  -e PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:48 \
  -e PYTHONUNBUFFERED=1 \
  --entrypoint "$ROOT/recipes/.venv/bin/ignition" \
  "$IMAGE" \
  export "$MODEL_DIR" \
  --repo-id "$REPO_ID" \
  --gpus 0 \
  --max-concurrency "$MAX_CONCURRENCY" \
  --image-concurrency "$IMAGE_CONCURRENCY" \
  --prefill-chunk-size 4096 \
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
  --speculative-token-capacity 64 \
  --draft-head-quantization nvfp4 \
  --include-no-mtp \
  --autotune-effort default \
  --verbose
