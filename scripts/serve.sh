#!/usr/bin/env bash
set -euo pipefail

# Serve an exported Mistral 5 Nano HyperFlare core natively on DGX Spark (zero Docker/Python at runtime).

ROOT="${FLARE_WORK_DIR:-$HOME/mistral5-hyperflare}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FLARE="${FLARE_BIN:-$ROOT/hyperflare/flare-cli/target/release/flare}"
CORE_DIR="${CORE_DIR:-}"
CFG="${FLARE_CONFIG:-$REPO_DIR/config/flare-dgx-spark.toml}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B-A7B}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-3}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-8G}"
MEMORY_LIMIT="${MEMORY_LIMIT:--16G}"

if [[ -z "$CORE_DIR" ]]; then
  CORE_DIR="$(find "$HOME/.cache/flare/cores/models" -maxdepth 3 -name model.safetensors -printf '%T@ %h\n' 2>/dev/null | sort -n | tail -n 1 | awk '{print $2}')"
fi
if [[ -z "$CORE_DIR" || ! -f "$CORE_DIR/model.safetensors" ]]; then
  echo "No exported Flare core found. Run scripts/export.sh first or set CORE_DIR." >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${FLARE_DEV_KEY_FINGERPRINT:-}" ]]; then
  EXTRA_ARGS+=(--dangerously-approve-key "$FLARE_DEV_KEY_FINGERPRINT" --dangerously-accept-publisher local-development)
fi

exec "$FLARE" run "$CORE_DIR" \
  --offline \
  --config "$CFG" \
  --gpus 0 \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --no-advertise \
  --max-concurrency "$MAX_CONCURRENCY" \
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
  --scheduler-policy interactive \
  --prefix-cache-memory "$PREFIX_CACHE_MEMORY" \
  --memory-limit "$MEMORY_LIMIT" \
  "${EXTRA_ARGS[@]}"
