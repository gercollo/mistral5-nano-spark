#!/usr/bin/env bash
set -euo pipefail

# Serve any native MXFP4/MXFP8 Mistral 5 Nano checkpoint directly via Sparkles W21A (--arch m5)
# with zero export step, zero Docker at runtime, 1M VMM paged FP8 KV, Pixtral FP8 vision,
# adaptive MTP k<=7, and 64 in-VRAM prefix checkpoints.
# Note: --kv-disk-dir is intentionally omitted because periodic .skv spills throttle
# long cold prefills (248K prefill dropped from 6,081 to 1,959 tok/s when enabled).

SPARKLES_DIR="${SPARKLES_DIR:-$HOME/sparkles}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B-A7B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DENSE_MODE="${DENSE_MODE:-auto}"          # auto = Wave 20.1 NVFP4+MXFP8 prefill; fp8 = MXFP8 decode
MAX_BATCH="${MAX_BATCH:-16}"
MAX_CTX="${MAX_CTX:-1048576}"
PREFIX_SLOTS="${PREFIX_SLOTS:-64}"
export SPARKLES_M5_SHARE_MS="${SPARKLES_M5_SHARE_MS:-30000}"
export SPARKLES_M5_PATTERN="${SPARKLES_M5_PATTERN:-1}"

# This touches only the proposal head. Unset the packing flag for baseline:
# the native switch tests presence, not the value of the variable.
case "${PACKED_SAMPLED_DRAFT:-1}" in
  1) export NC_SHORTLIST=49280 NC_PACK_DRAFT_HEAD=1 ;;
  0) unset NC_SHORTLIST NC_PACK_DRAFT_HEAD ;;
  *) echo 'PACKED_SAMPLED_DRAFT must be 0 or 1' >&2; exit 2 ;;
esac

if [[ ! -f "$MODEL_DIR/params.json" ]]; then
  echo "Model directory missing params.json: $MODEL_DIR" >&2
  exit 1
fi

# Sparkles checks config.json before params.json; if a minimal stub config.json exists
# (e.g. from HyperFlare export), use a clean symlink directory omitting config.json so
# params.json (SDSA, FP8 KV, MTP, Pixtral vision) is parsed in full.
SERVE_DIR="$MODEL_DIR"
if [[ -f "$MODEL_DIR/config.json" && "$(wc -c < "$MODEL_DIR/config.json")" -lt 256 ]]; then
  SERVE_DIR="${MODEL_DIR}-sparkles"
  rm -rf "$SERVE_DIR"
  mkdir -p "$SERVE_DIR"
  for f in "$MODEL_DIR"/*; do
    base="$(basename "$f")"
    [[ "$base" == "config.json" ]] && continue
    ln -s "$f" "$SERVE_DIR/$base"
  done
fi

exec "$SPARKLES_DIR/build/sparkles_server" \
  --arch m5 \
  --model "$SERVE_DIR" \
  --model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --dense-mode "$DENSE_MODE" \
  --vision-fp8 \
  --max-batch "$MAX_BATCH" \
  --max-ctx "$MAX_CTX" \
  --prefix-cache-slots "$PREFIX_SLOTS"
