#!/usr/bin/env bash
set -euo pipefail

# Build devteapot/Sparkles (--arch m5) for DGX Spark GB10 (sm_121a) on Driver 580 / CUDA 13.0.
# Applies patches/01-sparkles-cuda130-ptx88-compat.patch (45-site PTX 8.8 polyfill for
# cvt.rn.bf16x2.e4m3x2 / cvt.rn.bf16x2.e2m1x2) and compiles natively against CUDA 13.0 inside
# the builder container. Patches 05–07 add packed drafts, prefix reuse and pattern drafting.

SPARKLES_DIR="${SPARKLES_DIR:-$HOME/sparkles}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${BUILDER_IMAGE:-mistral5-hyperflare-builder:latest}"
CUDA_HOME_IN_CONTAINER="${CUDA_HOME_IN_CONTAINER:-/usr/local/cuda-13.0}"
SPARKLES_COMMIT="${SPARKLES_COMMIT:-d25a4b0}"

echo "[1/3] Ensuring builder image ($IMAGE)..."
docker build -t "$IMAGE" "$REPO_DIR/docker"

echo "[2/3] Cloning devteapot/Sparkles @ $SPARKLES_COMMIT into $SPARKLES_DIR..."
if [[ ! -d "$SPARKLES_DIR" ]]; then
  git clone https://github.com/devteapot/Sparkles.git "$SPARKLES_DIR"
fi
git -C "$SPARKLES_DIR" fetch --quiet
git -C "$SPARKLES_DIR" checkout --force "$SPARKLES_COMMIT"
git -C "$SPARKLES_DIR" apply "$REPO_DIR/patches/01-sparkles-cuda130-ptx88-compat.patch"

git -C "$SPARKLES_DIR" apply "$REPO_DIR/patches/05-sparkles-packed-sampled-draft.patch"
git -C "$SPARKLES_DIR" apply "$REPO_DIR/patches/06-sparkles-shared-tool-prefix.patch"

git -C "$SPARKLES_DIR" apply "$REPO_DIR/patches/07-sparkles-agent-cache-and-patterns.patch"
# Track the new header in this dedicated checkout so the next forced checkout resets it.
git -C "$SPARKLES_DIR" add -N src/models/m5/m5_pattern.h

echo "[3/3] Compiling Sparkles M5 binaries with CUDA 13.0 (sm_121a)..."
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$HOME:$HOME" \
  -w "$SPARKLES_DIR" \
  --entrypoint bash "$IMAGE" -c "
    set -euo pipefail
    make -j\$(nproc) CUDA_HOME='$CUDA_HOME_IN_CONTAINER' ENABLE_QWEN4=0 ENABLE_INKLING2=0 ENABLE_GLIMMER=0 ENABLE_M5=1 all
  "

ls -lh "$SPARKLES_DIR/build/sparkles_server" "$SPARKLES_DIR/build/m5_engine"
