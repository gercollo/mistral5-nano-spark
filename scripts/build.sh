#!/usr/bin/env bash
set -euo pipefail

# Build HyperFlare (pure-Rust flare CLI + patched recipes + flashinfer b12x)
# inside a CUDA 13.0 Ubuntu 24.04 container so DGX Spark Driver 580 hosts do not
# require modifying host apt packages.

ROOT="${FLARE_WORK_DIR:-$HOME/mistral5-hyperflare}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${BUILDER_IMAGE:-mistral5-hyperflare-builder:latest}"
CUDA_HOME_IN_CONTAINER="${CUDA_HOME_IN_CONTAINER:-/usr/local/cuda-13.0}"

mkdir -p "$ROOT"

echo "[1/5] Building builder image ($IMAGE)..."
docker build -t "$IMAGE" "$REPO_DIR/docker"

echo "[2/5] Cloning pinned upstream repositories into $ROOT..."
[[ -d "$ROOT/hyperflare" ]] || git clone https://github.com/NVIDIA/hyperflare-inference.git "$ROOT/hyperflare"
git -C "$ROOT/hyperflare" checkout --force --detach f8be69c0a6ad9082b40cc343681c7c7e7b682e80

[[ -d "$ROOT/recipes" ]] || git clone https://github.com/k3wio/hyperflare-recipes.git "$ROOT/recipes"
git -C "$ROOT/recipes" fetch --all --quiet
git -C "$ROOT/recipes" config user.name "builder"
git -C "$ROOT/recipes" config user.email "builder@local"
git -C "$ROOT/recipes" checkout -B spark-fasthead c379b89a

echo "[3/5] Stacking k3wio Mistral 5 PRs (#527, #524, #522) + local patches..."
for sha in d184e7dc e1f62b4a 916599a1; do
  if ! git -C "$ROOT/recipes" cherry-pick "$sha"; then
    for f in $(git -C "$ROOT/recipes" diff --name-only --diff-filter=U); do
      if [[ "$f" == tests/* || "$f" == docs/* ]]; then
        git -C "$ROOT/recipes" checkout --theirs "$f"
        git -C "$ROOT/recipes" add "$f"
      else
        echo "Unexpected conflict in $f" >&2
        exit 1
      fi
    done
    git -C "$ROOT/recipes" commit --no-edit
  fi
done
git -C "$ROOT/recipes" am --3way \
  "$REPO_DIR/patches/02-hyperflare-recipes-gdp-mxfp8.patch" \
  "$REPO_DIR/patches/03-hyperflare-recipes-mtp-k7.patch" \
  "$REPO_DIR/patches/04-hyperflare-recipes-mxfp8-lm-head-32k-draft.patch"

echo "[4/5] Stacking k3wio FlashInfer b12x PRs (#594, #591, #592, #593)..."
[[ -d "$ROOT/flashinfer" ]] || git clone https://github.com/k3wio/flashinfer.git "$ROOT/flashinfer"
git -C "$ROOT/flashinfer" fetch --all --quiet
git -C "$ROOT/flashinfer" config user.name "builder"
git -C "$ROOT/flashinfer" config user.email "builder@local"
git -C "$ROOT/flashinfer" checkout -B spark-fasthead 69ede0835
for sha in 3961379f9 7458fec64 235be29fa 7b23719d1; do
  git -C "$ROOT/flashinfer" cherry-pick "$sha"
done
git -C "$ROOT/flashinfer" submodule update --init --depth 1 3rdparty/cccl 3rdparty/cutlass 3rdparty/spdlog
mkdir -p "$ROOT/flashinfer/flashinfer/data"
for pair in "csrc:../../csrc" "include:../../include" "cccl:../../3rdparty/cccl" "cutlass:../../3rdparty/cutlass" "spdlog:../../3rdparty/spdlog"; do
  name="${pair%%:*}"; target="${pair#*:}"
  [[ -e "$ROOT/flashinfer/flashinfer/data/$name" ]] || ln -s "$target" "$ROOT/flashinfer/flashinfer/data/$name"
done

python3 - "$ROOT" << 'PY'
import pathlib, re, sys
ws = pathlib.Path(sys.argv[1])
fi = ws / "hyperflare/pyproject.toml"
fi.write_text(re.sub(r"flashinfer-python\s*=\s*\{[^}]+\}", 'flashinfer-python = { path = "../flashinfer", editable = true }', fi.read_text()))
rec = ws / "recipes/pyproject.toml"
t = rec.read_text()
t = re.sub(r"ignition\s*=\s*\{[^}]+\}", 'ignition = { path = "../hyperflare", editable = true }', t)
t = re.sub(r"flare-heliopause\s*=\s*\{[^}]+\}", 'flare-heliopause = { path = "../hyperflare/heliopause" }', t)
if "flare-heliopause =" not in t:
    t = t.replace('ignition = { path = "../hyperflare", editable = true }', 'ignition = { path = "../hyperflare", editable = true }\nflare-heliopause = { path = "../hyperflare/heliopause" }')
t = re.sub(r"flashinfer-python\s*=\s*\{[^}]+\}", 'flashinfer-python = { path = "../flashinfer", editable = true }', t)
rec.write_text(t)
PY

echo "[5/5] Compiling flare CLI and syncing recipes Python venv inside container..."
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$HOME:$HOME" \
  -e HOME="$HOME" \
  -e CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}" \
  -e RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" \
  -e PATH="${CARGO_HOME:-$HOME/.cargo}/bin:/usr/local/bin:/usr/local/cuda/bin:/usr/bin:/bin" \
  -e CUDA_HOME="$CUDA_HOME_IN_CONTAINER" \
  --entrypoint bash "$IMAGE" -c "
    set -euo pipefail
    cargo build --release --manifest-path '$ROOT/hyperflare/flare-cli/Cargo.toml'
    cd '$ROOT/recipes'
    rm -f uv.lock
    uv sync --python /usr/bin/python3.12
  "

echo "Build complete. Binary: $ROOT/hyperflare/flare-cli/target/release/flare"
