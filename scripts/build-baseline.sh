#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE_DIR="${BASELINE_DIR:-$ROOT/benchmarks/raw/llama.cpp-baseline}"
PINNED_COMMIT="d2640767401fd480bd939b18209b460b57a648a4"

mkdir -p "$(dirname "$BASELINE_DIR")"
if [[ ! -d "$BASELINE_DIR/.git" ]]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$BASELINE_DIR"
fi
git -C "$BASELINE_DIR" fetch --depth 1 origin "$PINNED_COMMIT"
git -C "$BASELINE_DIR" checkout --detach "$PINNED_COMMIT"

cmake -S "$BASELINE_DIR" -B "$BASELINE_DIR/build" \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON
cmake --build "$BASELINE_DIR/build" --config Release -j"$(nproc)"

"$BASELINE_DIR/build/bin/llama-cli" --version | tee "$BASELINE_DIR/build/version.txt"
"$BASELINE_DIR/build/bin/llama-cli" --help | tee "$BASELINE_DIR/build/help.txt"
printf 'baseline ready: %s\n' "$BASELINE_DIR/build/bin/llama-cli"
