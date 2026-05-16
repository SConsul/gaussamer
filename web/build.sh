#!/usr/bin/env bash
set -euo pipefail

# Build gsplat-web for wasm + run wasm-bindgen.
# Requires: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/rust"

cargo build --target wasm32-unknown-unknown -p gsplat-web --release

WASM_BG="$(command -v wasm-bindgen || true)"
if [[ -z "$WASM_BG" ]]; then
  echo "wasm-bindgen not found. Install with: cargo install wasm-bindgen-cli"
  exit 1
fi

"$WASM_BG" \
  --target web \
  --out-dir "$ROOT/web/pkg" \
  --no-typescript \
  "target/wasm32-unknown-unknown/release/gsplat_web.wasm"

echo
echo "Build complete. Serve $ROOT/web/ over HTTP (any static server works):"
echo "  cd $ROOT/web && python3 -m http.server 8000"
echo "Then open http://localhost:8000/?scene=<your-scene.ply>"
echo "Place .ply / .splat files inside $ROOT/web/ next to index.html."
