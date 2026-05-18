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
echo "Build complete. Serve $ROOT/web/ + $ROOT/data/ with the bundled Rust server:"
echo "  cd $ROOT/rust && cargo run -p gsplat-serve -r -- $ROOT/web $ROOT/data"
echo "Then open http://localhost:8000/?scene=<your-scene.ply>"
echo "Files in $ROOT/data/ (or anywhere passed as extra dir) are served as-is — no copy needed."
