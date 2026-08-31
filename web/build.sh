#!/usr/bin/env bash
set -euo pipefail

# Build gaussamer-web for wasm + run wasm-bindgen + (optional) wasm-opt.
#
# Threading: this build uses wasm-bindgen-rayon. That requires:
#   1. The wasm `atomics` target feature, which means rebuilding std with
#      `-Z build-std` — only available on nightly.
#   2. Linker flags to emit *shared imported* memory (so workers can attach
#      to the same SharedArrayBuffer) and to export the TLS symbols that
#      wasm-bindgen needs to inject per-worker thread-id glue.
#   3. A post-bindgen patch that rewrites the `import('../../..')` in
#      `workerHelpers.js` (which only resolves with a bundler) to the
#      explicit `../../../gaussamer_web.js` so workers reach the main module
#      in a bundler-less / `--target web` setup.
#
# Required toolchain:
#   rustup toolchain install nightly
#   rustup +nightly target add wasm32-unknown-unknown
#   rustup +nightly component add rust-src
#   cargo install wasm-bindgen-cli
# Optional but recommended:
#   brew install binaryen   # provides `wasm-opt`
#
# The workspace stays on stable (see ../rust/rust-toolchain.toml); only this
# wasm build uses nightly via `cargo +nightly`.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/rust"

# +atomics + +bulk-memory + +mutable-globals are required by wasm-bindgen-rayon
# (workers share linear memory via SharedArrayBuffer and need atomic memory
# ops). +simd128 lets the compiler vectorize cull / sort hot loops; supported
# in Chrome 91+ / Firefox 89+ / Safari 16.4+.
#
# The link-args matter as much as the target-features:
# - `--shared-memory` + `--max-memory=4GB` tells lld to emit a shared memory
#   declaration. Without this you get a non-shared `(memory $0 N)` and the
#   browser throws "TypeError: ... is not a shared typed array" from
#   Atomics.waitAsync.
# - `--import-memory` makes the wasm import its memory from JS instead of
#   declaring it internally; wasm-bindgen *requires* this for threads
#   (`mem.import.is_some()` assertion in cli-support).
# - `--export=__heap_base / __data_end / __stack_pointer / __wasm_init_tls
#   / __tls_base / __tls_size / __tls_align` are the symbols wasm-bindgen's
#   thread transform needs to find. Without them you get
#   "failed to find `__heap_base` for injecting thread id" or
#   "failed to find `__wasm_init_tls`".
export RUSTFLAGS="${RUSTFLAGS:-} \
-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 \
-C link-arg=--shared-memory \
-C link-arg=--max-memory=4294967296 \
-C link-arg=--import-memory \
-C link-arg=--export=__heap_base \
-C link-arg=--export=__data_end \
-C link-arg=--export=__stack_pointer \
-C link-arg=--export=__wasm_init_tls \
-C link-arg=--export=__tls_base \
-C link-arg=--export=__tls_size \
-C link-arg=--export=__tls_align"

# `-Z build-std=panic_abort,std` rebuilds std with the atomics feature. This
# is a nightly-only flag (the `build-std` cargo feature itself is unstable),
# which is why we pin `+nightly` here even though the rest of the workspace
# compiles on stable.
# Default the web build to the GPU sort + GPU cull path on native (best
# current configuration on M3 Metal). Override with `GSPLAT_FEATURES`
# to switch — e.g. `GSPLAT_FEATURES="" ./web/build.sh` for the CPU
# fallback, or `GSPLAT_FEATURES="gpu-cull lod"` to try LOD on top.
FEATURES="${GSPLAT_FEATURES-gpu-cull}"
FEATURE_FLAG=()
if [[ -n "$FEATURES" ]]; then
  FEATURE_FLAG=(--features "$FEATURES")
fi

cargo +nightly build \
  --target wasm32-unknown-unknown \
  -Z build-std=panic_abort,std \
  -p gaussamer-web \
  "${FEATURE_FLAG[@]}" \
  --release

WASM_BG="$(command -v wasm-bindgen || true)"
if [[ -z "$WASM_BG" ]]; then
  echo "wasm-bindgen not found. Install with: cargo install wasm-bindgen-cli"
  exit 1
fi

# `--split-linked-modules` keeps the worker bootstrap snippet as a separate
# .js so the browser can load it as an ES module (wasm-bindgen-rayon needs
# this to spawn workers from the same script that runs the main thread).
"$WASM_BG" \
  --target web \
  --split-linked-modules \
  --out-dir "$ROOT/web/pkg" \
  --no-typescript \
  "target/wasm32-unknown-unknown/release/gaussamer_web.wasm"

# Post-bindgen patch: `workerHelpers.js` ships with `import('../../..')`,
# which only resolves correctly via a bundler that maps the package root
# to its main module. Without a bundler (our `--target web` setup) the
# browser tries to fetch `/pkg/` directly and fails with
# "Failed to fetch dynamically imported module". Rewriting it to the
# explicit filename is enough.
#
# Second patch: serialize the worker spawn. wasm-bindgen-rayon ships a
# `Promise.all(Array.from({length: N}, async () => new Worker(...)))`
# — Safari 26 hangs inside `WebAssembly.instantiate` when 8 workers
# concurrently instantiate the same shared module + memory (single
# worker is fine; Chrome / WebKit-trunk are unaffected). Rewriting the
# spawn to a sequential `for` loop that awaits each worker_ready before
# the next start costs ~a few ms per worker but makes Safari work.
for f in "$ROOT"/web/pkg/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js; do
  sed -i.bak "s|import('../../..')|import('../../../gaussamer_web.js')|" "$f"
  rm -f "$f.bak"
  python3 - "$f" <<'PY'
import re, sys, pathlib
p = pathlib.Path(sys.argv[1])
src = p.read_text()
pattern = re.compile(
    r'  _workers = await Promise\.all\(\n'
    r'    Array\.from\(\{ length: builder\.numThreads\(\) \}, async \(\) => \{\n'
    r'(?:.*\n)*?'
    r'      const worker = new Worker\(new URL\(\'\./workerHelpers\.js\', import\.meta\.url\), \{\n'
    r'        type: \'module\'\n'
    r'      \}\);\n'
    r'      worker\.postMessage\(workerInit\);\n'
    r'      await waitForMsgType\(worker, \'wasm_bindgen_worker_ready\'\);\n'
    r'      return worker;\n'
    r'    \}\)\n'
    r'  \);\n'
)
replacement = (
    "  // Serial spawn — Safari 26 hangs inside WebAssembly.instantiate when\n"
    "  // multiple workers concurrently instantiate the same shared\n"
    "  // Module + Memory. Awaiting each worker_ready before starting the\n"
    "  // next adds a few ms per worker but keeps Safari working.\n"
    "  _workers = [];\n"
    "  for (let __i = 0; __i < builder.numThreads(); __i++) {\n"
    "    const worker = new Worker(new URL('./workerHelpers.js', import.meta.url), { type: 'module' });\n"
    "    worker.postMessage(workerInit);\n"
    "    await waitForMsgType(worker, 'wasm_bindgen_worker_ready');\n"
    "    _workers.push(worker);\n"
    "  }\n"
)
new, n = pattern.subn(replacement, src)
if n != 1:
    print(f"workerHelpers.js: expected 1 Promise.all block, matched {n}", file=sys.stderr)
    sys.exit(1)
p.write_text(new)
PY
done

# Run wasm-opt if available. `--enable-threads` is what keeps the atomics
# feature live through the optimization passes; without it wasm-opt would
# strip the shared-memory imports.
WASM_OPT="$(command -v wasm-opt || true)"
WASM_OUT="$ROOT/web/pkg/gaussamer_web_bg.wasm"
if [[ -n "$WASM_OPT" ]]; then
  before=$(stat -f %z "$WASM_OUT" 2>/dev/null || stat -c %s "$WASM_OUT")
  "$WASM_OPT" -O3 \
    --enable-simd --enable-bulk-memory --enable-threads --enable-mutable-globals \
    -o "$WASM_OUT.opt" "$WASM_OUT"
  mv "$WASM_OUT.opt" "$WASM_OUT"
  after=$(stat -f %z "$WASM_OUT" 2>/dev/null || stat -c %s "$WASM_OUT")
  pct=$(awk "BEGIN{printf \"%.1f\", 100 - 100 * $after / $before}")
  echo "wasm-opt: $before -> $after bytes (-${pct}%)"
else
  size=$(stat -f %z "$WASM_OUT" 2>/dev/null || stat -c %s "$WASM_OUT")
  echo "wasm-opt not found; bundle is $size bytes unoptimized."
  echo "  brew install binaryen  # then re-run for a smaller / faster bundle"
fi

echo
echo "Build complete. Run the viewer with any local scene file:"
echo "  cd $ROOT/rust && cargo run -p gaussamer-serve -r -- $ROOT/data/luigi.ply"
echo "  cd $ROOT/rust && cargo run -p gaussamer-serve -r -- $ROOT/data/luigi.ply --port 9000"
echo "Then open http://localhost:8000/ -- it auto-redirects to ?scene=<file>."
echo "Threaded path needs COOP+COEP (gaussamer-serve already sends them)."
echo "Add ?threads=N (1..16) to override the auto-detected pool size."
