# gaussamer in the browser

WebGPU-only. Tested in Chrome 113+ / Edge 113+ / Safari Tech Preview / Firefox Nightly with `dom.webgpu.enabled`.

## One-time setup

The web build uses **nightly** Rust (only this build — the rest of the
workspace stays on stable) because [`wasm-bindgen-rayon`] needs
`-Z build-std` to rebuild `std` with the wasm `atomics` target feature.

[`wasm-bindgen-rayon`]: https://github.com/RReverser/wasm-bindgen-rayon

```sh
rustup toolchain install nightly
rustup +nightly target add wasm32-unknown-unknown
rustup +nightly component add rust-src
cargo install wasm-bindgen-cli   # must match the wasm-bindgen crate version
brew install binaryen            # optional: provides `wasm-opt`
```

## Build + run

```sh
./web/build.sh
cd rust && cargo run -p gaussamer-serve -r -- ../data/luigi.ply
```

### Renderer-path feature flags

The renderer paths (GPU sort, GPU cull, tile rasterizer, hierarchical
LOD) are now Cargo features instead of runtime env vars. `web/build.sh`
defaults to `--features gpu-cull` (the current best on M3 Metal).
Override via the `GSPLAT_FEATURES` env var:

```sh
GSPLAT_FEATURES=""               ./web/build.sh   # CPU sort path
GSPLAT_FEATURES="gpu-sort"       ./web/build.sh   # GPU sort, CPU cull
GSPLAT_FEATURES="gpu-cull"       ./web/build.sh   # GPU sort + GPU cull (default)
GSPLAT_FEATURES="gpu-cull lod"   ./web/build.sh   # +LOD (only wins on sh3 scenes)
```

Native builds use the same feature names directly:

```sh
cd rust && cargo run -p gaussamer-bench --release --features gpu-cull -- <scenes>
cd rust && cargo run -p gaussamer --release --features gpu-cull -- <scene>
```

Numeric tuning knobs that can't be expressed as features stay as env
vars: `GSPLAT_LOD_K` (cluster size, default 32), `GSPLAT_LOD_THRESH_PX`
(screen-radius threshold below which a cluster collapses to its summary,
default 8 px).

Then open <http://localhost:8000/> — the server redirects you to
`?scene=luigi.ply` automatically. The scene file is read directly from
wherever you point it; nothing gets copied.

Custom port:

```sh
cargo run -p gaussamer-serve -r -- ../data/luigi.ply --port 9000
```

## URL parameters

- `?scene=<filename>` — picks the file to fetch. `gaussamer-serve` auto-redirects
  `/` to this query with the basename of the file it was launched with, so you
  don't normally type this.

## Controls

- LMB drag — orbit yaw/pitch
- Scroll — zoom
- Touch — one finger orbits, two fingers pinch to zoom and pan, double-tap resets the view
- Double-click or Home — reset the view
- WASD + QE — fly the orbit target around (camera-relative)
- I/K, J/L, U/O — pitch / yaw / roll the camera by `ROT_STEP_RAD`
- C — dump the current camera as a `CameraPose` sidecar block to the
  browser console (or the native viewer's terminal). Paste into
  `<scene>.transform.txt` under the 4×4 to bake the load-time view.
- TAB — toggle the slide-up profiler panel
- ←/→ — switch profiler tabs
- P — pause/resume the frame-history capture
- Click a bar in the timeline — pin that frame for inspection

## Layout

```
web/
  index.html         — entry page (loads pkg/gaussamer_web.js, has #gaussamer-canvas)
  build.sh           — cargo build --target wasm32 + wasm-bindgen
  pkg/               — generated; the wasm + JS glue (gitignored)
data/                — scene .ply / .splat files (gitignored, served read-only)
```

`gaussamer-serve` (the workspace's `cargo run -p gaussamer-serve`) sets
`Cross-Origin-Opener-Policy: same-origin` +
`Cross-Origin-Embedder-Policy: require-corp` on every response, which
unlocks `SharedArrayBuffer` — required by `wasm-bindgen-rayon` to share
the wasm linear memory across the Web Workers in its thread pool.

## Threading

The bundle ships a `wasm-bindgen-rayon` thread pool sized from
`navigator.hardwareConcurrency` (capped at 8). `gaussamer-web::start()` awaits
`initThreadPool(...)` before doing any rayon work, so the per-frame cull +
depth sort and the load-time PLY/splat parse all parallelize across
workers. With COOP/COEP misconfigured the pool init will throw a
`SharedArrayBuffer is not defined` — that's the symptom to look for.

Each load logs IO timings to the browser console as
`gaussamer-web: io.<key>=<value>` (pool size, pool init ms, fetch ms,
parse ms, scene file MB, fetch MB/s). The viewer's "IO" sidebar tab (toggle
with TAB) shows the same plus `renderer_init_ms` and `build_resources_ms`.
