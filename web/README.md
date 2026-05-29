# gsplat-viewer in the browser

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
cd rust && cargo run -p gsplat-serve -r -- ../data/luigi.ply
```

Then open <http://localhost:8000/> — the server redirects you to
`?scene=luigi.ply` automatically. The scene file is read directly from
wherever you point it; nothing gets copied.

Custom port:

```sh
cargo run -p gsplat-serve -r -- ../data/luigi.ply --port 9000
```

## URL parameters

- `?scene=<filename>` — picks the file to fetch. `gsplat-serve` auto-redirects
  `/` to this query with the basename of the file it was launched with, so you
  don't normally type this.

## Controls

- LMB drag — orbit yaw/pitch
- Scroll — zoom
- TAB — toggle the slide-up profiler panel
- ←/→ — switch profiler tabs
- P — pause/resume the frame-history capture
- Click a bar in the timeline — pin that frame for inspection

## Layout

```
web/
  index.html         — entry page (loads pkg/gsplat_web.js, has #gsplat-canvas)
  build.sh           — cargo build --target wasm32 + wasm-bindgen
  pkg/               — generated; the wasm + JS glue (gitignored)
data/                — scene .ply / .splat files (gitignored, served read-only)
```

`gsplat-serve` (the workspace's `cargo run -p gsplat-serve`) sets
`Cross-Origin-Opener-Policy: same-origin` +
`Cross-Origin-Embedder-Policy: require-corp` on every response, which
unlocks `SharedArrayBuffer` — required by `wasm-bindgen-rayon` to share
the wasm linear memory across the Web Workers in its thread pool.

## Threading

The bundle ships a `wasm-bindgen-rayon` thread pool sized from
`navigator.hardwareConcurrency` (capped at 8). `gsplat-web::start()` awaits
`initThreadPool(...)` before doing any rayon work, so the per-frame cull +
depth sort and the load-time PLY/splat parse all parallelize across
workers. With COOP/COEP misconfigured the pool init will throw a
`SharedArrayBuffer is not defined` — that's the symptom to look for.

Each load logs IO timings to the browser console as
`gsplat-web: io.<key>=<value>` (pool size, pool init ms, fetch ms,
parse ms, scene file MB, fetch MB/s). The viewer's "IO" sidebar tab (toggle
with TAB) shows the same plus `renderer_init_ms` and `build_resources_ms`.
