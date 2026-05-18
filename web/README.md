# gsplat-viewer in the browser

WebGPU-only. Tested in Chrome 113+ / Edge 113+ / Safari Tech Preview / Firefox Nightly with `dom.webgpu.enabled`.

## One-time setup

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli   # must match the wasm-bindgen crate version
```

## Build + run

```sh
./web/build.sh
cd rust && cargo run -p gsplat-serve -r -- ../web ../data
```

Then open <http://localhost:8000/?scene=luigi.ply>. Scene files live in `data/` —
they're served in place; no copy into `web/` needed. Pass any extra dirs as more
positional args to `gsplat-serve`; lookups try them in order.

## URL parameters

- `?scene=<filename>` — picks the file to fetch (resolved against each dir passed
  to `gsplat-serve` in order). Defaults to `scene.ply`.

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

`gsplat-serve` (the workspace's `cargo run -p gsplat-serve`) sets `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp` on every response, which unlocks `SharedArrayBuffer` so a future rayon-on-wasm pass can use it for the depth sort.
