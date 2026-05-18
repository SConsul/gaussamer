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
cp data/luigi.ply web/                # any .ply or .splat
cd rust && cargo run -p gsplat-serve -r -- ../web
```

Then open <http://localhost:8000/?scene=luigi.ply>.

## URL parameters

- `?scene=<filename>` — picks the file under `web/` to fetch. Defaults to `scene.ply`.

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
  *.ply / *.splat    — scene files placed here for fetch() (gitignored)
```

`gsplat-serve` (the workspace's `cargo run -p gsplat-serve`) sets `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp` on every response, which unlocks `SharedArrayBuffer` so a future rayon-on-wasm pass can use it for the depth sort.
