# Gaussamer

A gaussian splat viewer and renderer in Rust, built on [wgpu](https://wgpu.rs). It runs natively and in the browser.

- Loads PLY, `.splat`, [SPZ v4](https://github.com/nianticlabs/spz) (`.spz`) and [PSPZ](https://github.com/SConsul/pspz) (`.pspz`)
- View-dependent color up to SH degree 3, with SH LOD and importance culling
- Orbit and fly cameras, plus a built-in frame profiler
- Progressive loading in the browser

## Install

### Viewer

```sh
cargo install gaussamer
gaussamer scene.ply
```

Requires Rust 1.96+. Drag to orbit, right-drag to pan, scroll to zoom, WASD to fly, and Tab for the profiler.

### Python

```sh
pip install gaussamer
```

```python
import gaussamer

scene = gaussamer.Scene.from_path("scene.ply")
pixels = scene.render(  # (720, 1280, 4) uint8 RGBA array
    eye=[3.0, 2.0, 5.0],
    target=[0.0, 0.0, 0.0],
    up=[0.0, 1.0, 0.0],
    fov_y_deg=60.0,
    width=1280,
    height=720,
)
```

Requires Python 3.9+. `gaussamer.Viewer` shows a scene live while you train; it needs the viewer above on your `PATH`.

## GPU support

| Platform | Backend |
|----------|---------|
| macOS | Metal |
| Linux | Vulkan |
| Windows | Vulkan or DX12 |
| Browser | WebGPU |

NVIDIA, AMD, Intel and Apple GPUs are used through these APIs. There is no CUDA backend.

Sorting and culling run on the CPU by default. Opt in to other render paths with Cargo features, e.g. `cargo install gaussamer --features gpu-cull`:

| Feature | Effect |
|---------|--------|
| `gpu-sort` | Sort on the GPU |
| `gpu-cull` | Cull and sort on the GPU |
| `lod` | `gpu-cull` plus hierarchical LOD |
| `tile-raster` | Experimental tile compositor |

## From source

The workspace expects the codec repos next to its crates:

```sh
git clone https://github.com/SConsul/gaussamer
cd gaussamer/rust
git clone https://github.com/SConsul/spz spz4
git clone https://github.com/SConsul/pspz
cargo run -p gaussamer -r -- scene.ply
```

- **Convert to PSPZ:** `cargo run -p gaussamer-io --bin to_pspz -r -- scene.ply`
- **Browser viewer:** see [web/README.md](https://github.com/SConsul/gaussamer/blob/main/web/README.md)
- **Benchmark:** `cargo run -p gaussamer-bench -r -- scene.ply`

## Crates

| Crate | Purpose |
|-------|---------|
| `gaussamer` | Interactive viewer |
| `gaussamer-render` | wgpu renderer |
| `gaussamer-gpu-sort` | GPU radix sort |
| `gaussamer-io` | Scene loaders and PSPZ converter |
| `gaussamer-types` | Shared data types |
| [`spz4`](https://github.com/SConsul/spz) | SPZ v4 codec |
| [`pspz`](https://github.com/SConsul/pspz) | Progressive SPZ codec |

## License

MIT or Apache-2.0, at your option. `gaussamer-render` includes Apache-2.0 code from [web-splat](https://github.com/KeKsBoTer/web-splat).
