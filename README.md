# Gaussamer

[![crates.io](https://img.shields.io/crates/v/gaussamer.svg)](https://crates.io/crates/gaussamer)
[![docs.rs](https://img.shields.io/docsrs/gaussamer)](https://docs.rs/gaussamer)
[![PyPI](https://img.shields.io/pypi/v/gaussamer.svg)](https://pypi.org/project/gaussamer/)
[![CI](https://github.com/SConsul/gaussamer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SConsul/gaussamer/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/gaussamer.svg)](#license)

**A fast [3D gaussian splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) viewer and renderer in Rust, for desktop, the browser and Python.**

Gaussian splatting represents a captured scene as millions of soft, coloured ellipsoids. Gaussamer opens those scenes and draws them in real time on any modern GPU. It is built on [wgpu](https://wgpu.rs), so one renderer covers Metal, Vulkan, DX12 and WebGPU. On NVIDIA GPUs you can build it with [CUDA](#cuda-experimental) instead.

Use it as an app to look at scenes, as a Python package to render or watch training, or as a set of crates to build on.

## Features

- **GPU-driven:** culling and depth sorting run in compute shaders, and splats that would not be drawn are dropped before the sort
- **Common formats:** reads PLY, `.splat`, [SPZ v4](https://crates.io/crates/spz4) and [PSPZ](https://crates.io/crates/pspz)
- **Progressive loading:** in the browser, SPZ and PSPZ scenes appear before the download finishes
- **View-dependent colour:** spherical harmonics up to degree 3, simplified for small splats
- **Optional CUDA backend:** a separate renderer for NVIDIA GPUs, with no wgpu in the build
- **Python bindings:** render to NumPy arrays, or stream a scene to a live window while you train
- **Built-in profiler:** per-frame CPU and GPU timings from [vor](https://crates.io/crates/vor), one key away

## Quick start

### Viewer

```sh
cargo install gaussamer
gaussamer scene.ply
```

Requires Rust 1.101+.

| Input | Action |
|-------|--------|
| Drag / right-drag / scroll | Orbit / pan / zoom |
| `W` `A` `S` `D`, `Q` `E` | Fly |
| `I` `J` `K` `L`, `U` `O` | Rotate and roll |
| Ctrl+click | Orbit around the splat under the cursor |
| `R` | Auto-orbit |
| Double-click or `Home` | Reset the view |
| `Tab` | Profiler |
| Touch: one finger / two fingers / double-tap | Orbit / pinch to zoom and pan / reset the view |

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

Requires Python 3.9+. See the [Python README](https://github.com/SConsul/gaussamer/blob/main/rust/gaussamer-py/README.md) for the live viewer.

### Rust

```sh
cargo add gaussamer-io gaussamer-render
```

[`gaussamer-render`](https://crates.io/crates/gaussamer-render) has an example that renders a scene to pixels.

### Browser

See [web/README.md](https://github.com/SConsul/gaussamer/blob/main/web/README.md) to build and serve the WebGPU viewer.

## Crates

Each part is published separately, so you can depend on only what you need.

| Crate | What it does | Docs |
|-------|--------------|------|
| [`gaussamer`](https://crates.io/crates/gaussamer) | Interactive viewer | [docs](https://docs.rs/gaussamer) |
| [`gaussamer-render`](https://crates.io/crates/gaussamer-render) | Renderer on wgpu or CUDA, on screen or headless | [docs](https://docs.rs/gaussamer-render) |
| [`gaussamer-io`](https://crates.io/crates/gaussamer-io) | Scene loaders and the `to_pspz` converter | [docs](https://docs.rs/gaussamer-io) |
| [`gaussamer-gpu-sort`](https://crates.io/crates/gaussamer-gpu-sort) | GPU radix sort without subgroups | [docs](https://docs.rs/gaussamer-gpu-sort) |
| [`gaussamer-types`](https://crates.io/crates/gaussamer-types) | Shared scene data types | [docs](https://docs.rs/gaussamer-types) |
| [`spz4`](https://crates.io/crates/spz4) | SPZ v4 encoder and streaming decoder ([repo](https://github.com/SConsul/spz)) | [docs](https://docs.rs/spz4) |
| [`pspz`](https://crates.io/crates/pspz) | Progressive, tiered splat format ([repo](https://github.com/SConsul/pspz)) | [docs](https://docs.rs/pspz) |

## GPU support

| Platform | Backend |
|----------|---------|
| macOS | Metal |
| Linux | Vulkan |
| Windows | Vulkan or DX12 |
| Browser | WebGPU |

Set `GSPLAT_GPU_SORT=0` to cull and sort on the CPU instead.

### CUDA (experimental)

From version 0.4.0, on Linux and Windows with an NVIDIA GPU, you can build with CUDA in place of wgpu:

```sh
cargo install gaussamer --no-default-features --features cuda
```

It needs the NVIDIA driver (525 or newer), but not the CUDA toolkit. This viewer has the same camera controls, without the profiler, Ctrl+click, `Home` or touch. With both features enabled, CUDA is used.

Time to render a 1920×1080 frame into CPU memory on an RTX 4090, over six views per scene:

| Scene | Splats | CUDA | wgpu (Vulkan) |
|-------|--------|------|---------------|
| luigi | 15 k | 0.7-1.3 ms | 1.3-3.2 ms |
| train | 1.1 M | 0.5-0.6 ms | 0.9 ms |
| Sutro Tower | 2.0 M | 0.9-1.3 ms | 1.1-1.4 ms |
| garden | 5.8 M | 0.8-1.5 ms | 1.1-1.6 ms |

This suits Python and headless rendering. On screen, wgpu skips the copy to CPU memory and CUDA does not.

## Cargo features

| Feature | Default | Effect |
|---------|---------|--------|
| `wgpu` | yes | Render with wgpu |
| `cuda` | no | Render with CUDA; add `--no-default-features` to leave wgpu out |
| `lod` | no | Hierarchical level of detail; mainly helps degree-3 scenes |
| `tile-raster` | no | Experimental tile compositor |

## Building from source

The workspace expects the codec repos next to its crates:

```sh
git clone https://github.com/SConsul/gaussamer
cd gaussamer/rust
git clone https://github.com/SConsul/spz spz4
git clone https://github.com/SConsul/pspz
cargo run -p gaussamer -r -- scene.ply
```

To benchmark a scene, run `cargo run -p gaussamer-bench -r -- scene.ply`.

## License

Licensed under either of [Apache License 2.0](https://github.com/SConsul/gaussamer/blob/main/LICENSE-APACHE) or [MIT](https://github.com/SConsul/gaussamer/blob/main/LICENSE-MIT), at your option. `gaussamer-render` includes Apache-2.0 code from [web-splat](https://github.com/KeKsBoTer/web-splat).
