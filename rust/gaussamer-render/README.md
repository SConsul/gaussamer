# gaussamer-render

[![crates.io](https://img.shields.io/crates/v/gaussamer-render.svg)](https://crates.io/crates/gaussamer-render)
[![docs.rs](https://img.shields.io/docsrs/gaussamer-render)](https://docs.rs/gaussamer-render)

A gaussian splat renderer built on [wgpu](https://wgpu.rs), for Metal, Vulkan, DX12 and WebGPU, with an optional [CUDA](#cuda) backend.

- Culls and depth-sorts splats in compute shaders
- Shades view-dependent colour up to SH degree 3
- Draws headless, or into any `wgpu::TextureView` you provide

```rust,no_run
use std::path::Path;

use gaussamer_render::{Bbox, Camera, Renderer};

let scene = gaussamer_io::read_scene(Path::new("scene.ply"));
let (width, height) = (1280, 720);
let camera = Camera::fit_to_bbox(
    &Bbox::from_positions_robust(&scene.positions),
    width as f32 / height as f32,
);

let renderer = Renderer::new();
let splats = renderer.build_splats_resources(&scene);
let texture = renderer.make_output_texture(width, height);
let view = texture.create_view(&Default::default());
renderer.render_splats_to_view(&view, &splats, &camera, (width, height));

let rgba: Vec<u8> = renderer.read_back_texture(width, height, &texture);
```

To share a device with your own wgpu app, use `Renderer::from_device`.

## CUDA

With the `cuda` feature, `cuda::Renderer` renders on an NVIDIA GPU. To leave out wgpu:

```toml
gaussamer-render = { version = "0.4", default-features = false, features = ["cuda"] }
```

```rust,ignore
use gaussamer_render::cuda::Renderer;

let mut renderer = Renderer::new();
let splats = renderer.build_splats_resources(&scene);
let rgba: &[u8] = renderer.render(&splats, &camera, (width, height));
```

It needs only the NVIDIA driver (525 or newer), because the compiled kernels are included. After changing a kernel, rebuild them with `src/cuda/kernels/build_ptx.py`.

To compare speed and output with wgpu on your GPU, run this from the repository:

```sh
cargo run -r -p gaussamer-render --example compare_cuda --features cuda -- scene.ply output-folder
```

## Cargo features

At least one of `wgpu` and `cuda` must be enabled.

| Feature | Default | Effect |
|---------|---------|--------|
| `wgpu` | yes | The wgpu renderer |
| `cuda` | no | The CUDA renderer, in the `cuda` module |
| `cuda-cpu` | no | Runs the CUDA kernels on the CPU, for tests |
| `gpu-cull` | yes | Cull and sort on the GPU |
| `gpu-sort` | yes | Sort on the GPU |
| `lod` | no | Hierarchical level of detail |
| `tile-raster` | no | Experimental tile compositor |

Part of [Gaussamer](https://github.com/SConsul/gaussamer), a gaussian splat viewer and renderer.

## License

MIT or Apache-2.0, at your option, except for code from [web-splat](https://github.com/KeKsBoTer/web-splat), which is Apache-2.0.
