# gaussamer

Render gaussian splat scenes from Python on Metal, Vulkan or DX12.

```sh
pip install gaussamer
```

```python
from PIL import Image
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
Image.fromarray(pixels).save("frame.png")
```

`Scene.from_path` reads PLY, `.splat`, `.spz` and `.pspz`. `Scene.from_numpy` takes arrays.

## Live viewer

`Viewer` opens a window you can update while training. It needs the native viewer on your `PATH`: `cargo install gaussamer`.

```python
viewer = gaussamer.Viewer()
viewer.update(positions, rotations, scales, sh_dc, opacity)
viewer.close()
```

## From source

With Rust 1.101+, from a [source checkout](https://github.com/SConsul/gaussamer#building-from-source):

```sh
pip install maturin
cd rust/gaussamer-py
maturin develop --release
```

The PyPI package uses wgpu. To render with CUDA instead, on Linux or Windows with an NVIDIA GPU:

```sh
maturin develop --release --no-default-features --features cuda,extension-module
```

The Python API is the same.

See [the examples](https://github.com/SConsul/gaussamer/tree/main/rust/gaussamer-py/python/examples).
