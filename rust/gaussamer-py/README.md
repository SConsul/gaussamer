# gaussamer — Python bindings

Renders gaussian-splat scenes from Python via the same WGSL/wgpu backend as
`gaussamer-viewer` and `gaussamer-bench`.

## Build

Requires Python ≥ 3.9 and Rust toolchain.

```bash
pip install maturin numpy pillow
cd rust/gaussamer-py
maturin develop --release
```

This installs the `gaussamer` module into your active environment.

## Quick start

```python
import numpy as np
from PIL import Image
import gaussamer

scene = gaussamer.Scene.from_path("data/luigi.ply")
print(scene.count, scene.sh_degree, scene.bbox_min, scene.bbox_max)

pixels = scene.render(
    eye=[3.0, 2.0, 5.0],
    target=[0.0, 0.0, 0.0],
    up=[0.0, 1.0, 0.0],
    fov_y_deg=60.0,
    width=1280,
    height=720,
)
img = Image.frombytes("RGBA", (1280, 720), pixels)
img.save("frame.png")
```

`pixels` is raw `RGBA8` bytes, length `4 * width * height`.

## Examples

- `python/examples/render_to_png.py <scene> <out.png>` — single frame render.
- `python/examples/compare_viser.py <scene>` — fidelity (PSNR) + perf (p50,
  p95) comparison vs viser. Saves `gaussamer.png` and `viser.png`.

## viser comparison workflow

`viser`'s offscreen-render API has shifted across versions; the
`compare_viser.py` script attempts the modern path and falls back to letting
you supply a pre-captured viser PNG:

```bash
# auto-attempt viser render
python python/examples/compare_viser.py data/luigi.ply --bench-frames 100

# manual: capture viser → viser.png via browser/screenshot, then diff
python python/examples/compare_viser.py data/luigi.ply \
    --viser-png viser.png --bench-frames 100
```

Output reports per-renderer p50 / p95 frame times and PSNR between the two
rendered images.
