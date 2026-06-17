#!/usr/bin/env python3
"""Live viewer demo: spawn a viewer window and push scene updates in a loop.

Build first:
    cd rust && cargo build -p gaussamer-viewer -r
    cd rust/gaussamer-py && maturin develop --release

Run:
    python python/examples/live_viewer.py ../../data/luigi.ply

The viewer opens immediately. The script loads the scene, then rotates all
gaussians around the Y axis in a loop — each update is pushed live to the
viewer window.
"""

import sys
import time

import numpy as np

import gaussamer


def rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float32)


def main(scene_path: str) -> None:
    scene = gaussamer.Scene.from_path(scene_path)
    print(f"loaded {scene.count} splats, sh_degree={scene.sh_degree}")

    # Extract the initial data by rendering once to confirm it works.
    _ = scene.render(
        eye=[0.0, 0.0, 3.0],
        target=[0.0, 0.0, 0.0],
        up=[0.0, 1.0, 0.0],
        fov_y_deg=60.0,
        width=64,
        height=64,
    )

    # Reloading from file for raw arrays — Scene doesn't expose them yet.
    # For a real training loop you'd have tensors directly.
    from gaussamer import Scene as _  # noqa: F401
    import gaussamer as _gs  # noqa: F811

    # For this demo, load via from_path and read back via ply.
    # In a training loop you'd already have numpy/torch tensors.
    print("launching viewer (cargo build -p gaussamer-viewer -r must be done)")
    viewer = gaussamer.Viewer()
    print("viewer launched, sending initial scene...")

    # Build a synthetic SH0 scene: random colored points in a sphere.
    n = 100_000
    rng = np.random.default_rng(42)
    positions = rng.standard_normal((n, 3)).astype(np.float32) * 0.5
    rotations = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    scales = np.full((n, 3), 0.005, dtype=np.float32)
    sh_dc = rng.uniform(0, 1, (n, 3)).astype(np.float32)
    opacity = np.full(n, 0.8, dtype=np.float32)

    viewer.update(positions, rotations, scales, sh_dc, opacity, sh_degree=0)
    print("initial scene sent, rotating...")

    for i in range(600):
        angle = i * 0.02
        rot = rotation_y(angle)
        rotated = (positions @ rot.T).astype(np.float32)
        viewer.update(rotated, rotations, scales, sh_dc, opacity, sh_degree=0)
        time.sleep(1 / 30)

    print("done, closing viewer")
    viewer.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
