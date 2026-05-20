#!/usr/bin/env python3
"""Minimal render example: load a scene, render one frame, save a PNG.

Build first:  cd rust/gsplat-py && maturin develop --release
Run:          python python/examples/render_to_png.py ../../data/luigi.ply out.png
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import gsplat_rs


def main(scene_path: str, out_path: str) -> None:
    scene = gsplat_rs.Scene.from_path(scene_path)
    print(f"loaded {scene.count} splats, sh_degree={scene.sh_degree}")
    print(f"bbox: {scene.bbox_min} → {scene.bbox_max}")

    # Auto-frame: stand off by 1.5 × bbox diagonal from the center.
    bbox_min = np.array(scene.bbox_min)
    bbox_max = np.array(scene.bbox_max)
    center = (bbox_min + bbox_max) * 0.5
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    eye = center + np.array([0.0, 0.2, 1.0]) * (diag * 1.5)

    w, h = 1280, 720
    pixels = scene.render(
        eye=eye.tolist(),
        target=center.tolist(),
        up=[0.0, 1.0, 0.0],
        fov_y_deg=60.0,
        width=w,
        height=h,
    )
    img = Image.frombytes("RGBA", (w, h), pixels)
    img.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
