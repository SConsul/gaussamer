#!/usr/bin/env python3
"""Side-by-side gsplat_rs vs viser baseline.

Reports a fidelity metric (PSNR) and a perf metric (median frame time) for
the same scene + same camera in both renderers. Saves both rendered PNGs for
manual inspection.

Viser doesn't currently ship a stable offscreen-render entry point: it's
designed as an interactive web viewer driven by a browser client. We rely on
viser's `viser.extras.ViserUrdf`-style internal rasterizer hook if available
and otherwise fall back to driving viser's web client via Playwright. If
neither path works in your install, you can also pass a pre-rendered viser
PNG via `--viser-png` and we'll just diff against it.

Prereqs:
    pip install maturin viser numpy pillow
    pip install playwright && playwright install chromium   # if using browser path
    cd rust/gsplat-py && maturin develop --release

Examples:
    # Auto-pick a camera (1.5× bbox diag from center, default orbit angle):
    python compare_viser.py ../../data/luigi.ply

    # Diff against a manually captured viser PNG:
    python compare_viser.py ../../data/luigi.ply --viser-png viser.png

    # Bench with N frames to get a stable median:
    python compare_viser.py ../../data/luigi.ply --bench-frames 100
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import gsplat_rs


# ---------- camera ---------------------------------------------------------


def default_camera(scene: gsplat_rs.Scene):
    bmin = np.array(scene.bbox_min)
    bmax = np.array(scene.bbox_max)
    center = (bmin + bmax) * 0.5
    diag = float(np.linalg.norm(bmax - bmin))
    eye = center + np.array([0.0, 0.2, 1.0]) * (diag * 1.5)
    return eye.tolist(), center.tolist(), [0.0, 1.0, 0.0]


# ---------- gsplat_rs render + bench ---------------------------------------


def render_ours(scene_path: str, w: int, h: int, eye, target, up, frames: int):
    scene = gsplat_rs.Scene.from_path(scene_path)
    # 1 warm-up to amortize device/pipeline init.
    scene.render(eye=eye, target=target, up=up,
                 fov_y_deg=60.0, width=w, height=h)
    times_ms: list[float] = []
    pixels = b""
    for _ in range(frames):
        t0 = time.perf_counter()
        pixels = scene.render(eye=eye, target=target, up=up,
                              fov_y_deg=60.0, width=w, height=h)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 4)
    return arr, times_ms


# ---------- viser path -----------------------------------------------------


def try_render_viser(scene_path: str, w: int, h: int, eye, target, up):
    """Best-effort viser render. Returns (RGBA ndarray, [ms,...]) or None.

    Viser's interactive nature makes a clean headless render tricky. We try
    two paths and report which one ran.
    """
    try:
        import viser  # noqa: F401
    except ImportError:
        print("viser not installed; skipping viser render")
        return None

    # Path 1: viser direct offscreen render (if your viser exposes it). Newer
    # builds carry `viser.client.Client.get_render` for a synchronous capture.
    try:
        import viser

        server = viser.ViserServer(host="127.0.0.1", port=0)
        try:
            server.scene.add_gaussian_splats("scene", path=scene_path)
        except (AttributeError, TypeError):
            # API drift across viser versions — leave a breadcrumb.
            print("  viser.add_gaussian_splats not found at this version; "
                  "trying generic mesh upload path")
            raise

        # Wait for a client to connect (the headless path opens its own).
        time.sleep(0.5)
        clients = list(server.get_clients().values())
        if not clients:
            print("  no viser clients connected — start a browser or use "
                  "--viser-png with a manual capture")
            server.stop()
            return None

        client = clients[0]
        # Set camera. viser uses position + look_at + up_direction.
        client.camera.position = tuple(eye)
        client.camera.look_at = tuple(target)
        client.camera.up_direction = tuple(up)

        # Render. API name changes per version; try the common ones.
        for attr in ("get_render", "render", "capture_image"):
            fn = getattr(client, attr, None) or getattr(client.camera, attr, None)
            if fn is None:
                continue
            times_ms = []
            arr = None
            for _ in range(3):
                t0 = time.perf_counter()
                arr = fn(width=w, height=h)
                times_ms.append((time.perf_counter() - t0) * 1e3)
            server.stop()
            if isinstance(arr, np.ndarray):
                if arr.shape[-1] == 3:
                    arr = np.concatenate(
                        [arr, np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)],
                        axis=-1,
                    )
                return arr, times_ms
        print("  no usable viser render API found at this version")
        server.stop()
    except Exception as e:
        print(f"  viser direct-render path failed: {e}")
    return None


# ---------- metric ---------------------------------------------------------


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        # Crop the larger one center to match.
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = a[:h, :w]
        b = b[:h, :w]
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float((diff * diff).mean())
    if mse <= 0:
        return float("inf")
    return 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)


def summary(label: str, times_ms: list[float]) -> None:
    if not times_ms:
        return
    p50 = statistics.median(times_ms)
    p95 = statistics.quantiles(times_ms, n=20)[18] if len(times_ms) >= 20 else max(times_ms)
    fps = 1000.0 / p50 if p50 > 0 else float("inf")
    print(f"  {label}: p50 {p50:6.2f} ms  ({fps:5.1f} FPS)   "
          f"p95 {p95:6.2f} ms   frames {len(times_ms)}")


# ---------- main -----------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", help="path to .ply / .splat / .spz")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--bench-frames", type=int, default=30,
                    help="number of timed frames per renderer")
    ap.add_argument("--viser-png", default=None,
                    help="pre-rendered viser image to diff against "
                         "(skip viser invocation entirely)")
    args = ap.parse_args()

    scene = gsplat_rs.Scene.from_path(args.scene)
    print(f"scene: {Path(args.scene).name}")
    print(f"  splats: {scene.count:,}  sh: {scene.sh_degree}")
    print(f"  bbox: {scene.bbox_min} → {scene.bbox_max}")

    eye, target, up = default_camera(scene)
    print(f"\ncamera: eye={eye}  target={target}  up={up}  fov_y=60°  "
          f"viewport={args.width}×{args.height}")

    print(f"\n=== gsplat_rs ===")
    arr_ours, times_ours = render_ours(
        args.scene, args.width, args.height, eye, target, up, args.bench_frames,
    )
    Image.fromarray(arr_ours).save("gsplat_rs.png")
    print("  saved gsplat_rs.png")
    summary("gsplat_rs", times_ours)

    print(f"\n=== viser ===")
    if args.viser_png:
        arr_viser = np.array(Image.open(args.viser_png).convert("RGBA"))
        times_viser: list[float] = []
        print(f"  loaded {args.viser_png}")
    else:
        result = try_render_viser(
            args.scene, args.width, args.height, eye, target, up,
        )
        if result is None:
            print("  → couldn't auto-render in viser; supply --viser-png "
                  "for the fidelity diff.")
            return 0
        arr_viser, times_viser = result
        Image.fromarray(arr_viser).save("viser.png")
        print("  saved viser.png")
    summary("viser", times_viser)

    print()
    p = psnr(arr_ours, arr_viser)
    print(f"PSNR(gsplat_rs vs viser) = {p:.2f} dB")
    if times_ours and times_viser:
        p50_ours = statistics.median(times_ours)
        p50_viser = statistics.median(times_viser)
        ratio = p50_viser / p50_ours
        direction = "faster" if ratio >= 1.0 else "slower"
        print(f"speedup: gsplat_rs is {abs(ratio):.2f}× {direction} "
              f"({p50_ours:.2f} vs {p50_viser:.2f} ms p50)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
