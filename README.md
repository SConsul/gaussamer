# Gaussamer

A gaussian splat renderer written in Rust. Runs natively on macOS/Windows/Linux and in the browser via WebGPU. Also ships as a Python package for headless rendering and live training-loop visualization.

Built on wgpu, so a single codebase covers Metal, Vulkan, DX12, and WebGPU with no platform-specific shader code.

## What it does

- Loads PLY, .splat, SPZ v4, and PSPZ files
- Renders with full SH-3 view-dependent color, alpha blending, and 4-tier SH LOD
- GPU frustum + importance cull and 2-pass indirect radix depth sort by default on native
  (CPU path via `GSPLAT_GPU_SORT=0`); splat quads are oriented rects sized per covariance
  eigenvalue, so elongated splats don't overdraw
- Interactive viewer with orbit/fly cameras, egui profiler overlay, and per-pass GPU
  timestamp telemetry (`GSPLAT_TS=1`)
- Web viewer with wasm threads, chunk-streaming decode (zstd decompression overlaps network
  arrival), progressive first-frame loading
- Python bindings for headless batch rendering (returns numpy RGBA arrays)

## Formats

**Read:** PLY, .splat, [SPZ v4](https://github.com/nianticlabs/spz) (Niantic, `.spz`), and gaussamer's own progressive PSPZ format (`.pspz`, magic `NGPR`).

**Write:** PSPZ only. Convert from any input format via `to_pspz`:

```
cargo run -p gaussamer-io --bin to_pspz -r -- scene.ply
```

### PSPZ format (`.pspz`)

Wire magic `NGPR` (Progressive SPZ — layers geometric tiers on top of the Niantic SPZ v4 per-stream encodings). Importance-sorted splats in geometric tiers, each tier a single ZSTD blob. The single encoding target for gaussamer — a flat (non-progressive) file is just a single-tier PSPZ.

```text
[ Header         | 16 B ]
[ Tier TOC       | num_tiers × 12 B ]
[ Tier 0 (ZSTD)  | most important splats ]
[ Tier 1 (ZSTD)  | next batch ]
  ...
[ Tier N (ZSTD)  | least important splats ]
```

**Header** (16 bytes, little-endian):

| Offset | Size | Field |
|--------|------|-------|
| 0 | 4 | Magic `b"NGPR"` |
| 4 | 4 | Version (u32, currently 1) |
| 8 | 4 | Total splat count (u32) |
| 12 | 1 | SH degree (0-3) |
| 13 | 1 | Number of tiers |
| 14 | 1 | Flags (bit 0 = spatial, bit 1 = byte-shuffle, bit 2 = adaptive PQ) |
| 15 | 1 | Reserved |

**Tier TOC** (12 bytes per tier):

| Offset | Size | Field |
|--------|------|-------|
| 0 | 4 | Splat count in this tier (u32) |
| 4 | 4 | Compressed size in bytes (u32) |
| 8 | 4 | Uncompressed size in bytes (u32) |

**Per-tier blob** (attribute-major, then ZSTD-22 compressed):

| Attribute | Encoding | Bytes/splat |
|-----------|----------|-------------|
| Positions | 24-bit fixed-point × 3 (fractional_bits=12), byte-shuffled | 9 |
| Alphas | `round(sigmoid(logit) × 255)` | 1 |
| Colors | `round((sh_dc × 0.15 + 0.5) × 255)` × 3, byte-shuffled | 3 |
| Scales | `round((log_scale + 10) × 16)` × 3, byte-shuffled | 3 |
| Rotations | smallest-three quaternion, 8-bit byte-aligned `[idx, v0, v1, v2]`, byte-shuffled | 4 |
| SH rest | `round(sh × 128 + 128)` per coefficient | degree-dependent |

Byte-shuffle (flag bit 1) is an HDF5-style byte transpose: an N×B array of N elements of B bytes each is transposed to B×N, grouping same-significance bytes for better ZSTD compression. Rotation encoding uses byte-aligned 8-bit components instead of the bit-packed 10-bit format in SPZ v4, trading ~0.2% precision for ~30% better compressibility under byte-shuffle.

Uncompressed: 20 B/splat at SH-0, 65 B/splat at SH-3. ZSTD-22 typically achieves 8-15× on top of quantization.

**Encoder options:**

- **Tier fractions** — default `[0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0]` for progressive streaming; `[1.0]` for a flat (non-progressive) file.
- **Ordering** — importance (default), frustum-aware spatial, or view-dependent. Controls which splats land in early tiers.
- **Morton reorder** — applied within each tier for spatial locality (improves ZSTD match finding).
- **SH sparsification** — coefficients below 0.05 are zeroed before encoding, producing ZSTD-friendly runs of the zero byte.
- **Adaptive PQ** — product quantization for SH rest coefficients. Splits the SH vector into 5-dimensional subspaces, clusters each into 256 centroids via k-means, and stores 1 byte per subspace per splat. Applied per tier only when the PQ-compressed size beats raw by ≥ 10% and the tier has ≥ 100K splats; otherwise falls back to raw SH. Decoder auto-detects PQ vs raw from the uncompressed size.
- **Byte-shuffle** — HDF5-style byte transpose for positions, colors, scales, and rotations.

A streaming reader renders a coarse whole-scene from tier 0 (~1% of splats) and densifies as later tiers arrive — the progressive-JPEG analog for splats. On a 2M-splat scene over a typical connection, first frame in under a second instead of waiting for the full download.

**Decode/encode performance** (Apple M3, sutro_tower, 2.0M splats, SH-3): eager decode 66 ms
(tiers decompress and decode in parallel straight into preallocated arrays; ~900 MB peak),
streaming decode 113 ms at 713 MB peak, encode 34.5 s (tiers compress in parallel; the
level-19+ zstd of the largest tier is the floor). The `pspz::StreamingDecoder` accepts
arbitrary byte chunks and emits per-tier events, decompressing incrementally on both native
(zstd) and wasm (ruzstd) — the web viewer drives it directly.

**Compression results** (all scenes SH degree 3, Mip-NeRF 360 + Tanks & Temples benchmarks):

| Scene | Splats | PLY | PSPZ | Ratio | PSNR (dB) | SSIM | LPIPS |
|-------|-------:|----:|-----:|------:|----------:|-----:|------:|
| bicycle | 6.13M | 1,450 MB | 104.2 MB | 13.9× | 31.24 | 0.9866 | 0.0129 |
| bonsai | 1.24M | 294 MB | 21.0 MB | 14.0× | 39.40 | 0.9963 | 0.0037 |
| counter | 1.22M | 289 MB | 21.2 MB | 13.7× | 36.15 | 0.9922 | 0.0089 |
| kitchen | 1.85M | 438 MB | 32.1 MB | 13.6× | 38.46 | 0.9965 | 0.0041 |
| room | 1.59M | 377 MB | 24.0 MB | 15.7× | 34.77 | 0.9919 | 0.0104 |
| stump | 4.96M | 1,174 MB | 86.0 MB | 13.6× | 40.00 | 0.9982 | 0.0027 |
| train | 1.07M | 254 MB | 20.7 MB | 12.3× | 35.04 | 0.9947 | 0.0068 |
| truck | 2.54M | 601 MB | 42.4 MB | 14.2× | 39.84 | 0.9981 | 0.0024 |
| sutro_tower | 2.00M | 450 MB | 31.0 MB | 14.5× | 34.40 | 0.9881 | 0.0251 |
| | | | **geomean** | **13.9×** | | | |

PSNR, SSIM, and LPIPS measure encode→decode fidelity against the original PLY, rendered from a fixed camera. The codec is lossy (8-bit quantization per attribute, adaptive product quantization for the SH-rest coefficients); the resulting PSNR (31–40 dB), SSIM (> 0.986), and LPIPS (< 0.026) keep the quantization visually close at typical viewing distances.

_Regenerated 2026-07-08 with pspz 9d10677 at the default 7-tier progressive ladder (cumulative fractions 0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0); tier ordering auto-selected per scene sidecar (spatial for sutro_tower, importance otherwise). Not directly comparable to earlier published PSNR numbers: part of the drop is renderer-side, not codec loss — the depth sort now uses range-normalized 16-bit keys and oriented quads, which reshuffle equal-depth blend order between the source-order reference render and the reordered decode render (a byte-identical sutro encode scores 2.9 dB lower than under the old renderer)._

## Performance

Measured on Apple M3, wgpu 29 / Metal, 1280x720, default GPU cull+sort path. Frame times are
p50 over 200 timed frames after 30 warmup frames, median of 3 runs.

| Scene | Splats | SH | Frame p50 (ms) |
|-------|-------:|---:|---------------:|
| luigi.ply | 14k | 0 | 2.8 |
| train_30k.ply | 1.07M | 3 | 2.8 |
| garden.splat | 5.83M | 0 | 7.7 |
| sutro_tower.ply | 2.00M | 3 | 4.1 |

Geomean frame time: 4.2 ms across all four scenes. On the two smallest-frame scenes the
bench's one-frame-in-flight measurement itself contributes ~1.6 ms — a pipelined viewer
runs them faster still.

Loading is fast: a 2M-splat `.pspz` decodes in ~66 ms; 1M+ splat PLY scenes load in ~270 ms
including GPU buffer upload.

## Install

### Python (pip)

```
pip install gaussamer
```

Requires a GPU with Vulkan, Metal, or DX12 support. Pre-built wheels for Linux x86_64/aarch64, macOS arm64/x86_64, and Windows x64.

### From source (Rust)

```
git clone https://github.com/SConsul/gaussamer
cd gaussamer/rust
cargo build -p gaussamer-viewer -r
cargo build -p gaussamer-bench -r
```

Requires Rust 1.88+.

## Usage

### Native viewer

```
cargo run -p gaussamer-viewer -r -- path/to/scene.ply
```

Controls: left-drag orbit, right-drag pan, scroll zoom, WASD fly, IJKL rotate.

### Headless benchmark

```
cargo run -p gaussamer-bench -r -- path/to/scene.ply path/to/scene2.splat
```

Reports frame_ms percentiles, sort/encode/gpu breakdown, cull stats, SH LOD buckets, and PSNR against golden images.

### Web viewer

```
cd web && bash build.sh
cargo run -p gaussamer-serve -r -- path/to/scene.ply
# Open http://localhost:8000
```

### Python

```python
import gaussamer

scene = gaussamer.Scene.from_path("scene.ply")
pixels = scene.render(
    eye=[3.0, 2.0, 5.0],
    target=[0.0, 0.0, 0.0],
    up=[0.0, 1.0, 0.0],
    fov_y_deg=60.0,
    width=1280,
    height=720,
)
# pixels is a (720, 1280, 4) uint8 numpy array (RGBA)
```

For live training visualization, `gaussamer.Viewer` spawns a native window and accepts numpy array updates over TCP:

```python
viewer = gaussamer.Viewer()
for step in training_loop:
    viewer.update(positions, rotations, scales, sh_dc, opacity)
viewer.close()
```

## Why this over alternatives

- **vs. viser**: gaussamer renders natively on the GPU, not in a browser via three.js. Headless rendering is orders of magnitude faster for batch evaluation. viser is better suited for remote visualization where you need a web UI with widgets.
- **vs. PlayCanvas/SuperSplat**: gaussamer has streaming progressive loading (first frame from ~1% of splats), SH LOD, importance culling, and runs as a native binary or Python library. PlayCanvas is browser-only.
- **vs. gsplat (CUDA)**: gaussamer uses wgpu so it works on Apple Silicon and in browsers. gsplat is CUDA-only but integrates directly with PyTorch training loops.

## Crate structure

| Crate | Description |
|-------|-------------|
| gaussamer-types | Gaussian data types (SoA layout) |
| spz4 | Niantic SPZ v4 codec (NGSP wire format) + streaming decoder |
| pspz | Progressive SPZ codec (NGPR wire format, tiered) + chunk-streaming decoder — layers on `spz4` |
| gaussamer-io | PLY + .splat readers, `.spz`/`.pspz` dispatch, transform sidecar |
| gaussamer-render | wgpu renderer, camera, culling, SH LOD |
| gaussamer-gpu-sort | Radix sort for wgpu (Metal-safe, no subgroup ops) |
| gaussamer-viewer | Interactive winit+egui viewer |
| gaussamer-web | wasm+WebGPU entry point with streaming decode |
| gaussamer-serve | Static file server with COOP/COEP headers |
| gaussamer-bench | Headless benchmark harness |
| gaussamer-py | Python bindings via pyo3/maturin |

## License

MIT or Apache-2.0, at your option.
