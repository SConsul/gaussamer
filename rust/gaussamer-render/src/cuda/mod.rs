//! Gaussian splat renderer on CUDA.
//!
//! It needs an NVIDIA GPU and driver at run time, but no CUDA toolkit. Splats are projected,
//! sorted by depth, assigned to 16×16 tiles and blended front to back in floating point.

use gaussamer_types::Gaussians;
use glam::Mat4;

use self::device::{BLOCK_THREADS, Buffer, Device, HostBuffer, Kernel};
use self::params::{Counters, CullRow, Params, Splat};
use self::sort::{BLOCK_ITEMS, ScanSums, SortBuffers, Sorted};
use crate::camera::{Bbox, Camera};
use crate::packing::{
    GaussianGpu, SplatsCameraUbo, build_per_splat_arrays, depth_key_range, f16x2, pack_sh_rest_f16,
};

#[cfg(feature = "cuda-cpu")]
mod cpu;
mod device;
mod params;
mod sort;
#[cfg(all(test, feature = "cuda-cpu"))]
mod tests;

const TILE_SIZE: u32 = 16;
const DEPTH_KEY_BITS: u32 = 16;

pub struct Renderer {
    device: Device,
    image: Option<Image>,
    pairs: SortBuffers,
    visible: Option<Visible>,
}

/// A scene on the device.
pub struct SplatsResources {
    count: u32,
    cull_rows: Buffer<CullRow>,
    foveated_strength: f32,
    gaussians: Buffer<GaussianGpu>,
    robust_bbox: Bbox,
    sh_degree: u8,
    sh_rest: Buffer<u32>,
    sh_rot_inv: Mat4,
}

/// Working memory for a scene's visible splats.
struct Visible {
    counters: Buffer<Counters>,
    order: SortBuffers,
    pair_offsets: Buffer<u32>,
    pair_sums: ScanSums,
    splats: Buffer<Splat>,
    visible: Buffer<u32>,
    visible_sums: Buffer<u32>,
}

struct Image {
    height: u32,
    host_pixels: HostBuffer,
    pixels: Buffer<u32>,
    tile_ranges: Buffer<[u32; 2]>,
    width: u32,
}

impl SplatsResources {
    /// The inverse of the rotation applied to the scene at load, which SH colour must undo.
    pub const fn set_sh_rot_inv(&mut self, sh_rot_inv: Mat4) {
        self.sh_rot_inv = sh_rot_inv;
    }

    /// How much more strictly to cull towards the edges of the screen. 0 culls uniformly.
    pub const fn set_foveated_strength(&mut self, strength: f32) {
        self.foveated_strength = strength;
    }
}

#[allow(clippy::new_without_default)]
impl Renderer {
    /// Opens the first CUDA device. Panics without an NVIDIA GPU and driver.
    pub fn new() -> Self {
        Self::from_device(Device::cuda())
    }

    /// Runs the kernels on the CPU. Slow; for testing without an NVIDIA GPU.
    #[cfg(feature = "cuda-cpu")]
    pub fn on_cpu() -> Self {
        Self::from_device(Device::Cpu)
    }

    fn from_device(device: Device) -> Self {
        Self {
            image: None,
            pairs: SortBuffers::new(&device, 0),
            visible: None,
            device,
        }
    }

    pub fn device_name(&self) -> String {
        self.device.name()
    }

    pub fn build_splats_resources(&self, gaussians: &Gaussians) -> SplatsResources {
        let count = gaussians.count();
        let (rows, cull_proxies) = build_per_splat_arrays(gaussians);
        let cull_rows: Vec<CullRow> = gaussians
            .positions
            .iter()
            .zip(cull_proxies)
            .map(|(position, [three_sigma, opacity])| CullRow {
                position: position.to_array(),
                scale_opacity: f16x2(three_sigma / 3.0, opacity),
            })
            .collect();
        SplatsResources {
            count: count.try_into().unwrap(),
            cull_rows: self.device.upload(&cull_rows),
            foveated_strength: 0.0,
            gaussians: self.device.upload(&rows),
            robust_bbox: Bbox::from_positions_robust(&gaussians.positions),
            sh_degree: gaussians.sh_degree.get(),
            sh_rest: self.device.upload(&pack_sh_rest_f16(
                &gaussians.sh_rest,
                count,
                gaussians.sh_degree,
            )),
            sh_rot_inv: Mat4::IDENTITY,
        }
    }

    /// Renders to row-major RGBA8 pixels, which the next frame overwrites.
    pub fn render(
        &mut self,
        resources: &SplatsResources,
        camera: &Camera,
        (width, height): (u32, u32),
    ) -> &[u8] {
        self.reserve(resources.count, width, height);
        let Self {
            device,
            image,
            pairs,
            visible,
        } = self;
        let Visible {
            counters,
            order,
            pair_offsets,
            pair_sums,
            splats,
            visible: visible_indices,
            visible_sums,
        } = visible.as_mut().unwrap();
        let Image {
            height: _,
            host_pixels,
            pixels,
            tile_ranges,
            width: _,
        } = image.as_mut().unwrap();
        let tiles = [width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE)];

        device.zero(counters);
        device.zero(tile_ranges);
        device.zero(visible_sums);
        let depth_input = order.input(device);
        let frame = Params {
            count: resources.count,
            counters: device.address(counters),
            dst_keys: depth_input.keys,
            dst_values: depth_input.values,
            pair_offsets: device.address(pair_offsets),
            pixels: device.address(pixels),
            splats: device.address(splats),
            tile_ranges: device.address(tile_ranges),
            tiles_x: tiles[0],
            tiles_y: tiles[1],
            visible: device.address(visible_indices),
            visible_sums: device.address(visible_sums),
            width,
            height,
            ..resources.params(device, camera, [width as f32, height as f32])
        };
        device.launch(Kernel::Cull, resources.count.div_ceil(BLOCK_ITEMS), &frame);
        let Counters {
            tile_pairs,
            visible,
            _pad: _,
        } = device.read(counters, 1)[0];
        let pair_count = u32::try_from(tile_pairs).unwrap();

        let mut tile_values = 0;
        if visible > 0 {
            device.launch(
                Kernel::Project,
                visible.div_ceil(BLOCK_THREADS),
                &Params {
                    count: visible,
                    ..frame
                },
            );
            let by_depth = order.sort(device, visible, DEPTH_KEY_BITS);
            let ranked = Params {
                count: visible,
                src_values: by_depth.values,
                ..frame
            };
            device.launch(Kernel::CountPairs, visible.div_ceil(BLOCK_THREADS), &ranked);
            pair_sums.scan(device, ranked.pair_offsets, visible);

            if pairs.capacity() < pair_count {
                *pairs = SortBuffers::new(device, pair_count.checked_add(pair_count / 4).unwrap());
            }
            let tile_input = pairs.input(device);
            let pair_blocks = pair_count.div_ceil(BLOCK_THREADS);
            device.launch(
                Kernel::EmitPairs,
                pair_blocks,
                &Params {
                    count: pair_count,
                    dst_keys: tile_input.keys,
                    dst_values: tile_input.values,
                    radix_blocks: visible,
                    ..ranked
                },
            );
            let tile_bits = (tiles[0] * tiles[1]).ilog2() + 1;
            let Sorted { keys, values } = pairs.sort(device, pair_count, tile_bits);
            device.launch(
                Kernel::FindTileRanges,
                pair_blocks,
                &Params {
                    count: pair_count,
                    src_keys: keys,
                    ..frame
                },
            );
            tile_values = values;
        }
        device.launch(
            Kernel::Raster,
            tiles[0] * tiles[1],
            &Params {
                src_values: tile_values,
                ..frame
            },
        );
        bytemuck::cast_slice(device.read_to_host(pixels, host_pixels))
    }

    fn reserve(&mut self, count: u32, width: u32, height: u32) {
        assert!(count > 0 && width > 0 && height > 0);
        let Self {
            device,
            image,
            pairs: _,
            visible,
        } = self;
        if visible.as_ref().is_none_or(|v| v.order.capacity() < count) {
            *visible = Some(Visible {
                counters: device.alloc(1),
                order: SortBuffers::new(device, count),
                pair_offsets: device.alloc(count as usize),
                pair_sums: ScanSums::new(device, count),
                splats: device.alloc(count as usize),
                visible: device.alloc(count as usize),
                visible_sums: device.alloc(count.div_ceil(BLOCK_ITEMS) as usize),
            });
        }
        if image
            .as_ref()
            .is_none_or(|i| (i.width, i.height) != (width, height))
        {
            let tiles = width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE);
            *image = Some(Image {
                height,
                host_pixels: device.alloc_host((width * height) as usize),
                pixels: device.alloc((width * height) as usize),
                tile_ranges: device.alloc(tiles as usize),
                width,
            });
        }
    }
}

impl SplatsResources {
    /// The scene and camera part of the kernel parameters.
    fn params(&self, device: &Device, camera: &Camera, viewport: [f32; 2]) -> Params {
        let (depth_key_min, depth_key_inv_range) = depth_key_range(camera.view, &self.robust_bbox);
        Params {
            camera: SplatsCameraUbo::new(
                camera,
                viewport,
                self.sh_degree,
                self.sh_rot_inv,
                self.foveated_strength,
                depth_key_min,
                depth_key_inv_range,
            ),
            gaussians: device.address(&self.gaussians),
            cull_rows: device.address(&self.cull_rows),
            sh_rest: device.address(&self.sh_rest),
            ..bytemuck::Zeroable::zeroed()
        }
    }
}
