use bytemuck::{Pod, Zeroable};

use crate::packing::SplatsCameraUbo;

/// The parameter block of every kernel. Mirrors `kernels/params.h`.
///
/// The `u64`s are device addresses.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Params {
    pub(super) camera: SplatsCameraUbo,
    pub(super) cull_rows: u64,
    pub(super) gaussians: u64,
    pub(super) sh_rest: u64,
    pub(super) counters: u64,
    pub(super) splats: u64,
    pub(super) src_keys: u64,
    pub(super) src_values: u64,
    pub(super) dst_keys: u64,
    pub(super) dst_values: u64,
    pub(super) histogram: u64,
    pub(super) scan: u64,
    pub(super) scan_sums: u64,
    pub(super) visible: u64,
    pub(super) visible_sums: u64,
    pub(super) pair_offsets: u64,
    pub(super) tile_ranges: u64,
    pub(super) pixels: u64,
    pub(super) count: u32,
    pub(super) radix_shift: u32,
    pub(super) radix_blocks: u32,
    pub(super) tiles_x: u32,
    pub(super) tiles_y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _pad: u32,
}

/// What culling reads of every splat.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct CullRow {
    pub(super) position: [f32; 3],
    /// f16 pair: the largest scale and the opacity.
    pub(super) scale_opacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Counters {
    pub(super) tile_pairs: u64,
    pub(super) visible: u32,
    pub(super) _pad: u32,
}

/// A projected splat, written and read only by the kernels.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Splat([u32; 12]);
