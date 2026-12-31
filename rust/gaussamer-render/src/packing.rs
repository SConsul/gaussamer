//! Scene and camera data in the layout both GPU backends read.

use bytemuck::{Pod, Zeroable};
use gaussamer_types::Gaussians;
use glam::{Mat4, Vec3};

use crate::camera::{Bbox, Camera};

/// Per-splat attributes read by the VS for *every* visible splat. Positions
/// are split into a separate 12 B/splat buffer (see `pos_buf`) so the GPU-cull
/// pass — which needs only positions — strides through 12 B records instead of
/// the full per-splat width. This struct holds everything else.
///
/// Packed to 24 B: rotation (unit quaternion, components in [-1,1]), scale
/// (already `exp`'d), opacity (already sigmoid'd, in [0,1]) and the SH-DC
/// colour all sit in ranges f16 represents to ≥3 significant digits, well
/// inside the 8-bit-on-the-wire source quantisation, so each is stored as an
/// f16 pair in one `u32`. The VS unpacks each pair with `unpack2x16float`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GaussianGpu {
    rot_wx: u32,
    rot_yz: u32,
    scale_xy: u32,
    scale_z_op: u32,
    sh_dc_rg: u32,
    sh_dc_b: u32,
}

/// Pack two f32 as an f16 pair into one `u32`, matching WGSL's
/// `unpack2x16float` (low half = `a`, high half = `b`).
pub(crate) fn f16x2(a: f32, b: f32) -> u32 {
    (half::f16::from_f32(a).to_bits() as u32) | ((half::f16::from_f32(b).to_bits() as u32) << 16)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SplatsCameraUbo {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    sh_rot_inv: [[f32; 4]; 4],
    eye: [f32; 4],
    viewport: [f32; 2],
    focal: [f32; 2],
    screen_to_view: [f32; 2],
    sh_degree: u32,
    foveated_strength: f32,
    /// Depth-key normalization over `(view_z - depth_key_min) *
    /// depth_key_inv_range`, packed as `(depth16 << 16) | idx16`.
    /// Read by `gpu_cull.wgsl` / `gpu_cull_lod.wgsl`; matches
    /// [`normalized_depth_key`] on the CPU.
    depth_key_min: f32,
    depth_key_inv_range: f32,
    sh_rest_8bit: u32,
    // Pad the uniform to a 16-byte multiple (256 B).
    _pad: f32,
}

impl SplatsCameraUbo {
    pub(crate) fn new(
        camera: &Camera,
        viewport: [f32; 2],
        sh_degree: u8,
        sh_rot_inv: Mat4,
        foveated_strength: f32,
        depth_key_min: f32,
        depth_key_inv_range: f32,
    ) -> Self {
        let proj = camera.proj.to_cols_array_2d();
        let focal = [
            viewport[0] * 0.5 * proj[0][0],
            viewport[1] * 0.5 * proj[1][1],
        ];
        let screen_to_view = [viewport[0] * 0.5 / focal[0], viewport[1] * 0.5 / focal[1]];
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            view: camera.view.to_cols_array_2d(),
            sh_rot_inv: sh_rot_inv.to_cols_array_2d(),
            eye: camera.eye.extend(1.0).into(),
            viewport,
            focal,
            screen_to_view,
            sh_degree: sh_degree as u32,
            foveated_strength,
            depth_key_min,
            depth_key_inv_range,
            sh_rest_8bit: 0,
            _pad: 0.0,
        }
    }

    /// Selects between the layouts of [`pack_sh_rest_u8`] and [`pack_sh_rest_f16`].
    #[cfg(feature = "wgpu")]
    pub(crate) const fn with_sh_rest_8bit(mut self, sh_rest_8bit: bool) -> Self {
        self.sh_rest_8bit = sh_rest_8bit as u32;
        self
    }
}

pub(crate) fn build_per_splat_arrays(gaussians: &Gaussians) -> (Vec<GaussianGpu>, Vec<[f32; 2]>) {
    let count = gaussians.count();
    use rayon::prelude::*;
    if count >= 50_000 {
        let gpu_data: Vec<GaussianGpu> = (0..count)
            .into_par_iter()
            .map(|i| build_gpu_row(gaussians, i))
            .collect();
        let cpu_cull_proxy: Vec<[f32; 2]> = (0..count)
            .into_par_iter()
            .map(|i| cull_proxy_row(gaussians, i))
            .collect();
        return (gpu_data, cpu_cull_proxy);
    }
    let gpu_data: Vec<GaussianGpu> = (0..count).map(|i| build_gpu_row(gaussians, i)).collect();
    let cpu_cull_proxy: Vec<[f32; 2]> = (0..count).map(|i| cull_proxy_row(gaussians, i)).collect();
    (gpu_data, cpu_cull_proxy)
}

pub(crate) fn build_gpu_row(gaussians: &Gaussians, i: usize) -> GaussianGpu {
    let q = gaussians.rotation[i];
    let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    // Pre-apply the per-splat exp/sigmoid that VS used to do every frame.
    // `scale_opacity.xyz` now holds the actual scale (was log-scale), and
    // `scale_opacity.w` holds the sigmoid'd opacity in [0, 1] (was the
    // unnormalized logit). Shaders treat them as ready-to-use values.
    let s = gaussians.scale[i];
    let scale = glam::Vec3::new(s.x.exp(), s.y.exp(), s.z.exp());
    let opacity = 1.0 / (1.0 + (-gaussians.opacity[i]).exp());
    let dc = gaussians.sh_dc[i];
    GaussianGpu {
        rot_wx: f16x2(q[0] * inv, q[1] * inv),
        rot_yz: f16x2(q[2] * inv, q[3] * inv),
        scale_xy: f16x2(scale.x, scale.y),
        scale_z_op: f16x2(scale.z, opacity),
        sh_dc_rg: f16x2(dc.x, dc.y),
        sh_dc_b: f16x2(dc.z, 0.0),
    }
}

pub(crate) fn cull_proxy_row(gaussians: &Gaussians, i: usize) -> [f32; 2] {
    let s = gaussians.scale[i];
    let max_world_radius = 3.0 * s.x.exp().max(s.y.exp()).max(s.z.exp());
    let op = 1.0 / (1.0 + (-gaussians.opacity[i]).exp());
    [max_world_radius, op]
}

/// View-space depth-key normalization range for a scene bbox: `(min_view_z,
/// inv_range)` where `inv_range = 1 / (max_view_z - min_view_z)`, ready to
/// feed [`normalized_depth_key`]. view_z is affine in world position, so its
/// extremes over the box are attained at the 8 corners.
pub(crate) fn depth_key_range(view: Mat4, bbox: &Bbox) -> (f32, f32) {
    let (mut min_view_z, mut max_view_z) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0u32..8 {
        let corner = Vec3::new(
            if i & 1 == 0 { bbox.min.x } else { bbox.max.x },
            if i & 2 == 0 { bbox.min.y } else { bbox.max.y },
            if i & 4 == 0 { bbox.min.z } else { bbox.max.z },
        );
        let view_z = (view * corner.extend(1.0)).z;
        min_view_z = min_view_z.min(view_z);
        max_view_z = max_view_z.max(view_z);
    }
    assert!(max_view_z > min_view_z);
    (min_view_z, 1.0 / (max_view_z - min_view_z))
}

/// Number of `u32` words of one splat in [`pack_sh_rest_u8`]: 45 coefficients, then 3 spare bytes.
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) const SH_REST_U8_WORDS_PER_SPLAT: usize = 12;

/// Pack the SH-rest coefficients in 8 bits, the exact precision they have in `.pspz` files.
///
/// The three channels of a coefficient are adjacent, so that the shader reads only the leading
/// words of a splat for a lower degree.
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn pack_sh_rest_u8(sh_rest: &[f32], degree: gaussamer_types::ShDegree) -> Vec<u32> {
    const PER_CHANNEL: usize = 15;
    use rayon::prelude::*;
    let rest_per = degree.rest_floats_per_gaussian();
    if rest_per == 0 {
        return vec![0u32];
    }
    assert_eq!(rest_per, 45, "only SH-0 and SH-3 corpora are supported");
    sh_rest
        .par_chunks_exact(rest_per)
        .flat_map_iter(|coeffs| {
            (0..SH_REST_U8_WORDS_PER_SPLAT).map(move |word| {
                (0..4).rev().fold(0, |bits, byte| {
                    let slot = 4 * word + byte;
                    let (i, channel) = (slot / 3, slot % 3);
                    let quantized = if i < PER_CHANNEL {
                        (coeffs[channel * PER_CHANNEL + i] * 128.0 + 128.0).round()
                    } else {
                        0.0
                    };
                    (bits << 8) | quantized.clamp(0.0, 255.0) as u32
                })
            })
        })
        .collect()
}

/// Number of `u32` words a single splat's SH-3 rest occupies once packed as
/// f16 pairs: 45 coefficients → 23 words (the 46th f16 slot is unused).
pub(crate) const SH_REST_PAIRS_PER_SPLAT: usize = 23;

/// Pack the SH-rest coefficients as half-precision pairs, two f16 per `u32`.
///
/// The renderer is GPU-bandwidth-bound on the SH-3 scenes (the per-frame VS
/// read of `sh_rest` dominates), so storing the coefficients at half the
/// width directly halves that read. SH coefficients live in a small range
/// (≈[-1, 1]); f16's ~3 significant digits are well inside the existing
/// 8-bit-on-the-wire quantisation, so this is visually lossless.
///
/// At SH-0 the VS never reads `sh_rest`, but the binding still needs a
/// non-empty backing buffer — return a one-word stub.
pub(crate) fn pack_sh_rest_f16(
    sh_rest: &[f32],
    count: usize,
    degree: gaussamer_types::ShDegree,
) -> Vec<u32> {
    use rayon::prelude::*;
    let rest_per = degree.rest_floats_per_gaussian();
    if rest_per == 0 {
        return vec![0u32];
    }
    assert_eq!(rest_per, 45, "only SH-0 and SH-3 corpora are supported");
    assert_eq!(sh_rest.len(), count * rest_per);
    sh_rest
        .par_chunks_exact(rest_per)
        .flat_map_iter(|coeffs| {
            (0..SH_REST_PAIRS_PER_SPLAT).map(move |w| {
                let lo = half::f16::from_f32(coeffs[2 * w]).to_bits() as u32;
                // The final word's high half (coefficient 45) has no source;
                // pad it with zero.
                let hi = coeffs
                    .get(2 * w + 1)
                    .map_or(0, |&c| half::f16::from_f32(c).to_bits() as u32);
                lo | (hi << 16)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use gaussamer_types::ShDegree;

    use super::{SH_REST_U8_WORDS_PER_SPLAT, pack_sh_rest_u8};

    #[test]
    fn sh_rest_u8_keeps_every_8bit_value() {
        let bytes: Vec<u8> = (0..45 * 256).map(|i| (i % 256) as u8).collect();
        let sh_rest: Vec<f32> = bytes.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect();
        let words = pack_sh_rest_u8(&sh_rest, ShDegree::new(3));
        assert_eq!(words.len(), 256 * SH_REST_U8_WORDS_PER_SPLAT);
        for (i, &byte) in bytes.iter().enumerate() {
            let (splat, k) = (i / 45, i % 45);
            let slot = k % 15 * 3 + k / 15;
            let word = words[splat * SH_REST_U8_WORDS_PER_SPLAT + slot / 4];
            assert_eq!((word >> (8 * (slot % 4))) as u8, byte);
        }
    }
}
