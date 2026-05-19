#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::Vec3;
use gsplat_types::{Gaussians, ShDegree};

const STRIDE: usize = 32;
const SH_C0: f32 = 0.282_094_79;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_splat_file(path: &Path) -> Gaussians {
    let file = File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_splat_bytes(&mmap)
}

pub fn read_splat_bytes(bytes: &[u8]) -> Gaussians {
    assert_eq!(
        bytes.len() % STRIDE,
        0,
        ".splat size {} not a multiple of {STRIDE}",
        bytes.len(),
    );

    #[cfg(not(target_arch = "wasm32"))]
    let (positions, rotation, scale, sh_dc, opacity) = {
        use rayon::prelude::*;
        if bytes.len() / STRIDE < 50_000 {
            decode_seq(bytes)
        } else {
            let positions: Vec<Vec3> = bytes
                .par_chunks_exact(STRIDE)
                .map(|c| Vec3::new(f32_at(c, 0), f32_at(c, 4), f32_at(c, 8)))
                .collect();
            let scale: Vec<Vec3> = bytes
                .par_chunks_exact(STRIDE)
                .map(|c| Vec3::new(f32_at(c, 12).ln(), f32_at(c, 16).ln(), f32_at(c, 20).ln()))
                .collect();
            let sh_dc: Vec<Vec3> = bytes
                .par_chunks_exact(STRIDE)
                .map(|c| {
                    Vec3::new(
                        (f32::from(c[24]) / 255.0 - 0.5) / SH_C0,
                        (f32::from(c[25]) / 255.0 - 0.5) / SH_C0,
                        (f32::from(c[26]) / 255.0 - 0.5) / SH_C0,
                    )
                })
                .collect();
            let opacity: Vec<f32> = bytes
                .par_chunks_exact(STRIDE)
                .map(|c| {
                    let a01 = (f32::from(c[27]) / 255.0).clamp(1.0 / 512.0, 1.0 - 1.0 / 512.0);
                    (a01 / (1.0 - a01)).ln()
                })
                .collect();
            let rotation: Vec<[f32; 4]> = bytes
                .par_chunks_exact(STRIDE)
                .map(|c| {
                    [
                        (f32::from(c[28]) - 128.0) / 128.0,
                        (f32::from(c[29]) - 128.0) / 128.0,
                        (f32::from(c[30]) - 128.0) / 128.0,
                        (f32::from(c[31]) - 128.0) / 128.0,
                    ]
                })
                .collect();
            (positions, rotation, scale, sh_dc, opacity)
        }
    };
    #[cfg(target_arch = "wasm32")]
    let (positions, rotation, scale, sh_dc, opacity) = decode_seq(bytes);

    Gaussians::new(
        opacity,
        positions,
        rotation,
        scale,
        sh_dc,
        ShDegree::new(0),
        Vec::new(),
    )
}

fn f32_at(c: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(c[i..i + 4].try_into().unwrap())
}

type SplatFields = (Vec<Vec3>, Vec<[f32; 4]>, Vec<Vec3>, Vec<Vec3>, Vec<f32>);

fn decode_seq(bytes: &[u8]) -> SplatFields {
    let count = bytes.len() / STRIDE;
    let mut positions = Vec::with_capacity(count);
    let mut sh_dc = Vec::with_capacity(count);
    let mut opacity = Vec::with_capacity(count);
    let mut scale = Vec::with_capacity(count);
    let mut rotation = Vec::with_capacity(count);
    for c in bytes.chunks_exact(STRIDE) {
        positions.push(Vec3::new(f32_at(c, 0), f32_at(c, 4), f32_at(c, 8)));
        scale.push(Vec3::new(
            f32_at(c, 12).ln(),
            f32_at(c, 16).ln(),
            f32_at(c, 20).ln(),
        ));
        sh_dc.push(Vec3::new(
            (f32::from(c[24]) / 255.0 - 0.5) / SH_C0,
            (f32::from(c[25]) / 255.0 - 0.5) / SH_C0,
            (f32::from(c[26]) / 255.0 - 0.5) / SH_C0,
        ));
        let a01 = (f32::from(c[27]) / 255.0).clamp(1.0 / 512.0, 1.0 - 1.0 / 512.0);
        opacity.push((a01 / (1.0 - a01)).ln());
        rotation.push([
            (f32::from(c[28]) - 128.0) / 128.0,
            (f32::from(c[29]) - 128.0) / 128.0,
            (f32::from(c[30]) - 128.0) / 128.0,
            (f32::from(c[31]) - 128.0) / 128.0,
        ]);
    }
    (positions, rotation, scale, sh_dc, opacity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_minimal_splat() {
        let mut bytes = Vec::new();
        bytes.extend(1.0f32.to_le_bytes());
        bytes.extend(2.0f32.to_le_bytes());
        bytes.extend(3.0f32.to_le_bytes());
        bytes.extend(0.1f32.to_le_bytes());
        bytes.extend(0.2f32.to_le_bytes());
        bytes.extend(0.3f32.to_le_bytes());
        bytes.extend([128u8, 128, 128, 200]); // rgba
        bytes.extend([128u8, 192, 64, 128]); // quat
        assert_eq!(bytes.len(), STRIDE);

        let g = read_splat_bytes(&bytes);
        assert_eq!(g.count(), 1);
        assert_eq!(g.sh_degree.get(), 0);
        assert_eq!(g.positions[0], Vec3::new(1.0, 2.0, 3.0));
        // 0.1 → ln(0.1) = -LN_10
        assert!((g.scale[0].x + std::f32::consts::LN_10).abs() < 1e-4);
        // 128/255 ≈ 0.502, so DC ≈ ((0.502 - 0.5) / SH_C0) ≈ 0.007
        assert!(g.sh_dc[0].x.abs() < 0.05);
        // 200/255 ≈ 0.784, logit ≈ 1.291
        assert!((g.opacity[0] - 1.291).abs() < 0.01);
        // quat bytes → normalized components
        assert_eq!(g.rotation[0], [0.0, 0.5, -0.5, 0.0]);
    }
}
