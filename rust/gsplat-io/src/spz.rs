//! SPZ — a compact binary scene format for gsplat_rs.
//!
//! Layout (little-endian):
//! - Header (16 B, uncompressed): `[b"GSPZ", version: u32, count: u32, sh_degree: u32]`.
//! - Body (gzip-compressed): the SoA stream below.
//!
//! Body stream:
//! - positions:  count × 12 B (3 × f32). Precision-sensitive; kept raw.
//! - rotations:  count × 4 B  (4 × i8, byte / 127 → quat component in [-1, 1]).
//! - scales:     count × 12 B (3 × f32 log-scale). Wide range, kept raw.
//! - opacities:  count × 4 B  (1 × f32 logit).
//! - sh_dc:      count × 12 B (3 × f32).
//! - sh_rest:    count × rest_floats × 1 B (i8, byte / 127 × SH_REST_SCALE).
//!
//! At SH-0 the uncompressed body is 44 B/splat; at SH-3 it's 89 B/splat.
//! After gzip the on-disk size drops further (positions/scales are typically
//! compressible due to spatial coherence).

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io::{Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use glam::Vec3;
use gsplat_types::{Gaussians, ShDegree};

const MAGIC: [u8; 4] = *b"GSPZ";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 16;
const SH_REST_SCALE: f32 = 8.0;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_spz_file(path: &Path) -> Gaussians {
    let file = File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_spz_bytes(&mmap)
}

pub fn read_spz_bytes(bytes: &[u8]) -> Gaussians {
    assert!(bytes.len() >= HEADER_BYTES);
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    assert_eq!(magic, MAGIC, "spz magic mismatch");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, VERSION);
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree_raw = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let sh_degree = ShDegree::new(sh_degree_raw as u8);
    let rest_per = sh_degree.rest_floats_per_gaussian();

    let pos_bytes = count * 12;
    let rot_bytes = count * 4;
    let scale_bytes = count * 12;
    let opacity_bytes = count * 4;
    let sh_dc_bytes = count * 12;
    let sh_rest_bytes = count * rest_per;
    let body_bytes =
        pos_bytes + rot_bytes + scale_bytes + opacity_bytes + sh_dc_bytes + sh_rest_bytes;

    let mut body = Vec::with_capacity(body_bytes);
    GzDecoder::new(&bytes[HEADER_BYTES..])
        .read_to_end(&mut body)
        .unwrap();
    assert_eq!(body.len(), body_bytes);

    let pos_end = pos_bytes;
    let rot_end = pos_end + rot_bytes;
    let scale_end = rot_end + scale_bytes;
    let opacity_end = scale_end + opacity_bytes;
    let sh_dc_end = opacity_end + sh_dc_bytes;
    let sh_rest_end = sh_dc_end + sh_rest_bytes;

    #[cfg(not(target_arch = "wasm32"))]
    let (positions, rotation, scale, opacity, sh_dc) = {
        use rayon::prelude::*;
        if count < 50_000 {
            (
                decode_f32_vec3(&body[..pos_end]),
                decode_i8_quat(&body[pos_end..rot_end]),
                decode_f32_vec3(&body[rot_end..scale_end]),
                decode_f32_scalar(&body[scale_end..opacity_end]),
                decode_f32_vec3(&body[opacity_end..sh_dc_end]),
            )
        } else {
            let positions: Vec<Vec3> = body[..pos_end]
                .par_chunks_exact(12)
                .map(|c| Vec3::new(read_f32(c, 0), read_f32(c, 4), read_f32(c, 8)))
                .collect();
            let rotation: Vec<[f32; 4]> = body[pos_end..rot_end]
                .par_chunks_exact(4)
                .map(|c| {
                    [
                        (c[0] as i8) as f32 / 127.0,
                        (c[1] as i8) as f32 / 127.0,
                        (c[2] as i8) as f32 / 127.0,
                        (c[3] as i8) as f32 / 127.0,
                    ]
                })
                .collect();
            let scale: Vec<Vec3> = body[rot_end..scale_end]
                .par_chunks_exact(12)
                .map(|c| Vec3::new(read_f32(c, 0), read_f32(c, 4), read_f32(c, 8)))
                .collect();
            let opacity: Vec<f32> = body[scale_end..opacity_end]
                .par_chunks_exact(4)
                .map(|c| read_f32(c, 0))
                .collect();
            let sh_dc: Vec<Vec3> = body[opacity_end..sh_dc_end]
                .par_chunks_exact(12)
                .map(|c| Vec3::new(read_f32(c, 0), read_f32(c, 4), read_f32(c, 8)))
                .collect();
            (positions, rotation, scale, opacity, sh_dc)
        }
    };
    #[cfg(target_arch = "wasm32")]
    let (positions, rotation, scale, opacity, sh_dc) = (
        decode_f32_vec3(&body[..pos_end]),
        decode_i8_quat(&body[pos_end..rot_end]),
        decode_f32_vec3(&body[rot_end..scale_end]),
        decode_f32_scalar(&body[scale_end..opacity_end]),
        decode_f32_vec3(&body[opacity_end..sh_dc_end]),
    );

    let sh_rest: Vec<f32> = body[sh_dc_end..sh_rest_end]
        .iter()
        .map(|b| (*b as i8) as f32 / 127.0 * SH_REST_SCALE)
        .collect();

    Gaussians::new(
        opacity, positions, rotation, scale, sh_dc, sh_degree, sh_rest,
    )
}

fn read_f32(c: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(c[i..i + 4].try_into().unwrap())
}

fn decode_f32_vec3(bytes: &[u8]) -> Vec<Vec3> {
    bytes
        .chunks_exact(12)
        .map(|c| Vec3::new(read_f32(c, 0), read_f32(c, 4), read_f32(c, 8)))
        .collect()
}

fn decode_f32_scalar(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| read_f32(c, 0)).collect()
}

fn decode_i8_quat(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(4)
        .map(|c| {
            [
                (c[0] as i8) as f32 / 127.0,
                (c[1] as i8) as f32 / 127.0,
                (c[2] as i8) as f32 / 127.0,
                (c[3] as i8) as f32 / 127.0,
            ]
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_spz_file(path: &Path, gaussians: &Gaussians) {
    let mut file = File::create(path).unwrap();
    file.write_all(&encode_spz(gaussians)).unwrap();
}

pub fn encode_spz(gaussians: &Gaussians) -> Vec<u8> {
    let count = gaussians.count();
    let sh_degree = gaussians.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    assert_eq!(gaussians.sh_rest.len(), count * rest_per);

    let mut body = Vec::with_capacity(count * (12 + 4 + 12 + 4 + 12 + rest_per));
    for p in &gaussians.positions {
        body.extend_from_slice(&p.x.to_le_bytes());
        body.extend_from_slice(&p.y.to_le_bytes());
        body.extend_from_slice(&p.z.to_le_bytes());
    }
    for q in &gaussians.rotation {
        for c in q {
            let v = (c.clamp(-1.0, 1.0) * 127.0).round() as i8;
            body.push(v as u8);
        }
    }
    for s in &gaussians.scale {
        body.extend_from_slice(&s.x.to_le_bytes());
        body.extend_from_slice(&s.y.to_le_bytes());
        body.extend_from_slice(&s.z.to_le_bytes());
    }
    for o in &gaussians.opacity {
        body.extend_from_slice(&o.to_le_bytes());
    }
    for dc in &gaussians.sh_dc {
        body.extend_from_slice(&dc.x.to_le_bytes());
        body.extend_from_slice(&dc.y.to_le_bytes());
        body.extend_from_slice(&dc.z.to_le_bytes());
    }
    for r in &gaussians.sh_rest {
        let v = ((r / SH_REST_SCALE).clamp(-1.0, 1.0) * 127.0).round() as i8;
        body.push(v as u8);
    }

    let mut out = Vec::with_capacity(HEADER_BYTES + body.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&u32::from(sh_degree.get()).to_le_bytes());

    let mut gz = GzEncoder::new(&mut out, Compression::default());
    gz.write_all(&body).unwrap();
    gz.finish().unwrap();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_minimal_spz() {
        let g = Gaussians::new(
            vec![1.5],
            vec![Vec3::new(1.0, 2.0, 3.0)],
            vec![[0.1, 0.2, 0.3, 0.9]],
            vec![Vec3::new(-1.0, 0.0, 1.5)],
            vec![Vec3::new(0.4, -0.2, 0.7)],
            ShDegree::new(0),
            Vec::new(),
        );
        let bytes = encode_spz(&g);
        let back = read_spz_bytes(&bytes);
        assert_eq!(back.count(), 1);
        assert_eq!(back.positions[0], Vec3::new(1.0, 2.0, 3.0));
        // Rotation i8 quantization: 0.1 * 127 ≈ 13, /127 ≈ 0.1024
        assert!((back.rotation[0][0] - 0.1024).abs() < 1e-3);
        assert_eq!(back.scale[0], Vec3::new(-1.0, 0.0, 1.5));
        assert_eq!(back.opacity[0], 1.5);
        assert_eq!(back.sh_dc[0], Vec3::new(0.4, -0.2, 0.7));
    }

    #[test]
    fn round_trip_sh3_spz() {
        let rest: Vec<f32> = (0..45).map(|i| (i as f32 - 22.0) * 0.05).collect();
        let g = Gaussians::new(
            vec![0.5],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![[1.0, 0.0, 0.0, 0.0]],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            ShDegree::new(3),
            rest.clone(),
        );
        let bytes = encode_spz(&g);
        let back = read_spz_bytes(&bytes);
        assert_eq!(back.sh_rest.len(), 45);
        for (i, (orig, decoded)) in rest.iter().zip(back.sh_rest.iter()).enumerate() {
            // i8 quantization with ×8 scale: step is 8/127 ≈ 0.063; error ≤ half-step.
            assert!(
                (orig - decoded).abs() < 0.05,
                "sh_rest[{i}] {orig} ≉ {decoded}",
            );
        }
    }
}
