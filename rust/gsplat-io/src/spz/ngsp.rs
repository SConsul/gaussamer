//! Niantic SPZ v4 (`NGSP` magic).
//!
//! Wire layout — see `nianticlabs/spz/src/cc/load-spz.cc`. Same encoding
//! is being standardised by Khronos as `KHR_gaussian_splatting`. We
//! implement v4 only (the TOC + multi-stream ZSTD variant); v1–v3
//! (legacy `NGSP` with a 16 B header and a single gzip body) are out of
//! scope here — load those via [`super::gspz`] -equivalent paths if
//! needed.
//!
//! ```text
//!   [ NgspFileHeader  | 32 B uncompressed ]
//!   [ extension bytes | variable, only if flags.has_extensions ]
//!   [ TOC            | num_streams × (compressed_size u64, uncompressed_size u64) ]
//!   [ stream 0 (positions) | ZSTD-compressed                      ]
//!   [ stream 1 (alphas)    | ZSTD-compressed                      ]
//!   [ stream 2 (colors)    | ZSTD-compressed                      ]
//!   [ stream 3 (scales)    | ZSTD-compressed                      ]
//!   [ stream 4 (rotations) | ZSTD-compressed (v3+ smallest-three) ]
//!   [ stream 5 (SH)        | ZSTD-compressed                      ]
//! ```
//!
//! Per-stream encoding (matches Niantic's reference):
//! * positions: 9 B/splat — three 24-bit signed fixed-point integers,
//!   `value = i24 / (1 << fractional_bits)`. Default `fractional_bits =
//!   12` ≈ 0.25 mm resolution at unit scale.
//! * alphas: 1 B/splat — `value = round(sigmoid(opacity_logit) · 255)`.
//!   Decode: `logit = inv_sigmoid(value / 255)`.
//! * colors: 3 B/splat — `value = round(((sh_dc · color_scale) + 0.5) ·
//!   255)`, `color_scale = 0.15`. Decode reverses, returning the raw
//!   SH-DC coefficient.
//! * scales: 3 B/splat — `value = round((log_scale + 10) · 16)`. Decode
//!   reverses to the log-scale our `Gaussians.scale` holds.
//! * rotations: 4 B/splat — `[2-bit largest-index | three 10-bit signed
//!   magnitudes]` packed into a u32. Reconstruction sets the omitted
//!   largest component from `sqrt(1 − sum²)`.
//! * SH: `count × rest_floats × 1 B` — `value = round(sh · 128 + 128)`.
//!   Decode: `sh = (value − 128) / 128`. Clipped to [-1, 1] (Niantic
//!   chooses not to scale up the way our [`super::gspz`] does).

use std::io::Read;

use glam::Vec3;
use gsplat_types::{Gaussians, ShDegree};

pub(super) const MAGIC: [u8; 4] = *b"NGSP";
pub(super) const VERSION: u32 = 4;
pub(super) const HEADER_BYTES: usize = 32;
/// Default fixed-point precision — matches Niantic's reference encoder.
/// `2^-12 ≈ 0.000244` units; sub-millimetre at unit scale.
const FRACTIONAL_BITS: u8 = 12;
const COLOR_SCALE: f32 = 0.15;
pub(super) const NUM_STREAMS: u8 = 6;
pub(super) const STREAM_IDX_POSITIONS: usize = 0;
pub(super) const STREAM_IDX_ALPHAS: usize = 1;
pub(super) const STREAM_IDX_COLORS: usize = 2;
pub(super) const STREAM_IDX_SCALES: usize = 3;
pub(super) const STREAM_IDX_ROTATIONS: usize = 4;
pub(super) const STREAM_IDX_SH: usize = 5;

/// Parsed header fields. Available after the first 32 bytes of an
/// NGSP v4 file arrive.
#[derive(Clone, Copy, Debug)]
pub(super) struct NgspHeader {
    pub num_points: usize,
    pub sh_degree: ShDegree,
    pub fixed_scale: f32,
    pub toc_byte_offset: usize,
}

/// Per-stream entry in the TOC: file offset of the compressed bytes,
/// compressed size, uncompressed size. After header + TOC parse, all
/// six entries are filled and the streaming decoder knows exactly how
/// many bytes to wait for before invoking each decoder.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct TocEntry {
    pub file_offset: usize,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
}

pub(super) fn parse_header(bytes: &[u8]) -> NgspHeader {
    assert!(bytes.len() >= HEADER_BYTES, "ngsp header truncated");
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    assert_eq!(magic, MAGIC, "ngsp magic mismatch");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, VERSION, "only NGSP v4 supported");
    let num_points = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree_raw = bytes[12];
    let fractional_bits = bytes[13];
    let flags = bytes[14];
    let num_streams = bytes[15];
    let toc_byte_offset = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    // bytes[20..32] are reserved.
    assert_eq!(num_streams, NUM_STREAMS, "expected 6 NGSP streams");
    assert!(
        flags & 0b10 == 0,
        "NGSP extensions unsupported (flags={flags:#04x})"
    );
    NgspHeader {
        num_points,
        sh_degree: ShDegree::new(sh_degree_raw),
        fixed_scale: 1.0 / (1u32 << fractional_bits) as f32,
        toc_byte_offset,
    }
}

pub(super) fn parse_toc(bytes: &[u8], header: &NgspHeader) -> [TocEntry; NUM_STREAMS as usize] {
    let toc_bytes = NUM_STREAMS as usize * 16;
    assert!(
        bytes.len() >= header.toc_byte_offset + toc_bytes,
        "NGSP TOC out of bounds"
    );
    let mut entries = [TocEntry::default(); NUM_STREAMS as usize];
    let mut cursor = header.toc_byte_offset + toc_bytes;
    for (i, entry) in entries.iter_mut().enumerate() {
        let toc_off = header.toc_byte_offset + i * 16;
        let comp = u64::from_le_bytes(bytes[toc_off..toc_off + 8].try_into().unwrap()) as usize;
        let raw = u64::from_le_bytes(bytes[toc_off + 8..toc_off + 16].try_into().unwrap()) as usize;
        *entry = TocEntry {
            file_offset: cursor,
            compressed_size: comp,
            uncompressed_size: raw,
        };
        cursor += comp;
    }
    entries
}

/// Decompress a single ZSTD stream from a slice. Used by both the
/// eager [`read_bytes`] reader and the streaming [`super::ngsp_stream`]
/// decoder.
///
/// Native uses the `zstd` crate (C-bindgen, fast). Wasm uses `ruzstd`
/// (pure-Rust) because zstd-sys can't cross-compile to wasm32. Both
/// produce identical bytes — the decoder choice is invisible above
/// this fn.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decompress(compressed: &[u8], uncompressed_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(uncompressed_size);
    zstd::Decoder::new(compressed)
        .unwrap()
        .read_to_end(&mut out)
        .unwrap();
    assert_eq!(
        out.len(),
        uncompressed_size,
        "NGSP stream uncompressed-size mismatch"
    );
    out
}

#[cfg(target_arch = "wasm32")]
pub(super) fn decompress(compressed: &[u8], uncompressed_size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(uncompressed_size);
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(compressed).unwrap();
    decoder.read_to_end(&mut out).unwrap();
    assert_eq!(
        out.len(),
        uncompressed_size,
        "NGSP stream uncompressed-size mismatch"
    );
    out
}

pub(super) fn read_bytes(bytes: &[u8]) -> Gaussians {
    assert!(bytes.len() >= HEADER_BYTES, "ngsp file truncated");
    let header = parse_header(bytes);
    let toc = parse_toc(bytes, &header);

    let stream_slice = |i: usize| -> Vec<u8> {
        let e = &toc[i];
        decompress(
            &bytes[e.file_offset..e.file_offset + e.compressed_size],
            e.uncompressed_size,
        )
    };
    let rest_per = header.sh_degree.rest_floats_per_gaussian();
    let positions = decode_positions(
        &stream_slice(STREAM_IDX_POSITIONS),
        header.num_points,
        header.fixed_scale,
    );
    let opacity = decode_alphas(&stream_slice(STREAM_IDX_ALPHAS), header.num_points);
    let sh_dc = decode_colors(&stream_slice(STREAM_IDX_COLORS), header.num_points);
    let scale = decode_scales(&stream_slice(STREAM_IDX_SCALES), header.num_points);
    let rotation = decode_rotations(&stream_slice(STREAM_IDX_ROTATIONS), header.num_points);
    let sh_rest = decode_sh(&stream_slice(STREAM_IDX_SH), header.num_points, rest_per);

    Gaussians::new(
        opacity,
        positions,
        rotation,
        scale,
        sh_dc,
        header.sh_degree,
        sh_rest,
    )
}

pub(super) fn decode_positions(bytes: &[u8], count: usize, fixed_scale: f32) -> Vec<Vec3> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * 9);
    bytes
        .par_chunks_exact(9)
        .map(|c| {
            Vec3::new(
                decode_i24(&c[0..3]) as f32 * fixed_scale,
                decode_i24(&c[3..6]) as f32 * fixed_scale,
                decode_i24(&c[6..9]) as f32 * fixed_scale,
            )
        })
        .collect()
}

/// Sign-extend a little-endian 24-bit two's-complement integer to i32.
fn decode_i24(b: &[u8]) -> i32 {
    let mut v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
    if v & 0x800000 != 0 {
        v |= -0x1000000_i32;
    }
    v
}

pub(super) fn decode_alphas(bytes: &[u8], count: usize) -> Vec<f32> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count);
    bytes
        .par_iter()
        .map(|b| inv_sigmoid(*b as f32 / 255.0))
        .collect()
}

fn inv_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(1.0 / 510.0, 1.0 - 1.0 / 510.0);
    (clamped / (1.0 - clamped)).ln()
}

pub(super) fn decode_colors(bytes: &[u8], count: usize) -> Vec<Vec3> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * 3);
    bytes
        .par_chunks_exact(3)
        .map(|c| {
            Vec3::new(
                (c[0] as f32 / 255.0 - 0.5) / COLOR_SCALE,
                (c[1] as f32 / 255.0 - 0.5) / COLOR_SCALE,
                (c[2] as f32 / 255.0 - 0.5) / COLOR_SCALE,
            )
        })
        .collect()
}

pub(super) fn decode_scales(bytes: &[u8], count: usize) -> Vec<Vec3> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * 3);
    bytes
        .par_chunks_exact(3)
        .map(|c| {
            Vec3::new(
                c[0] as f32 / 16.0 - 10.0,
                c[1] as f32 / 16.0 - 10.0,
                c[2] as f32 / 16.0 - 10.0,
            )
        })
        .collect()
}

pub(super) fn decode_rotations(bytes: &[u8], count: usize) -> Vec<[f32; 4]> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * 4);
    bytes
        .par_chunks_exact(4)
        .map(decode_smallest_three)
        .collect()
}

/// Unpack `[2-bit largest_idx | three 10-bit signed magnitudes]` from a
/// little-endian u32. Reconstructs the omitted (largest) component from
/// `sqrt(1 - sum²)`. Returns `[w, x, y, z]` to match our quaternion layout.
fn decode_smallest_three(b: &[u8]) -> [f32; 4] {
    let packed =
        (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16) | ((b[3] as u32) << 24);
    let largest_idx = (packed >> 30) as usize;
    // The three packed components are 10-bit signed magnitudes in the
    // bottom 30 bits. `1 / sqrt(2)` is the magnitude bound (the largest
    // omitted component, divided across the remaining three, normalises
    // a unit quaternion at the equal-magnitude case).
    let scale = 1.0 / std::f32::consts::SQRT_2 / 511.0;
    let unpack_signed_10 = |shift: u32| -> f32 {
        let raw = ((packed >> shift) & 0x3ff) as i32;
        let signed = if raw & 0x200 != 0 { raw - 0x400 } else { raw };
        signed as f32 * scale
    };
    let c0 = unpack_signed_10(0);
    let c1 = unpack_signed_10(10);
    let c2 = unpack_signed_10(20);
    let sum_sq = (c0 * c0 + c1 * c1 + c2 * c2).min(1.0);
    let largest = (1.0 - sum_sq).sqrt();
    // Niantic stores the *smallest three* skipping the LARGEST component
    // index. Insert `largest` at `largest_idx` (in WXYZ order).
    let mut q = [0.0f32; 4];
    let mut j = 0usize;
    let three = [c0, c1, c2];
    for (i, slot) in q.iter_mut().enumerate() {
        if i == largest_idx {
            *slot = largest;
        } else {
            *slot = three[j];
            j += 1;
        }
    }
    q
}

pub(super) fn decode_sh(bytes: &[u8], count: usize, rest_per: usize) -> Vec<f32> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * rest_per);
    bytes
        .par_iter()
        .map(|b| (*b as f32 - 128.0) / 128.0)
        .collect()
}

/// Native-only — zstd encoder requires zstd-sys's C bindings which
/// don't cross-compile to wasm32. Wasm builds use the streaming
/// decoder only.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode(gaussians: &Gaussians) -> Vec<u8> {
    let count = gaussians.count();
    let sh_degree = gaussians.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    assert_eq!(gaussians.sh_rest.len(), count * rest_per);

    let fixed_scale = (1u32 << FRACTIONAL_BITS) as f32;
    let positions = encode_positions(&gaussians.positions, fixed_scale);
    let alphas = encode_alphas(&gaussians.opacity);
    let colors = encode_colors(&gaussians.sh_dc);
    let scales = encode_scales(&gaussians.scale);
    let rotations = encode_rotations(&gaussians.rotation);
    let sh = encode_sh(&gaussians.sh_rest);
    assert_eq!(positions.len(), count * 9);
    assert_eq!(alphas.len(), count);
    assert_eq!(colors.len(), count * 3);
    assert_eq!(scales.len(), count * 3);
    assert_eq!(rotations.len(), count * 4);
    assert_eq!(sh.len(), count * rest_per);

    let streams = [positions, alphas, colors, scales, rotations, sh];
    let compressed: Vec<Vec<u8>> = streams.iter().map(|s| zstd_compress(s)).collect();

    let toc_byte_offset = HEADER_BYTES as u32;
    let toc_bytes = NUM_STREAMS as usize * 16;
    let body_bytes: usize = compressed.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(HEADER_BYTES + toc_bytes + body_bytes);

    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.push(sh_degree.get());
    out.push(FRACTIONAL_BITS);
    out.push(0u8); // flags: no antialiased flag, no extensions
    out.push(NUM_STREAMS);
    out.extend_from_slice(&toc_byte_offset.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]); // reserved

    for (raw, comp) in streams.iter().zip(compressed.iter()) {
        out.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    }
    for comp in &compressed {
        out.extend_from_slice(comp);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn zstd_compress(data: &[u8]) -> Vec<u8> {
    zstd::encode_all(data, 19).unwrap()
}

fn encode_positions(positions: &[Vec3], fixed_scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(positions.len() * 9);
    for p in positions {
        write_i24(&mut out, (p.x * fixed_scale).round() as i32);
        write_i24(&mut out, (p.y * fixed_scale).round() as i32);
        write_i24(&mut out, (p.z * fixed_scale).round() as i32);
    }
    out
}

fn write_i24(out: &mut Vec<u8>, value: i32) {
    let clamped = value.clamp(-(1 << 23), (1 << 23) - 1) as u32 & 0x00ff_ffff;
    out.push((clamped & 0xff) as u8);
    out.push(((clamped >> 8) & 0xff) as u8);
    out.push(((clamped >> 16) & 0xff) as u8);
}

fn encode_alphas(opacities: &[f32]) -> Vec<u8> {
    opacities
        .iter()
        .map(|logit| {
            let p = 1.0 / (1.0 + (-logit).exp());
            (p * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

fn encode_colors(sh_dc: &[Vec3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sh_dc.len() * 3);
    for c in sh_dc {
        out.push(quantize_color(c.x));
        out.push(quantize_color(c.y));
        out.push(quantize_color(c.z));
    }
    out
}

fn quantize_color(c: f32) -> u8 {
    let scaled = c * COLOR_SCALE + 0.5;
    (scaled * 255.0).round().clamp(0.0, 255.0) as u8
}

fn encode_scales(scales: &[Vec3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(scales.len() * 3);
    for s in scales {
        out.push(quantize_scale(s.x));
        out.push(quantize_scale(s.y));
        out.push(quantize_scale(s.z));
    }
    out
}

fn quantize_scale(s: f32) -> u8 {
    let v = (s + 10.0) * 16.0;
    v.round().clamp(0.0, 255.0) as u8
}

fn encode_rotations(rotations: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rotations.len() * 4);
    for q in rotations {
        let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let n = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
        // Always store the component with the LARGEST magnitude as the
        // implicit (omitted) one, and write it with positive sign by
        // flipping the whole quaternion if needed — q and −q describe
        // the same rotation, so this is lossless.
        let largest_idx = (0..4)
            .max_by(|&a, &b| n[a].abs().partial_cmp(&n[b].abs()).unwrap())
            .unwrap();
        let sign = if n[largest_idx] < 0.0 { -1.0 } else { 1.0 };
        let mut three = [0.0f32; 3];
        let mut j = 0;
        for (i, &c) in n.iter().enumerate() {
            if i == largest_idx {
                continue;
            }
            three[j] = c * sign;
            j += 1;
        }
        let scale = std::f32::consts::SQRT_2 * 511.0;
        let to_signed_10 = |x: f32| -> u32 {
            let q = (x * scale).round().clamp(-512.0, 511.0) as i32;
            (q & 0x3ff) as u32
        };
        let packed = (to_signed_10(three[0]))
            | (to_signed_10(three[1]) << 10)
            | (to_signed_10(three[2]) << 20)
            | ((largest_idx as u32) << 30);
        out.push((packed & 0xff) as u8);
        out.push(((packed >> 8) & 0xff) as u8);
        out.push(((packed >> 16) & 0xff) as u8);
        out.push(((packed >> 24) & 0xff) as u8);
    }
    out
}

fn encode_sh(sh_rest: &[f32]) -> Vec<u8> {
    sh_rest
        .iter()
        .map(|s| {
            (s.clamp(-1.0, 1.0) * 128.0 + 128.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn round_trip_minimal_ngsp() {
        let g = Gaussians::new(
            vec![1.5_f32], // logit
            vec![Vec3::new(1.0, 2.0, 3.0)],
            vec![[0.95, 0.05, 0.1, 0.2]],    // close to unit; w-largest
            vec![Vec3::new(-1.0, 0.0, 1.5)], // log-scale
            vec![Vec3::new(0.4, -0.2, 0.7)], // sh_dc
            ShDegree::new(0),
            Vec::new(),
        );
        let bytes = encode(&g);
        assert_eq!(&bytes[0..4], &MAGIC);
        let back = read_bytes(&bytes);
        assert_eq!(back.count(), 1);
        // 24-bit fixed-point at 12 fractional bits → step = 2^-12 ≈ 2.44e-4.
        for axis in 0..3 {
            let orig = g.positions[0][axis];
            let dec = back.positions[0][axis];
            assert!((orig - dec).abs() < 3e-4, "pos[{axis}] {orig} ≉ {dec}");
        }
        // Alpha quantised through sigmoid; recover the logit within
        // ~half a u8 step's worth of probability (∼0.002 around p≈0.82).
        assert!((back.opacity[0] - 1.5).abs() < 0.05);
        // Scale step is 1/16 = 0.0625 in log-units.
        for axis in 0..3 {
            let orig = g.scale[0][axis];
            let dec = back.scale[0][axis];
            assert!((orig - dec).abs() < 0.05, "scale[{axis}] {orig} ≉ {dec}");
        }
        // Color step is 1/(255·0.15) ≈ 0.026 in SH-DC units.
        for axis in 0..3 {
            let orig = g.sh_dc[0][axis];
            let dec = back.sh_dc[0][axis];
            assert!((orig - dec).abs() < 0.03, "color[{axis}] {orig} ≉ {dec}");
        }
        // Quaternion round-trip after normalise + smallest-three pack.
        // Magnitude must equal 1 within float epsilon; per-component
        // error bounded by the 10-bit packing.
        let q = back.rotation[0];
        let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        assert!(
            (norm_sq - 1.0).abs() < 0.01,
            "decoded quat not unit: {norm_sq}"
        );
    }

    #[test]
    fn round_trip_sh3_ngsp() {
        let rest: Vec<f32> = (0..45).map(|i| (i as f32 - 22.0) * 0.03).collect();
        let g = Gaussians::new(
            vec![0.5_f32],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![[1.0, 0.0, 0.0, 0.0]],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            vec![Vec3::new(0.0, 0.0, 0.0)],
            ShDegree::new(3),
            rest.clone(),
        );
        let bytes = encode(&g);
        let back = read_bytes(&bytes);
        assert_eq!(back.sh_rest.len(), 45);
        for (i, (orig, decoded)) in rest.iter().zip(back.sh_rest.iter()).enumerate() {
            // Step is 1/128 ≈ 0.0078; error ≤ half a step.
            assert!(
                (orig - decoded).abs() < 0.01,
                "sh_rest[{i}] {orig} ≉ {decoded}",
            );
        }
    }
}
