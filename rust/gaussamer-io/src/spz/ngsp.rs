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

use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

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

/// NGSP v4 encoder — kept for streaming decoder tests only.
#[cfg(test)]
pub(super) fn encode(gaussians: &Gaussians) -> Vec<u8> {
    let reordered = morton_reorder(gaussians);
    encode_ordered(&reordered)
}

#[cfg(test)]
fn encode_ordered(gaussians: &Gaussians) -> Vec<u8> {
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
    let sh_sparse = sparsify_sh(&gaussians.sh_rest);
    let sh = encode_sh(&sh_sparse);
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
    out.push(0u8);
    out.push(NUM_STREAMS);
    out.extend_from_slice(&toc_byte_offset.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);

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
fn morton_order_slice(positions: &[Vec3]) -> Vec<usize> {
    if positions.is_empty() {
        return vec![];
    }
    let (min, max) = position_bounds(positions);
    let extent = max - min;
    let inv = Vec3::new(
        if extent.x > 0.0 { 1.0 / extent.x } else { 0.0 },
        if extent.y > 0.0 { 1.0 / extent.y } else { 0.0 },
        if extent.z > 0.0 { 1.0 / extent.z } else { 0.0 },
    );
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_unstable_by_key(|&i| {
        let n = (positions[i] - min) * inv;
        let x = (n.x.clamp(0.0, 1.0) * 2097151.0) as u32;
        let y = (n.y.clamp(0.0, 1.0) * 2097151.0) as u32;
        let z = (n.z.clamp(0.0, 1.0) * 2097151.0) as u32;
        morton_encode_3d(x, y, z)
    });
    order
}

#[cfg(test)]
fn morton_reorder(g: &Gaussians) -> Gaussians {
    reorder(g, &morton_order_slice(&g.positions))
}

fn position_bounds(positions: &[Vec3]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        min = min.min(*p);
        max = max.max(*p);
    }
    (min, max)
}

const fn morton_encode_3d(x: u32, y: u32, z: u32) -> u64 {
    expand_bits(x) | (expand_bits(y) << 1) | (expand_bits(z) << 2)
}

const fn expand_bits(v: u32) -> u64 {
    let mut v = v as u64 & 0x1f_ffff;
    v = (v | (v << 32)) & 0x1f00000000ffff;
    v = (v | (v << 16)) & 0x1f0000ff0000ff;
    v = (v | (v << 8)) & 0x100f00f00f00f00f;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}

#[cfg(not(target_arch = "wasm32"))]
fn zstd_compress(data: &[u8]) -> Vec<u8> {
    zstd::encode_all(data, 22).unwrap()
}

fn byte_shuffle(data: &[u8], elem_size: usize) -> Vec<u8> {
    assert_eq!(data.len() % elem_size, 0);
    let n = data.len() / elem_size;
    let mut out = vec![0u8; data.len()];
    for i in 0..n {
        for j in 0..elem_size {
            out[j * n + i] = data[i * elem_size + j];
        }
    }
    out
}

fn byte_unshuffle(data: &[u8], elem_size: usize) -> Vec<u8> {
    assert_eq!(data.len() % elem_size, 0);
    let n = data.len() / elem_size;
    let mut out = vec![0u8; data.len()];
    for i in 0..n {
        for j in 0..elem_size {
            out[i * elem_size + j] = data[j * n + i];
        }
    }
    out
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

#[cfg(test)]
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

#[cfg(not(target_arch = "wasm32"))]
fn encode_rotations_compact(rotations: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rotations.len() * 4);
    for q in rotations {
        let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let n = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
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
        let scale = std::f32::consts::SQRT_2 * 127.0;
        out.push(largest_idx as u8);
        for &v in &three {
            let q = (v * scale).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn decode_rotations_compact(bytes: &[u8], count: usize) -> Vec<[f32; 4]> {
    use rayon::prelude::*;
    assert_eq!(bytes.len(), count * 4);
    bytes
        .par_chunks_exact(4)
        .map(|b| {
            let largest_idx = b[0] as usize;
            let scale = 1.0 / std::f32::consts::SQRT_2 / 127.0;
            let c0 = b[1] as i8 as f32 * scale;
            let c1 = b[2] as i8 as f32 * scale;
            let c2 = b[3] as i8 as f32 * scale;
            let sum_sq = (c0 * c0 + c1 * c1 + c2 * c2).min(1.0);
            let largest = (1.0 - sum_sq).sqrt();
            let mut q = [0.0f32; 4];
            let three = [c0, c1, c2];
            let mut j = 0usize;
            for (i, slot) in q.iter_mut().enumerate() {
                if i == largest_idx {
                    *slot = largest;
                } else {
                    *slot = three[j];
                    j += 1;
                }
            }
            q
        })
        .collect()
}

const SH_SPARSIFY_THRESHOLD: f32 = 0.05;

fn sparsify_sh(sh_rest: &[f32]) -> Vec<f32> {
    sh_rest
        .iter()
        .map(|&s| {
            if s.abs() < SH_SPARSIFY_THRESHOLD {
                0.0
            } else {
                s
            }
        })
        .collect()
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

// ---------------------------------------------------------------------------
// Progressive (importance-ordered, chunked) NGSP — magic `NGPR`.
//
// Splats are sorted most-significant-first and written in geometric tiers,
// each tier a complete splat-subset (all 6 attributes, attribute-major,
// one ZSTD blob). A streaming reader decodes tier-by-tier so a small prefix
// (~6 % of splats) renders a complete coarse scene, densifying as later
// tiers arrive — the progressive-JPEG analog for splats. Reorder is safe:
// the render depth-sorts every frame, and a global reorder only perturbs
// the (non-commutative, no-canonical-order) composite of coincident splats
// — visually equivalent, as PlayCanvas's spatial-sort SOGS demonstrates.
// ---------------------------------------------------------------------------

pub(super) const PROG_MAGIC: [u8; 4] = *b"NGPR";
pub(super) const PROG_VERSION: u32 = 1;
pub(super) const PROG_HEADER_BYTES: usize = 16;
pub const PROG_FLAG_PQ: u8 = 0x04;
pub const PROG_FLAG_SHUFFLE: u8 = 0x02;
pub const PROG_FLAG_SPATIAL: u8 = 0x01;

/// Descending importance permutation: most visually significant splats
/// first. Score = `sigmoid(opacity) · exp(Σ log-scale)` (coverage-weighted
/// brightness) in log-space to avoid overflow.
///
/// When `camera_eye` is provided, the score is augmented with a
/// distance term promoting splats near the initial viewpoint.
/// `dist_weight` controls strength: 0 = pure importance, 2 = full
/// projected-area model (∝ 1/dist²).
#[cfg(not(target_arch = "wasm32"))]
fn importance_order(g: &Gaussians, camera_eye: Option<Vec3>, dist_weight: f32) -> Vec<usize> {
    let log_score = |i: usize| -> f32 {
        let p = 1.0 / (1.0 + (-g.opacity[i]).exp());
        let s = g.scale[i];
        let min_scale = s.x.min(s.y).min(s.z);
        let base = p.ln() + s.x + s.y + s.z - min_scale;
        match camera_eye {
            Some(eye) => {
                let dist = (g.positions[i] - eye).length().max(0.01);
                base - dist_weight * dist.ln()
            }
            None => base,
        }
    };
    let mut order: Vec<usize> = (0..g.count()).collect();
    order.sort_unstable_by(|&a, &b| log_score(b).total_cmp(&log_score(a)).then(a.cmp(&b)));
    order
}

#[cfg(not(target_arch = "wasm32"))]
fn reorder(g: &Gaussians, order: &[usize]) -> Gaussians {
    let rest_per = g.sh_degree.rest_floats_per_gaussian();
    let mut sh_rest = Vec::with_capacity(g.sh_rest.len());
    for &i in order {
        sh_rest.extend_from_slice(&g.sh_rest[i * rest_per..(i + 1) * rest_per]);
    }
    Gaussians::new(
        order.iter().map(|&i| g.opacity[i]).collect(),
        order.iter().map(|&i| g.positions[i]).collect(),
        order.iter().map(|&i| g.rotation[i]).collect(),
        order.iter().map(|&i| g.scale[i]).collect(),
        order.iter().map(|&i| g.sh_dc[i]).collect(),
        g.sh_degree,
        sh_rest,
    )
}

/// Tier boundaries `[0, …, count]` from the given fractions, deduped so a
/// small scene never emits empty tiers.
fn prog_tier_bounds(count: usize, fracs: &[f32]) -> Vec<usize> {
    let mut bounds = vec![0usize];
    for &f in fracs {
        let b = ((count as f32 * f).round() as usize).min(count);
        if b > *bounds.last().unwrap() {
            bounds.push(b);
        }
    }
    if *bounds.last().unwrap() != count {
        bounds.push(count);
    }
    bounds
}

/// Camera view cone for frustum-aware spatial ordering.
/// All coordinates in raw dataset space (before sidecar transform).
#[cfg(not(target_arch = "wasm32"))]
pub struct ViewCamera {
    pub eye: Vec3,
    pub forward: Vec3,
    pub cos_half_fov: f32,
}

/// Spatial ordering strategy for progressive encoding.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub enum SpatialMode {
    /// Hard frustum cone: in-cone splats get `+weight - 2·ln(dist)`,
    /// out-of-cone splats keep base importance only.
    Cone { weight: f32 },
    /// Smooth projected screen contribution: score blends base
    /// importance with angular proximity to the view center and
    /// distance attenuation. `weight` scales the spatial term.
    Projected { weight: f32 },
    /// Spatial for the first `budget` fraction of splats,
    /// importance ordering for the rest.  Fixes the mid-tier PSNR
    /// dip that full-spatial causes at 12-25 %.
    Hybrid { weight: f32, budget: f32 },
}

#[cfg(not(target_arch = "wasm32"))]
fn spatial_importance_order(g: &Gaussians, camera: &ViewCamera, mode: &SpatialMode) -> Vec<usize> {
    let base_score = |i: usize| -> f32 {
        let p = 1.0 / (1.0 + (-g.opacity[i]).exp());
        let s = g.scale[i];
        let min_scale = s.x.min(s.y).min(s.z);
        p.ln() + s.x + s.y + s.z - min_scale
    };
    let spatial_score = |i: usize, weight: f32| -> f32 {
        let base = base_score(i);
        let to_splat = g.positions[i] - camera.eye;
        let dist = to_splat.length().max(0.01);
        let cos_angle = to_splat.dot(camera.forward) / dist;
        if cos_angle >= camera.cos_half_fov {
            base + weight - 2.0 * dist.ln()
        } else {
            base
        }
    };
    match *mode {
        SpatialMode::Cone { weight } => {
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.sort_unstable_by(|&a, &b| {
                spatial_score(b, weight)
                    .total_cmp(&spatial_score(a, weight))
                    .then(a.cmp(&b))
            });
            order
        }
        SpatialMode::Projected { weight } => {
            let proj = |i: usize| -> f32 {
                let base = base_score(i);
                let to_splat = g.positions[i] - camera.eye;
                let dist = to_splat.length().max(0.01);
                let cos_angle = to_splat.dot(camera.forward) / dist;
                if cos_angle > 0.0 {
                    base + weight * cos_angle - 2.0 * dist.ln()
                } else {
                    base - weight
                }
            };
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.sort_unstable_by(|&a, &b| proj(b).total_cmp(&proj(a)).then(a.cmp(&b)));
            order
        }
        SpatialMode::Hybrid { weight, budget } => {
            let budget_count = ((g.count() as f32 * budget).round() as usize).min(g.count());
            let mut order: Vec<usize> = (0..g.count()).collect();
            order.select_nth_unstable_by(budget_count, |&a, &b| {
                spatial_score(b, weight).total_cmp(&spatial_score(a, weight))
            });
            order[..budget_count].sort_unstable_by(|&a, &b| {
                spatial_score(b, weight)
                    .total_cmp(&spatial_score(a, weight))
                    .then(a.cmp(&b))
            });
            order[budget_count..]
                .sort_unstable_by(|&a, &b| base_score(b).total_cmp(&base_score(a)).then(a.cmp(&b)));
            order
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const fn pq_flags(sh_degree: ShDegree) -> u8 {
    let rest_per = sh_degree.rest_floats_per_gaussian();
    if rest_per > 0 && rest_per.is_multiple_of(super::pq::SUBSPACE_DIM) {
        PROG_FLAG_PQ
    } else {
        0
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode_progressive(
    gaussians: &Gaussians,
    camera_eye: Option<Vec3>,
    dist_weight: f32,
    tier_fracs: &[f32],
) -> Vec<u8> {
    let g = reorder(
        gaussians,
        &importance_order(gaussians, camera_eye, dist_weight),
    );
    write_progressive_tiers(&g, tier_fracs, PROG_FLAG_SHUFFLE | pq_flags(g.sh_degree))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode_progressive_spatial(
    gaussians: &Gaussians,
    camera: &ViewCamera,
    mode: &SpatialMode,
    tier_fracs: &[f32],
) -> Vec<u8> {
    let g = reorder(
        gaussians,
        &spatial_importance_order(gaussians, camera, mode),
    );
    write_progressive_tiers(
        &g,
        tier_fracs,
        PROG_FLAG_SHUFFLE | PROG_FLAG_SPATIAL | pq_flags(g.sh_degree),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn write_progressive_tiers(g: &Gaussians, fracs: &[f32], flags: u8) -> Vec<u8> {
    let count = g.count();
    let sh_degree = g.sh_degree;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = (1u32 << FRACTIONAL_BITS) as f32;
    let bounds = prog_tier_bounds(count, fracs);

    let mut tiers: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    for w in bounds.windows(2) {
        let (s, e) = (w[0], w[1]);
        let morton = morton_order_slice(&g.positions[s..e]);
        let positions: Vec<Vec3> = morton.iter().map(|&i| g.positions[s + i]).collect();
        let opacity: Vec<f32> = morton.iter().map(|&i| g.opacity[s + i]).collect();
        let sh_dc: Vec<Vec3> = morton.iter().map(|&i| g.sh_dc[s + i]).collect();
        let scale: Vec<Vec3> = morton.iter().map(|&i| g.scale[s + i]).collect();
        let rotation: Vec<[f32; 4]> = morton.iter().map(|&i| g.rotation[s + i]).collect();
        let sh_tier: Vec<f32> = morton
            .iter()
            .flat_map(|&i| {
                let base = (s + i) * rest_per;
                g.sh_rest[base..base + rest_per].iter().copied()
            })
            .collect();
        let sh_sparse = sparsify_sh(&sh_tier);
        let sh_encoded = encode_sh(&sh_sparse);
        let mut non_sh = Vec::new();
        non_sh.extend_from_slice(&byte_shuffle(&encode_positions(&positions, fixed_scale), 9));
        non_sh.extend_from_slice(&encode_alphas(&opacity));
        non_sh.extend_from_slice(&byte_shuffle(&encode_colors(&sh_dc), 3));
        non_sh.extend_from_slice(&byte_shuffle(&encode_scales(&scale), 3));
        non_sh.extend_from_slice(&byte_shuffle(&encode_rotations_compact(&rotation), 4));
        let tier_count = e - s;
        let try_pq = flags & PROG_FLAG_PQ != 0 && tier_count >= 100_000;
        let (uncomp_len, comp) = if try_pq {
            let (codebook, indices) = super::pq::encode(&sh_encoded, rest_per);
            let mut raw_pq = non_sh.clone();
            raw_pq.extend_from_slice(&codebook);
            raw_pq.extend_from_slice(&indices);
            let comp_pq = zstd_compress(&raw_pq);

            let mut raw_plain = non_sh;
            raw_plain.extend_from_slice(&sh_encoded);
            let comp_plain = zstd_compress(&raw_plain);

            if comp_pq.len() * 10 < comp_plain.len() * 9 {
                (raw_pq.len(), comp_pq)
            } else {
                (raw_plain.len(), comp_plain)
            }
        } else {
            non_sh.extend_from_slice(&sh_encoded);
            let comp = zstd_compress(&non_sh);
            (non_sh.len(), comp)
        };
        tiers.push((e - s, uncomp_len, comp));
    }

    let num_tiers = tiers.len() as u8;
    let body: usize = tiers.iter().map(|t| t.2.len()).sum();
    let mut out = Vec::with_capacity(PROG_HEADER_BYTES + tiers.len() * 12 + body);
    out.extend_from_slice(&PROG_MAGIC);
    out.extend_from_slice(&PROG_VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.push(sh_degree.get());
    out.push(num_tiers);
    out.push(flags);
    out.push(0u8);
    for (tc, uncomp, comp) in &tiers {
        out.extend_from_slice(&(*tc as u32).to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(*uncomp as u32).to_le_bytes());
    }
    for (_, _, comp) in &tiers {
        out.extend_from_slice(comp);
    }
    out
}

/// One tier's TOC entry: splat count + compressed/uncompressed byte sizes,
/// plus the file offset of its compressed blob.
#[derive(Clone, Copy, Debug)]
pub struct ProgTier {
    pub count: usize,
    pub file_offset: usize,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
}

/// Parsed `NGPR` header + tier TOC.
#[derive(Clone, Debug)]
pub struct ProgHeader {
    pub flags: u8,
    pub num_points: usize,
    pub sh_degree: ShDegree,
    pub tiers: Vec<ProgTier>,
}

pub fn parse_progressive_header(bytes: &[u8]) -> ProgHeader {
    assert!(bytes.len() >= PROG_HEADER_BYTES, "NGPR header truncated");
    assert_eq!(&bytes[0..4], &PROG_MAGIC, "NGPR magic mismatch");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, PROG_VERSION, "only NGPR v1 supported");
    let num_points = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree = ShDegree::new(bytes[12]);
    let num_tiers = bytes[13] as usize;
    let flags = bytes[14];
    let toc_len = num_tiers * 12;
    assert!(
        bytes.len() >= PROG_HEADER_BYTES + toc_len,
        "NGPR TOC truncated"
    );
    let mut tiers = Vec::with_capacity(num_tiers);
    let mut cursor = PROG_HEADER_BYTES + toc_len;
    for i in 0..num_tiers {
        let o = PROG_HEADER_BYTES + i * 12;
        let count = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let comp = u32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap()) as usize;
        let uncomp = u32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap()) as usize;
        tiers.push(ProgTier {
            count,
            file_offset: cursor,
            compressed_size: comp,
            uncompressed_size: uncomp,
        });
        cursor += comp;
    }
    ProgHeader {
        flags,
        num_points,
        sh_degree,
        tiers,
    }
}

/// Decode one decompressed tier blob (attribute-major) and append its
/// splats to the accumulators. Shared by the eager reader and the
/// streaming web path.
pub fn decode_tier_into(
    raw: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    acc: &mut ProgAccum,
) {
    let tc = tier.count;
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let fixed_scale = 1.0 / (1u32 << FRACTIONAL_BITS) as f32;
    let (mut o, take) = (0usize, |o: &mut usize, n: usize| {
        let s = *o;
        *o += n;
        s..*o
    });
    let pos = take(&mut o, tc * 9);
    let alpha = take(&mut o, tc);
    let color = take(&mut o, tc * 3);
    let scale = take(&mut o, tc * 3);
    let rot = take(&mut o, tc * 4);
    let non_sh_bytes = o;
    let expected_pq =
        non_sh_bytes + super::pq::codebook_bytes(rest_per) + super::pq::indices_bytes(tc, rest_per);
    let use_pq = flags & PROG_FLAG_PQ != 0 && rest_per > 0 && raw.len() == expected_pq;
    let sh = if use_pq {
        let cb = take(&mut o, super::pq::codebook_bytes(rest_per));
        let idx = take(&mut o, super::pq::indices_bytes(tc, rest_per));
        (cb, idx)
    } else {
        let r = take(&mut o, tc * rest_per);
        (r.clone(), r)
    };
    assert_eq!(o, raw.len(), "NGPR tier blob size mismatch");
    if flags & PROG_FLAG_SHUFFLE != 0 {
        let pos_us = byte_unshuffle(&raw[pos], 9);
        let color_us = byte_unshuffle(&raw[color], 3);
        let scale_us = byte_unshuffle(&raw[scale], 3);
        let rot_us = byte_unshuffle(&raw[rot], 4);
        acc.positions
            .extend(decode_positions(&pos_us, tc, fixed_scale));
        acc.opacity.extend(decode_alphas(&raw[alpha], tc));
        acc.sh_dc.extend(decode_colors(&color_us, tc));
        acc.scale.extend(decode_scales(&scale_us, tc));
        acc.rotation.extend(decode_rotations_compact(&rot_us, tc));
    } else {
        acc.positions
            .extend(decode_positions(&raw[pos], tc, fixed_scale));
        acc.opacity.extend(decode_alphas(&raw[alpha], tc));
        acc.sh_dc.extend(decode_colors(&raw[color], tc));
        acc.scale.extend(decode_scales(&raw[scale], tc));
        acc.rotation.extend(decode_rotations(&raw[rot], tc));
    }
    if use_pq {
        let sh_bytes = super::pq::decode(&raw[sh.0], &raw[sh.1], tc, rest_per);
        acc.sh_rest.extend(decode_sh(&sh_bytes, tc, rest_per));
    } else {
        acc.sh_rest.extend(decode_sh(&raw[sh.0], tc, rest_per));
    }
}

/// Growing per-attribute accumulators for progressive decode.
#[derive(Default)]
pub struct ProgAccum {
    pub positions: Vec<Vec3>,
    pub opacity: Vec<f32>,
    pub sh_dc: Vec<Vec3>,
    pub scale: Vec<Vec3>,
    pub rotation: Vec<[f32; 4]>,
    pub sh_rest: Vec<f32>,
}

impl ProgAccum {
    /// Clone the splats decoded so far into a renderer-shaped
    /// [`Gaussians`], leaving the accumulator to keep growing as later
    /// tiers arrive. Used by the streaming path to push each cumulative
    /// refinement to the viewer.
    pub fn snapshot(&self, sh_degree: ShDegree) -> Gaussians {
        Gaussians::new(
            self.opacity.clone(),
            self.positions.clone(),
            self.rotation.clone(),
            self.scale.clone(),
            self.sh_dc.clone(),
            sh_degree,
            self.sh_rest.clone(),
        )
    }

    pub fn into_gaussians(self, sh_degree: ShDegree) -> Gaussians {
        Gaussians::new(
            self.opacity,
            self.positions,
            self.rotation,
            self.scale,
            self.sh_dc,
            sh_degree,
            self.sh_rest,
        )
    }
}

/// Decompress one tier's compressed blob and append its splats to `acc`.
/// The streaming web path calls this once per tier as bytes arrive,
/// pushing the growing `acc` to the viewer between calls.
pub fn decode_tier(
    compressed: &[u8],
    tier: &ProgTier,
    sh_degree: ShDegree,
    flags: u8,
    acc: &mut ProgAccum,
) {
    let raw = decompress(compressed, tier.uncompressed_size);
    decode_tier_into(&raw, tier, sh_degree, flags, acc);
}

/// Eager full decode of an `NGPR` file (all tiers concatenated). Native
/// + wasm; the streaming web path decodes tier-by-tier instead.
pub(super) fn read_progressive(bytes: &[u8]) -> Gaussians {
    let header = parse_progressive_header(bytes);
    let mut acc = ProgAccum::default();
    for tier in &header.tiers {
        let raw = decompress(
            &bytes[tier.file_offset..tier.file_offset + tier.compressed_size],
            tier.uncompressed_size,
        );
        decode_tier_into(&raw, tier, header.sh_degree, header.flags, &mut acc);
    }
    assert_eq!(
        acc.positions.len(),
        header.num_points,
        "NGPR count mismatch"
    );
    acc.into_gaussians(header.sh_degree)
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
            let tol = if orig.abs() < SH_SPARSIFY_THRESHOLD {
                SH_SPARSIFY_THRESHOLD
            } else {
                0.01
            };
            assert!(
                (orig - decoded).abs() < tol,
                "sh_rest[{i}] {orig} ≉ {decoded}",
            );
        }
    }

    #[test]
    fn progressive_round_trip() {
        let n = 300;
        let rest_per = ShDegree::new(3).rest_floats_per_gaussian();
        let g = Gaussians::new(
            (0..n).map(|i| (i as f32 / n as f32) * 2.0 - 1.0).collect(),
            (0..n)
                .map(|i| {
                    let f = i as f32 * 0.02;
                    Vec3::new(f.sin() * 4.0, f.cos() * 4.0, f * 0.05)
                })
                .collect(),
            (0..n).map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
            (0..n)
                .map(|i| Vec3::splat((i as f32 % 5.0) - 2.0))
                .collect(),
            (0..n).map(|_| Vec3::new(0.3, -0.1, 0.5)).collect(),
            ShDegree::new(3),
            (0..n * rest_per)
                .map(|i| (i as f32 * 0.001).sin())
                .collect(),
        );
        let bytes = encode_progressive(&g, None, 0.0, crate::spz::DEFAULT_TIER_FRACS);
        assert_eq!(&bytes[0..4], &PROG_MAGIC);
        let back = read_progressive(&bytes);
        assert_eq!(back.count(), n);
        assert_eq!(back.sh_rest.len(), n * rest_per);
        for p in &back.positions {
            assert!(p.x.is_finite());
            assert!(p.y.is_finite());
            assert!(p.z.is_finite());
        }
        for &o in &back.opacity {
            assert!(o.is_finite());
        }
    }
}
