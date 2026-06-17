//! SPZ-family scene-file dispatcher.
//!
//! Two wire formats live under sibling modules:
//! * [`gspz`] — in-house format, magic `GSPZ`, gzip body. Conventional
//!   extension: `.gspz`.
//! * [`ngsp`] — Niantic SPZ v4, magic `NGSP`, 32 B header + TOC +
//!   six independent ZSTD streams. Conventional extension: `.spz`.
//!
//! The reader peeks the first four bytes regardless of extension, so a
//! mis-named file still decodes correctly; the extension routing in
//! [`crate::read_scene`] is just a fast-path filter that catches
//! "really not a splat file" before mmap/IO.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gaussamer_types::Gaussians;
use glam::Vec3;

mod gspz;
mod ngsp;
mod ngsp_stream;

pub use ngsp::{
    PROG_FLAG_SPATIAL, ProgAccum, ProgHeader, ProgTier, decode_tier, decode_tier_into,
    parse_progressive_header,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ngsp::{SpatialMode, ViewCamera};
pub use ngsp_stream::{
    DecodeEvent, FieldMask, PartialGaussians, StreamingDecoder, decode_rotations_stream,
    decode_sh_rest,
};

/// Wire format detected from a `.spz` byte stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpzFormat {
    /// In-house format (`b"GSPZ"`, 16 B header, gzip body). Conventional
    /// extension: `.gspz`. Kept for backward compat with already-encoded
    /// files this crate has written; new encoders should prefer
    /// [`SpzFormat::NgspV4`] for smaller wire size + streamability.
    Gspz,
    /// Niantic SPZ v4 (`b"NGSP"`, 32 B header, TOC + 6 ZSTD streams).
    /// Conventional extension: `.spz`. Smaller wire size,
    /// parallel-decodable, on the Khronos `KHR_gaussian_splatting`
    /// standardisation track.
    NgspV4,
    /// Importance-ordered progressive (`b"NGPR"`): splats sorted
    /// most-significant-first, written in geometric tiers (each a
    /// complete splat-subset). A streaming reader renders a coarse whole
    /// scene from the first tier and densifies as later tiers arrive.
    NgspProgressive,
}

/// Encoder choice for [`encode`] / [`write_spz_file`]. Mirrors the
/// detection enum so callers can opt into the modern format without
/// having to remember the per-format function names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub enum SpzEncoder {
    /// Legacy in-house GSPZ — kept as the default to preserve existing
    /// CI golden hashes. Switch the default once we re-lock those.
    #[default]
    Gspz,
    /// Niantic SPZ v4 — preferred for new content.
    NgspV4,
    /// Importance-ordered progressive tiers (`NGPR`) for streaming.
    NgspProgressive,
}

/// Peek the first four bytes to identify the wire format. Panics if the
/// magic matches neither — same fail-fast contract as the per-format
/// readers.
pub fn detect_format(bytes: &[u8]) -> SpzFormat {
    assert!(
        bytes.len() >= 4,
        "spz file truncated (got {} bytes)",
        bytes.len()
    );
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    if magic == gspz::MAGIC {
        SpzFormat::Gspz
    } else if magic == ngsp::MAGIC {
        SpzFormat::NgspV4
    } else if magic == ngsp::PROG_MAGIC {
        SpzFormat::NgspProgressive
    } else {
        panic!("spz/gspz magic mismatch: got {magic:?}");
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_spz_file(path: &Path) -> Gaussians {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_spz_bytes(&mmap)
}

pub fn read_spz_bytes(bytes: &[u8]) -> Gaussians {
    match detect_format(bytes) {
        SpzFormat::Gspz => gspz::read_bytes(bytes),
        SpzFormat::NgspV4 => ngsp::read_bytes(bytes),
        SpzFormat::NgspProgressive => ngsp::read_progressive(bytes),
    }
}

/// Encode `gaussians` using `format`. The returned bytes are
/// self-describing — [`read_spz_bytes`] will pick the right decoder
/// based on magic.
///
/// Native-only — both encoders need zstd or gzip writers that don't
/// cross-compile to wasm. Browser code only ever needs to decode.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_spz(gaussians: &Gaussians, format: SpzEncoder) -> Vec<u8> {
    match format {
        SpzEncoder::Gspz => gspz::encode(gaussians),
        SpzEncoder::NgspV4 => ngsp::encode(gaussians),
        SpzEncoder::NgspProgressive => {
            ngsp::encode_progressive(gaussians, None, 0.0, &ngsp::PROG_TIER_FRACS)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn encode_progressive_view_dependent(
    gaussians: &Gaussians,
    camera_eye: Vec3,
    dist_weight: f32,
) -> Vec<u8> {
    ngsp::encode_progressive(
        gaussians,
        Some(camera_eye),
        dist_weight,
        &ngsp::PROG_TIER_FRACS,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub fn encode_progressive_with_tiers(gaussians: &Gaussians, tier_fracs: &[f32]) -> Vec<u8> {
    ngsp::encode_progressive(gaussians, None, 0.0, tier_fracs)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn encode_progressive_spatial(
    gaussians: &Gaussians,
    camera: &ViewCamera,
    mode: &SpatialMode,
    tier_fracs: &[f32],
) -> Vec<u8> {
    ngsp::encode_progressive_spatial(gaussians, camera, mode, tier_fracs)
}

pub const DEFAULT_TIER_FRACS: &[f32] = &[0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0];

#[cfg(not(target_arch = "wasm32"))]
pub fn write_spz_file(path: &Path, gaussians: &Gaussians, format: SpzEncoder) {
    use std::io::Write;
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&encode_spz(gaussians, format)).unwrap();
}
