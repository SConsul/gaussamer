//! `.spz` scene-file dispatcher. Both the in-house [`gspz`] (`GSPZ`
//! magic, gzip body) and the Niantic SPZ standard [`ngsp`] (`NGSP`
//! magic, multi-stream ZSTD) live under the same extension; the reader
//! detects which by peeking at the first four bytes.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gsplat_types::Gaussians;

mod gspz;
mod ngsp;

/// Wire format detected from a `.spz` byte stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpzFormat {
    /// In-house format (`b"GSPZ"`, 16 B header, gzip body). Backward
    /// compatible with already-encoded `.spz` files this crate has
    /// written; new encoders should prefer [`SpzFormat::NgspV4`].
    Gspz,
    /// Niantic SPZ v4 (`b"NGSP"`, 32 B header, TOC + 6 ZSTD streams).
    /// Smaller wire size, parallel-decodable, on the Khronos
    /// `KHR_gaussian_splatting` standardisation track.
    NgspV4,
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
}

/// Peek the first four bytes to identify the wire format. Panics if the
/// magic matches neither — same fail-fast contract as the per-format
/// readers.
pub fn detect_format(bytes: &[u8]) -> SpzFormat {
    assert!(
        bytes.len() >= 4,
        ".spz file truncated (got {} bytes)",
        bytes.len()
    );
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    if magic == gspz::MAGIC {
        SpzFormat::Gspz
    } else if magic == ngsp::MAGIC {
        SpzFormat::NgspV4
    } else {
        panic!(".spz magic mismatch: got {magic:?}");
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
    }
}

/// Encode `gaussians` using `format`. The returned bytes are
/// self-describing — [`read_spz_bytes`] will pick the right decoder
/// based on magic.
pub fn encode_spz(gaussians: &Gaussians, format: SpzEncoder) -> Vec<u8> {
    match format {
        SpzEncoder::Gspz => gspz::encode(gaussians),
        SpzEncoder::NgspV4 => ngsp::encode(gaussians),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_spz_file(path: &Path, gaussians: &Gaussians, format: SpzEncoder) {
    use std::io::Write;
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&encode_spz(gaussians, format)).unwrap();
}
