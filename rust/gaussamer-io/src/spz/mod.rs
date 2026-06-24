//! Gaussamer scene-file codec.
//!
//! Reads two wire formats:
//! * NGSP v4 (`b"NGSP"`) — Niantic SPZ v4, external format for `.spz`
//!   files. Also streamed via [`StreamingDecoder`].
//! * NGPR (`b"NGPR"`) — gaussamer progressive format, the single
//!   encoding target.
//!
//! The reader peeks the first four bytes regardless of extension.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gaussamer_types::Gaussians;

mod ngsp;
mod ngsp_stream;
mod pq;

pub use ngsp::{
    PROG_FLAG_PQ, PROG_FLAG_SHUFFLE, PROG_FLAG_SPATIAL, ProgAccum, ProgHeader, ProgTier,
    decode_tier, decode_tier_into, parse_progressive_header,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ngsp::{SpatialMode, ViewCamera};
pub use ngsp_stream::{
    DecodeEvent, FieldMask, PartialGaussians, StreamingDecoder, decode_rotations_stream,
    decode_sh_rest,
};

pub const DEFAULT_TIER_FRACS: &[f32] = &[0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 1.0];

#[cfg(not(target_arch = "wasm32"))]
pub enum Ordering {
    Importance,
    Spatial {
        camera: ViewCamera,
        mode: SpatialMode,
    },
    ViewDependent {
        camera_eye: glam::Vec3,
        dist_weight: f32,
    },
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_spz_file(path: &Path) -> Gaussians {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_spz_bytes(&mmap)
}

pub fn read_spz_bytes(bytes: &[u8]) -> Gaussians {
    assert!(
        bytes.len() >= 4,
        "spz file truncated (got {} bytes)",
        bytes.len()
    );
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    if magic == ngsp::MAGIC {
        ngsp::read_bytes(bytes)
    } else if magic == ngsp::PROG_MAGIC {
        ngsp::read_progressive(bytes)
    } else {
        panic!("unsupported spz magic: {magic:?}");
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn encode(gaussians: &Gaussians, tier_fracs: &[f32], ordering: &Ordering) -> Vec<u8> {
    match ordering {
        Ordering::Importance => ngsp::encode_progressive(gaussians, None, 0.0, tier_fracs),
        Ordering::Spatial { camera, mode } => {
            ngsp::encode_progressive_spatial(gaussians, camera, mode, tier_fracs)
        }
        Ordering::ViewDependent {
            camera_eye,
            dist_weight,
        } => ngsp::encode_progressive(gaussians, Some(*camera_eye), *dist_weight, tier_fracs),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_file(path: &Path, gaussians: &Gaussians, tier_fracs: &[f32], ordering: &Ordering) {
    use std::io::Write;
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&encode(gaussians, tier_fracs, ordering))
        .unwrap();
}
