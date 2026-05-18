#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gsplat_types::Gaussians;

pub mod ply;
pub mod splat;
pub mod spz;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene(path: &Path) -> Gaussians {
    match path.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(path),
        Some("splat") => splat::read_splat_file(path),
        Some("spz") => spz::read_spz_file(path),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", path.display()),
    }
}

pub fn read_scene_bytes(name: &str, bytes: &[u8]) -> Gaussians {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("ply") => ply::read_ply_bytes(bytes),
        Some("splat") => splat::read_splat_bytes(bytes),
        Some("spz") => spz::read_spz_bytes(bytes),
        Some(other) => panic!("unsupported scene extension: {other}"),
        None => panic!("scene name has no extension: {name}"),
    }
}
