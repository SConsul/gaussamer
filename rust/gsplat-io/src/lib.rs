use std::path::Path;

use gsplat_types::Gaussians;

pub mod ply;
pub mod splat;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene(path: &Path) -> Gaussians {
    match path.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(path),
        Some("splat") => splat::read_splat_file(path),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", path.display()),
    }
}
