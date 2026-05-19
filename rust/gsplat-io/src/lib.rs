#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::{Mat4, Quat, Vec3};
use gsplat_types::Gaussians;

pub mod ply;
pub mod splat;
pub mod spz;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene(path: &Path) -> Gaussians {
    read_scene_with_transform(path).0
}

/// Read a scene and report the sidecar transform applied at load time
/// (`Mat4::IDENTITY` if no sidecar / parse failure). Callers that want to
/// rotate `view_dir` back into the pre-transform SH frame (so spherical-
/// harmonic colors stay correct under a non-identity transform) pass the
/// inverse of this matrix to [`gsplat_render::SplatsResources::set_sh_rot_inv`].
#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene_with_transform(path: &Path) -> (Gaussians, Mat4) {
    let mut g = read_scene_raw(path);
    let m = load_transform_sidecar(path).unwrap_or(Mat4::IDENTITY);
    if m != Mat4::IDENTITY {
        apply_transform(&mut g, &m);
    }
    (g, m)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_scene_raw(path: &Path) -> Gaussians {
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

/// Look for `<scene>.transform.txt` next to the scene file. The file holds
/// 16 whitespace-separated floats in row-major order (a column-vector-multiplied
/// 4×4 matrix the way glam/OpenGL expect). Returns `None` if missing.
///
/// Authoring tip: a Z-flip is `[1 0 0 0  0 1 0 0  0 0 -1 0  0 0 0 1]`. A 180°
/// rotation around X is `[1 0 0 0  0 -1 0 0  0 0 -1 0  0 0 0 1]`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_transform_sidecar(scene_path: &Path) -> Option<Mat4> {
    let sidecar = sidecar_path(scene_path);
    let text = std::fs::read_to_string(&sidecar).ok()?;
    parse_transform_text(&text).or_else(|| {
        eprintln!(
            "warning: transform sidecar at {} did not parse as 16 floats; ignoring",
            sidecar.display(),
        );
        None
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn sidecar_path(scene_path: &Path) -> std::path::PathBuf {
    let mut p = scene_path.to_path_buf();
    let stem = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    p.set_file_name(format!("{stem}.transform.txt"));
    p
}

fn parse_transform_text(text: &str) -> Option<Mat4> {
    // Strip `#`-prefixed line comments first, then collect 16 floats.
    let mut nums: Vec<f32> = Vec::new();
    for line in text.lines() {
        let payload = line.split('#').next().unwrap_or("");
        for tok in payload.split_ascii_whitespace() {
            nums.push(tok.parse::<f32>().ok()?);
        }
    }
    if nums.len() != 16 {
        return None;
    }
    // Row-major as authored → glam (column-major) via transpose.
    Some(Mat4::from_cols_array(&[
        nums[0], nums[4], nums[8], nums[12], nums[1], nums[5], nums[9], nums[13], nums[2], nums[6],
        nums[10], nums[14], nums[3], nums[7], nums[11], nums[15],
    ]))
}

/// Apply a 4×4 transform (rotation + translation, no shear/scale) to a
/// parsed scene's positions and per-splat rotations.
///
/// LIMITATION: spherical-harmonic coefficients are NOT rotated. SH ≥ 1 scenes
/// will have correct geometry after this call but mildly-wrong view-dependent
/// colors at oblique angles. The DC term (SH-0) is rotation-invariant, so
/// SH-0 scenes are unaffected. Proper SH rotation via Wigner-D matrices is
/// future work.
pub fn apply_transform(g: &mut Gaussians, transform: &Mat4) {
    let rot3 = glam::Mat3::from_cols(
        transform.x_axis.truncate(),
        transform.y_axis.truncate(),
        transform.z_axis.truncate(),
    );
    let det = rot3.determinant();
    let proper = rot3 * (1.0 / det.signum());
    let rot_quat = Quat::from_mat3(&proper);
    let flip = det < 0.0;
    for p in &mut g.positions {
        *p = transform.transform_point3(*p);
    }
    for q in &mut g.rotation {
        let orig = Quat::from_xyzw(q[1], q[2], q[3], q[0]);
        let mut rotated = rot_quat * orig;
        if flip {
            // Improper rotation (reflection) on the quaternion can't be
            // expressed as a quaternion product; the geometry is correct
            // because positions/orientations are reflected together, but
            // we negate the imaginary part as a heuristic to keep splat
            // ellipsoids upright. Use rotations (det=+1) if you can.
            rotated = Quat::from_xyzw(-rotated.x, -rotated.y, -rotated.z, rotated.w);
        }
        *q = [rotated.w, rotated.x, rotated.y, rotated.z];
    }
    // Suppress unused warning when SH-rotation lands later.
    let _ = Vec3::ZERO;
}

#[cfg(test)]
mod transform_tests {
    use super::*;

    #[test]
    fn parses_identity_with_comments() {
        let text = "# top comment\n1 0 0 0\n0 1 0 0  # mid\n0 0 1 0\n0 0 0 1\n";
        let m = parse_transform_text(text).unwrap();
        assert_eq!(m, Mat4::IDENTITY);
    }

    #[test]
    fn parses_z_flip() {
        let text = "1 0 0 0  0 1 0 0  0 0 -1 0  0 0 0 1";
        let m = parse_transform_text(text).unwrap();
        let p = m.transform_point3(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(p, Vec3::new(1.0, 2.0, -3.0));
    }

    #[test]
    fn rejects_wrong_count() {
        assert!(parse_transform_text("1 0 0 0").is_none());
    }
}
