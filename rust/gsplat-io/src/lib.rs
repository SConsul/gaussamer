#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::{Mat4, Quat, Vec3};
use gsplat_types::Gaussians;
use web_time::Instant;

pub mod ply;
pub mod splat;
pub mod spz;

#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene(path: &Path) -> Gaussians {
    read_scene_with_pose(path).0
}

/// Per-scene starting pose authored alongside the scene file.
///
/// * `transform` — rigid 4×4 applied to positions + rotations at load
///   time. Identity if no sidecar.
/// * `init_scale` — multiplier on the viewer/bench's default orbit
///   radius (`bbox_diag * 1.5`). `1.0` keeps the historical default;
///   `< 1` pulls the camera inward (useful when bbox is dominated by
///   background splats and the foreground subject lives near the
///   center). `None` = sidecar omitted the key; caller picks default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePose {
    pub init_scale: Option<f32>,
    pub transform: Mat4,
}

impl ScenePose {
    pub const IDENTITY: Self = Self {
        init_scale: None,
        transform: Mat4::IDENTITY,
    };
}

/// Back-compat alias for callers that only need the transform matrix —
/// returns a 2-tuple matching the old `read_scene_with_transform`
/// signature.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene_with_transform(path: &Path) -> (Gaussians, Mat4) {
    let (g, pose) = read_scene_with_pose(path);
    (g, pose.transform)
}

/// Read a scene and report the sidecar starting pose. Callers that
/// want to rotate `view_dir` back into the pre-transform SH frame pass
/// `pose.transform.inverse()` to
/// [`gsplat_render::SplatsResources::set_sh_rot_inv`].
#[cfg(not(target_arch = "wasm32"))]
pub fn read_scene_with_pose(path: &Path) -> (Gaussians, ScenePose) {
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let t = Instant::now();
    let mut g = read_scene_raw(path);
    let pose = load_pose_sidecar(path).unwrap_or(ScenePose::IDENTITY);
    if pose.transform != Mat4::IDENTITY {
        apply_transform(&mut g, &pose.transform);
    }
    vantage::record_io(t.elapsed().as_nanos() as u64, file_bytes);
    (g, pose)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_scene_raw(path: &Path) -> Gaussians {
    // `.spz` is Niantic-spec SPZ only; the in-house gzip-bodied format
    // lives under `.gspz`. Both readers are exposed via the same `spz::`
    // dispatcher (it peeks the magic), but routing by extension here
    // catches mismatched files at the call site instead of returning a
    // panic from inside the decoder.
    match path.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(path),
        Some("splat") => splat::read_splat_file(path),
        Some("spz" | "gspz") => spz::read_spz_file(path),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", path.display()),
    }
}

pub fn read_scene_bytes(name: &str, bytes: &[u8]) -> Gaussians {
    let t = Instant::now();
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    let g = match ext.as_deref() {
        Some("ply") => ply::read_ply_bytes(bytes),
        Some("splat") => splat::read_splat_bytes(bytes),
        Some("spz" | "gspz") => spz::read_spz_bytes(bytes),
        Some(other) => panic!("unsupported scene extension: {other}"),
        None => panic!("scene name has no extension: {name}"),
    };
    vantage::record_io(t.elapsed().as_nanos() as u64, bytes.len() as u64);
    g
}

/// Look for `<scene>.transform.txt` next to the scene file. The file
/// holds:
/// * 16 whitespace-separated floats in row-major order (the rigid 4×4
///   applied to positions + rotations), plus
/// * optional `key: value` lines for orbit-pose metadata
///   (`init_scale`, more in the future).
///
/// Returns `None` if the sidecar is missing or the matrix block can't
/// be parsed; the caller falls back to identity + default pose.
///
/// Authoring tip: a Z-flip is `[1 0 0 0  0 1 0 0  0 0 -1 0  0 0 0 1]`.
/// A 180° rotation around X is `[1 0 0 0  0 -1 0 0  0 0 -1 0  0 0 0 1]`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_pose_sidecar(scene_path: &Path) -> Option<ScenePose> {
    let sidecar = sidecar_path(scene_path);
    let text = std::fs::read_to_string(&sidecar).ok()?;
    parse_pose_text(&text).or_else(|| {
        eprintln!(
            "warning: transform sidecar at {} did not parse as 16 floats + keys; ignoring",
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

/// Parse the text contents of a transform sidecar. Exposed for callers
/// that source the text outside the filesystem (e.g. `gsplat-web` fetches
/// it over HTTP); native code uses [`load_pose_sidecar`] instead.
pub fn parse_pose_text(text: &str) -> Option<ScenePose> {
    // Two interleaved formats coexist: bare floats (the 4×4) and
    // `key: value` lines. Lines are line-comment-stripped first; bare
    // floats accumulate into the matrix; `key: value` lines route to
    // the metadata fields. Order is free — `init_scale` may appear
    // before or after the matrix.
    let mut nums: Vec<f32> = Vec::new();
    let mut init_scale: Option<f32> = None;
    for line in text.lines() {
        let payload = line.split('#').next().unwrap_or("").trim();
        if payload.is_empty() {
            continue;
        }
        if let Some((k, v)) = payload.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "init_scale" => init_scale = Some(val.parse::<f32>().ok()?),
                _ => return None,
            }
            continue;
        }
        for tok in payload.split_ascii_whitespace() {
            nums.push(tok.parse::<f32>().ok()?);
        }
    }
    if nums.len() != 16 {
        return None;
    }
    let transform = Mat4::from_cols_array(&[
        nums[0], nums[4], nums[8], nums[12], nums[1], nums[5], nums[9], nums[13], nums[2], nums[6],
        nums[10], nums[14], nums[3], nums[7], nums[11], nums[15],
    ]);
    Some(ScenePose {
        init_scale,
        transform,
    })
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
    use rayon::prelude::*;
    let rot3 = glam::Mat3::from_cols(
        transform.x_axis.truncate(),
        transform.y_axis.truncate(),
        transform.z_axis.truncate(),
    );
    let det = rot3.determinant();
    let proper = rot3 * (1.0 / det.signum());
    let rot_quat = Quat::from_mat3(&proper);
    let flip = det < 0.0;
    // Parallel over the per-splat field arrays — the work is
    // embarrassingly per-element and rayon's chunked dispatch handles
    // 2 M splats in ~7 ms across 8 cores on M3 vs ~70 ms serial.
    // Same code path on wasm thanks to wasm-bindgen-rayon.
    g.positions.par_iter_mut().for_each(|p| {
        *p = transform.transform_point3(*p);
    });
    g.rotation.par_iter_mut().for_each(|q| {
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
    });
    // Suppress unused warning when SH-rotation lands later.
    let _ = Vec3::ZERO;
}

#[cfg(test)]
mod pose_tests {
    use super::*;

    #[test]
    fn parses_identity_with_comments() {
        let text = "# top comment\n1 0 0 0\n0 1 0 0  # mid\n0 0 1 0\n0 0 0 1\n";
        let pose = parse_pose_text(text).unwrap();
        assert_eq!(pose.transform, Mat4::IDENTITY);
        assert_eq!(pose.init_scale, None);
    }

    #[test]
    fn parses_z_flip() {
        let text = "1 0 0 0  0 1 0 0  0 0 -1 0  0 0 0 1";
        let pose = parse_pose_text(text).unwrap();
        let p = pose.transform.transform_point3(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(p, Vec3::new(1.0, 2.0, -3.0));
    }

    #[test]
    fn parses_init_scale_with_matrix() {
        let text = "init_scale: 0.25\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
        let pose = parse_pose_text(text).unwrap();
        assert_eq!(pose.transform, Mat4::IDENTITY);
        assert_eq!(pose.init_scale, Some(0.25));
    }

    #[test]
    fn rejects_wrong_count() {
        assert!(parse_pose_text("1 0 0 0").is_none());
    }

    #[test]
    fn rejects_unknown_key() {
        let text = "weird_key: 1\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
        assert!(parse_pose_text(text).is_none());
    }
}
