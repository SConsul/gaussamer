#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::{Mat3, Mat4, Quat, Vec3};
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
/// * `camera` — optional explicit initial-view spec (yaw / pitch /
///   roll / radius / target offset). When `Some`, the viewer's
///   `Orbit::from_bbox` uses those values directly instead of the
///   bbox-derived defaults. Authors use this to ship a "good
///   load-time view" of the scene — the radius/target combo that
///   bbox heuristics can't infer (e.g. sutro_tower's surrounding
///   skyline inflates `bbox_diag` so the default `1.5 · diag`
///   radius lands outside the populated splats; an explicit
///   `radius = 251` puts the camera inside the city instead).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePose {
    pub camera: Option<CameraPose>,
    pub transform: Mat4,
}

impl ScenePose {
    pub const IDENTITY: Self = Self {
        camera: None,
        transform: Mat4::IDENTITY,
    };
}

/// Optional initial camera authored in `<scene>.transform.txt`.
/// Every field is independently optional — a sidecar can override
/// only `radius` (typical case) or only `yaw_deg` + `pitch_deg`
/// without committing to a full pose. Missing fields fall back to
/// the viewer's bbox-derived defaults.
///
/// `target_offset` is added to `bbox.center()` so authors don't
/// have to know the absolute world coordinate of the centre — just
/// the offset that frames the subject.
///
/// `target`, when set, overrides `target_offset` with an absolute
/// world position. Use this when the scene transform already places
/// the subject at a known coordinate (e.g. the origin after a
/// translate-to-subject step in the 4×4 matrix).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraPose {
    pub orbit_transform: Option<Mat3>,
    pub pitch_deg: Option<f32>,
    pub radius: Option<f32>,
    pub roll_deg: Option<f32>,
    pub target: Option<Vec3>,
    pub target_offset: Vec3,
    pub yaw_deg: Option<f32>,
}

/// Build a rotation from the canonical Y-up orbit frame to world space.
///
/// Canonical orbit: Y = up (height axis), X = right (sin component),
/// Z = forward (cos component). The returned Mat3 maps those axes to
/// the world-space orbit frame defined by `up`.
pub fn orbit_transform_from_up(up: Vec3) -> Mat3 {
    let up = up.normalize();
    let ref_vec = if up.z.abs() < 0.9 { -Vec3::Z } else { Vec3::X };
    let right = ref_vec.cross(up).normalize();
    let fwd = right.cross(up);
    Mat3::from_cols(right, up, fwd)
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
    vor::record_io(t.elapsed().as_nanos() as u64, file_bytes);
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
        Some("spz" | "gspz" | "spzp") => spz::read_spz_file(path),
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
        Some("spz" | "gspz" | "spzp") => spz::read_spz_bytes(bytes),
        Some(other) => panic!("unsupported scene extension: {other}"),
        None => panic!("scene name has no extension: {name}"),
    };
    vor::record_io(t.elapsed().as_nanos() as u64, bytes.len() as u64);
    g
}

/// Look for `<scene>.transform.txt` next to the scene file. The file
/// holds:
/// * 16 whitespace-separated floats in row-major order (the rigid 4×4
///   applied to positions + rotations), plus
/// * any subset of these `key: value` lines for the optional
///   load-time camera pose:
///     - `camera_orbit_transform: 9 floats` — row-major 3×3 rotation
///       from the canonical Y-up orbit frame to world space.
///     - `camera_target_offset: x y z` — three floats, world-units
///       offset added to `bbox.center()` (default 0 0 0).
///     - `camera_up: x y z` — shorthand for orbit_transform (builds
///       the full rotation via [`orbit_transform_from_up`]).
///     - `camera_yaw_deg: f32`
///     - `camera_pitch_deg: f32`
///     - `camera_roll_deg: f32`
///     - `camera_radius: f32` — distance from target, world units.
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
    // the metadata fields. Order is free.
    let mut nums: Vec<f32> = Vec::new();
    let mut camera = CameraPose::default();
    let mut any_camera = false;
    for line in text.lines() {
        let payload = line.split('#').next().unwrap_or("").trim();
        if payload.is_empty() {
            continue;
        }
        if let Some((k, v)) = payload.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "camera_target" => {
                    let parts: Vec<f32> = val
                        .split_ascii_whitespace()
                        .map(|t| t.parse::<f32>().ok())
                        .collect::<Option<_>>()?;
                    if parts.len() != 3 {
                        return None;
                    }
                    camera.target = Some(Vec3::new(parts[0], parts[1], parts[2]));
                    any_camera = true;
                }
                "camera_target_offset" => {
                    let parts: Vec<f32> = val
                        .split_ascii_whitespace()
                        .map(|t| t.parse::<f32>().ok())
                        .collect::<Option<_>>()?;
                    if parts.len() != 3 {
                        return None;
                    }
                    camera.target_offset = Vec3::new(parts[0], parts[1], parts[2]);
                    any_camera = true;
                }
                "camera_orbit_transform" => {
                    let parts: Vec<f32> = val
                        .split_ascii_whitespace()
                        .map(|t| t.parse::<f32>().ok())
                        .collect::<Option<_>>()?;
                    if parts.len() != 9 {
                        return None;
                    }
                    camera.orbit_transform = Some(Mat3::from_cols_array(&[
                        parts[0], parts[3], parts[6], parts[1], parts[4], parts[7], parts[2],
                        parts[5], parts[8],
                    ]));
                    any_camera = true;
                }
                "camera_up" => {
                    let parts: Vec<f32> = val
                        .split_ascii_whitespace()
                        .map(|t| t.parse::<f32>().ok())
                        .collect::<Option<_>>()?;
                    if parts.len() != 3 {
                        return None;
                    }
                    let up = Vec3::new(parts[0], parts[1], parts[2]);
                    camera.orbit_transform = Some(orbit_transform_from_up(up));
                    any_camera = true;
                }
                "camera_yaw_deg" => {
                    camera.yaw_deg = Some(val.parse::<f32>().ok()?);
                    any_camera = true;
                }
                "camera_pitch_deg" => {
                    camera.pitch_deg = Some(val.parse::<f32>().ok()?);
                    any_camera = true;
                }
                "camera_roll_deg" => {
                    camera.roll_deg = Some(val.parse::<f32>().ok()?);
                    any_camera = true;
                }
                "camera_radius" => {
                    camera.radius = Some(val.parse::<f32>().ok()?);
                    any_camera = true;
                }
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
        camera: any_camera.then_some(camera),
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
        assert_eq!(pose.camera, None);
    }

    #[test]
    fn parses_z_flip() {
        let text = "1 0 0 0  0 1 0 0  0 0 -1 0  0 0 0 1";
        let pose = parse_pose_text(text).unwrap();
        let p = pose.transform.transform_point3(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(p, Vec3::new(1.0, 2.0, -3.0));
    }

    #[test]
    fn parses_camera_radius_only() {
        let text = "camera_radius: 251\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
        let pose = parse_pose_text(text).unwrap();
        let cam = pose.camera.unwrap();
        assert_eq!(cam.radius, Some(251.0));
        assert_eq!(cam.yaw_deg, None);
        assert_eq!(cam.target_offset, Vec3::ZERO);
    }

    #[test]
    fn parses_full_camera_pose() {
        let text = "\
camera_target_offset: 1.5 -2.5 0
camera_yaw_deg: 45
camera_pitch_deg: -10
camera_roll_deg: 0
camera_radius: 100
1 0 0 0
0 1 0 0
0 0 1 0
0 0 0 1
";
        let pose = parse_pose_text(text).unwrap();
        let cam = pose.camera.unwrap();
        assert_eq!(cam.target_offset, Vec3::new(1.5, -2.5, 0.0));
        assert_eq!(cam.yaw_deg, Some(45.0));
        assert_eq!(cam.pitch_deg, Some(-10.0));
        assert_eq!(cam.roll_deg, Some(0.0));
        assert_eq!(cam.radius, Some(100.0));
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
