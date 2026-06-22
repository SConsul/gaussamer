use std::path::PathBuf;

use clap::Parser;
use gaussamer_io::{
    ply, splat,
    spz::{self, Ordering, SpatialMode, ViewCamera},
};
use glam::Vec3;

#[derive(Parser)]
#[command(about = "Convert a .ply / .splat / .spz scene to gaussamer progressive format (.spzp)")]
struct Cli {
    /// Input scene (.ply, .splat, .spz, .spzp, or .spzps).
    input: PathBuf,
    /// Output path. Defaults to the input with `.spzp` extension.
    output: Option<PathBuf>,
    /// Weight tier ordering by projected screen coverage
    /// from the sidecar's initial camera. 0 = pure importance,
    /// 2 = full projected-area model (proportional to 1/dist squared).
    #[arg(long, default_value_t = 0.0)]
    dist_weight: f32,
    /// Frustum cone spatial weight. In-cone splats get
    /// `base + weight - 2*ln(dist)`, out-of-cone keep `base`.
    #[arg(long, default_value_t = 0.0)]
    spatial_weight: f32,
    /// Smooth projected-contribution spatial weight.
    /// Front splats: `base + weight*cos(angle) - 2*ln(dist)`.
    /// Behind splats: `base - weight`.
    #[arg(long, default_value_t = 0.0)]
    projected_weight: f32,
    /// Fraction of splats that get spatial ordering;
    /// the rest use pure importance. Used with --spatial-weight
    /// to create Hybrid mode. E.g., 0.0625 = spatial for tier 0.
    #[arg(long, default_value_t = 1.0)]
    spatial_budget: f32,
    /// Comma-separated cumulative tier fractions.
    /// Default: "0.01,0.03,0.0625,0.125,0.25,0.5,1.0"
    #[arg(long)]
    tier_fracs: Option<String>,
}

fn camera_eye_raw(pose: &gaussamer_io::ScenePose) -> Option<Vec3> {
    let cam = pose.camera?;
    let radius = cam.radius?;
    let pitch = cam.pitch_deg.unwrap_or(0.0).to_radians();
    let yaw = cam.yaw_deg.unwrap_or(0.0).to_radians();
    let target = cam.target.unwrap_or(Vec3::ZERO);
    let eye_tf = target
        + radius
            * Vec3::new(
                pitch.cos() * yaw.cos(),
                pitch.cos() * yaw.sin(),
                pitch.sin(),
            );
    let inv = pose.t_standard_dataset.inverse();
    Some(inv.transform_point3(eye_tf))
}

fn view_camera_raw(pose: &gaussamer_io::ScenePose) -> ViewCamera {
    let cam = pose.camera.unwrap();
    let radius = cam.radius.unwrap();
    let pitch = cam.pitch_deg.unwrap_or(0.0).to_radians();
    let yaw = cam.yaw_deg.unwrap_or(0.0).to_radians();
    let fov_y = cam.fov_y_deg.unwrap_or(60.0).to_radians();
    let target = cam.target.unwrap_or(Vec3::ZERO);
    let eye_tf = target
        + radius
            * Vec3::new(
                pitch.cos() * yaw.cos(),
                pitch.cos() * yaw.sin(),
                pitch.sin(),
            );
    let inv = pose.t_standard_dataset.inverse();
    let eye = inv.transform_point3(eye_tf);
    let target_raw = inv.transform_point3(target);
    let forward = (target_raw - eye).normalize();
    let half_v = fov_y / 2.0;
    let aspect = 16.0_f32 / 9.0;
    let half_diag = (half_v.tan().powi(2) + (half_v.tan() * aspect).powi(2))
        .sqrt()
        .atan();
    ViewCamera {
        eye,
        forward,
        cos_half_fov: half_diag.cos(),
    }
}

fn parse_tier_fracs(s: &str) -> Vec<f32> {
    s.split(',')
        .map(|t| t.trim().parse::<f32>().unwrap())
        .collect()
}

fn main() {
    let cli = Cli::parse();
    let gaussians = match cli.input.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(&cli.input),
        Some("splat") => splat::read_splat_file(&cli.input),
        Some("spz" | "spzp" | "spzps") => spz::read_spz_file(&cli.input),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", cli.input.display()),
    };
    let tier_fracs = cli.tier_fracs.as_deref().map(parse_tier_fracs);
    let tier_fracs_ref = tier_fracs.as_deref().unwrap_or(spz::DEFAULT_TIER_FRACS);
    let has_spatial = cli.spatial_weight != 0.0 || cli.projected_weight != 0.0;
    let pose =
        gaussamer_io::load_pose_sidecar(&cli.input).unwrap_or(gaussamer_io::ScenePose::IDENTITY);

    let (ordering, spatial) = if has_spatial {
        let camera = view_camera_raw(&pose);
        let mode = if cli.projected_weight != 0.0 {
            SpatialMode::Projected {
                weight: cli.projected_weight,
            }
        } else if cli.spatial_budget < 1.0 {
            SpatialMode::Hybrid {
                weight: cli.spatial_weight,
                budget: cli.spatial_budget,
            }
        } else {
            SpatialMode::Cone {
                weight: cli.spatial_weight,
            }
        };
        eprintln!(
            "spatial ordering: eye={:?} forward={:?} cos_half_fov={:.3} mode={mode:?}",
            camera.eye, camera.forward, camera.cos_half_fov,
        );
        (Ordering::Spatial { camera, mode }, true)
    } else if cli.dist_weight != 0.0 {
        let eye = camera_eye_raw(&pose)
            .unwrap_or_else(|| panic!("--dist-weight requires sidecar with camera_radius"));
        eprintln!(
            "view-dependent ordering: camera_eye_raw={eye:?} dist_weight={}",
            cli.dist_weight
        );
        (
            Ordering::ViewDependent {
                camera_eye: eye,
                dist_weight: cli.dist_weight,
            },
            false,
        )
    } else {
        match pose.camera.and_then(|c| c.radius) {
            Some(_) => {
                let camera = view_camera_raw(&pose);
                let mode = SpatialMode::Cone { weight: 15.0 };
                eprintln!(
                    "auto spatial ordering: eye={:?} forward={:?} cos_half_fov={:.3}",
                    camera.eye, camera.forward, camera.cos_half_fov,
                );
                (Ordering::Spatial { camera, mode }, true)
            }
            None => {
                eprintln!("no sidecar camera, using importance ordering");
                (Ordering::Importance, false)
            }
        }
    };
    eprintln!("tier_fracs={tier_fracs_ref:?}");

    let bytes = spz::encode(&gaussians, tier_fracs_ref, &ordering);
    let output = cli.output.unwrap_or_else(|| {
        let ext = if spatial { "spzps" } else { "spzp" };
        cli.input.with_extension(ext)
    });
    std::fs::write(&output, &bytes).unwrap();
    eprintln!(
        "wrote {}: {} gaussians, sh_degree {}, {} bytes",
        output.display(),
        gaussians.count(),
        gaussians.sh_degree.get(),
        std::fs::metadata(&output).unwrap().len(),
    );
}
