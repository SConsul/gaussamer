use std::path::PathBuf;

use clap::Parser;
use glam::Vec3;
use gsplat_io::{
    ply, splat,
    spz::{self, SpzEncoder},
};

#[derive(Parser)]
#[command(about = "Convert a .ply / .splat / .spz / .gspz scene to a compact .spz or .gspz")]
struct Cli {
    /// Input scene (.ply, .splat, .spz, or .gspz).
    input: PathBuf,
    /// Output path. Defaults to the input with the extension replaced.
    output: Option<PathBuf>,
    /// Wire format.
    #[arg(long, value_enum, default_value_t = Encoder::Gspz)]
    format: Encoder,
    /// (prog only) Weight tier ordering by projected screen coverage
    /// from the sidecar's initial camera. 0 = pure importance,
    /// 2 = full projected-area model (∝ 1/dist²).
    #[arg(long, default_value_t = 0.0)]
    dist_weight: f32,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Encoder {
    Gspz,
    Ngsp,
    Prog,
}

impl From<Encoder> for SpzEncoder {
    fn from(e: Encoder) -> Self {
        match e {
            Encoder::Gspz => SpzEncoder::Gspz,
            Encoder::Ngsp => SpzEncoder::NgspV4,
            Encoder::Prog => SpzEncoder::NgspProgressive,
        }
    }
}

fn camera_eye_raw(pose: &gsplat_io::ScenePose) -> Option<Vec3> {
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

fn main() {
    let cli = Cli::parse();
    let output = cli.output.unwrap_or_else(|| {
        let ext = match cli.format {
            Encoder::Gspz => "gspz",
            Encoder::Ngsp => "spz",
            Encoder::Prog => "spzp",
        };
        cli.input.with_extension(ext)
    });
    let gaussians = match cli.input.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(&cli.input),
        Some("splat") => splat::read_splat_file(&cli.input),
        Some("spz" | "gspz") => spz::read_spz_file(&cli.input),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", cli.input.display()),
    };
    let bytes = match (cli.format, cli.dist_weight != 0.0) {
        (Encoder::Prog, true) => {
            let pose = gsplat_io::load_pose_sidecar(&cli.input)
                .unwrap_or(gsplat_io::ScenePose::IDENTITY);
            let eye = camera_eye_raw(&pose).unwrap_or_else(|| {
                panic!("--dist-weight requires sidecar with camera_radius")
            });
            eprintln!(
                "view-dependent ordering: camera_eye_raw={eye:?} dist_weight={}",
                cli.dist_weight
            );
            spz::encode_progressive_view_dependent(&gaussians, eye, cli.dist_weight)
        }
        _ => spz::encode_spz(&gaussians, cli.format.into()),
    };
    std::fs::write(&output, &bytes).unwrap();
    eprintln!(
        "wrote {}: {} gaussians, sh_degree {}, {} bytes ({:?})",
        output.display(),
        gaussians.count(),
        gaussians.sh_degree.get(),
        std::fs::metadata(&output).unwrap().len(),
        cli.format,
    );
}
