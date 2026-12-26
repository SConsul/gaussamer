use std::path::PathBuf;

use clap::Parser;
use gaussamer_render::{Bbox, Camera, Renderer};
use glam::Vec3;
use image::RgbaImage;

#[derive(Parser)]
#[command(about = "Render tier-0 of two .pspz files from the sidecar camera and compare PSNR")]
struct Cli {
    /// Importance-only .pspz
    a: PathBuf,
    /// View-dependent .pspz
    b: PathBuf,
    /// Full scene (.ply / .spz / etc) for reference render
    #[arg(long)]
    reference: PathBuf,
    #[arg(long, default_value = "1920x1080")]
    viewport: String,
    /// Output directory for rendered PNGs
    #[arg(long, default_value = "/tmp/tier0_compare")]
    out: PathBuf,
}

fn parse_viewport(s: &str) -> (u32, u32) {
    let (w, h) = s.split_once('x').unwrap();
    (w.parse().unwrap(), h.parse().unwrap())
}

fn camera_from_sidecar(bbox: &Bbox, pose: &gaussamer_io::ScenePose) -> Camera {
    let cam = pose.camera.unwrap_or_default();
    let radius = cam.radius.unwrap_or(bbox.diag() * 1.5);
    let pitch = cam.pitch_deg.unwrap_or(0.0).to_radians();
    let yaw = cam.yaw_deg.unwrap_or(0.0).to_radians();
    let fov_y = cam.fov_y_deg.unwrap_or(60.0).to_radians();
    let target = cam.target.unwrap_or_else(|| bbox.center());
    let eye = target
        + radius
            * Vec3::new(
                pitch.cos() * yaw.cos(),
                pitch.cos() * yaw.sin(),
                pitch.sin(),
            );
    let diag = bbox.diag();
    Camera::look_at(
        eye,
        target,
        Vec3::Z,
        fov_y,
        16.0 / 9.0,
        diag * 0.01,
        diag * 100.0,
    )
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse < 1e-10 {
        return 99.0;
    }
    10.0 * (255.0_f64 * 255.0 / mse).log10()
}

fn main() {
    let cli = Cli::parse();
    let (w, h) = parse_viewport(&cli.viewport);
    std::fs::create_dir_all(&cli.out).unwrap();

    let renderer = Renderer::new();

    // Reference: full scene
    let (ref_g, ref_pose) = gaussamer_io::read_scene_with_pose(&cli.reference);
    let bbox = Bbox::from_positions_robust(&ref_g.positions);
    let camera = camera_from_sidecar(&bbox, &ref_pose);
    let inv = ref_pose.t_standard_dataset.inverse();
    let ref_pixels = renderer.render_splats(&ref_g, inv, &camera, w, h);
    let ref_img = RgbaImage::from_raw(w, h, ref_pixels.clone()).unwrap();
    ref_img.save(cli.out.join("reference.png")).unwrap();
    eprintln!("rendered reference: {} splats", ref_g.count());

    // Decode tier 0 from each .pspz and render
    for (label, path) in [("importance_only", &cli.a), ("view_dependent", &cli.b)] {
        let bytes = std::fs::read(path).unwrap();
        let header = pspz::parse_header(&bytes);
        let t0 = header.tiers[0];
        let mut acc = pspz::ProgAccum::with_capacity(t0.count, header.sh_degree);
        pspz::decode_tier(
            &bytes[t0.file_offset..t0.file_offset + t0.compressed_size],
            &t0,
            header.sh_degree,
            header.flags,
            &mut acc,
        );
        let mut g = acc.into_gaussians(header.sh_degree);
        if ref_pose.t_standard_dataset != glam::Mat4::IDENTITY {
            gaussamer_io::apply_transform(&mut g, &ref_pose.t_standard_dataset);
        }
        let pixels = renderer.render_splats(&g, inv, &camera, w, h);
        let img = RgbaImage::from_raw(w, h, pixels.clone()).unwrap();
        img.save(cli.out.join(format!("{label}.png"))).unwrap();
        let p = psnr(&ref_pixels, &pixels);
        eprintln!(
            "{label}: tier0={} splats ({:.1}%), PSNR vs reference = {p:.2} dB",
            g.count(),
            g.count() as f64 / ref_g.count() as f64 * 100.0,
        );
    }
}
