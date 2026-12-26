use std::path::PathBuf;

use clap::Parser;
use gaussamer_render::{Bbox, Camera, Renderer};
use glam::Vec3;

#[derive(Parser)]
#[command(about = "Render cumulative tiers of a .pspz and report PSNR at each level")]
struct Cli {
    pspz: PathBuf,
    #[arg(long)]
    reference: PathBuf,
    #[arg(long, default_value = "1920x1080")]
    viewport: String,
    #[arg(long)]
    out: Option<PathBuf>,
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

fn ssim_rgba(a: &[u8], b: &[u8], w: u32, h: u32) -> f64 {
    const WINDOW: usize = 8;
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let lum = |rgba: &[u8], x: usize, y: usize| -> f64 {
        let i = (y * w as usize + x) * 4;
        0.2126 * rgba[i] as f64 + 0.7152 * rgba[i + 1] as f64 + 0.0722 * rgba[i + 2] as f64
    };
    let nx = (w as usize) / WINDOW;
    let ny = (h as usize) / WINDOW;
    let mut sum = 0.0;
    for wy in 0..ny {
        for wx in 0..nx {
            let (mut ma, mut mb) = (0.0, 0.0);
            for dy in 0..WINDOW {
                for dx in 0..WINDOW {
                    ma += lum(a, wx * WINDOW + dx, wy * WINDOW + dy);
                    mb += lum(b, wx * WINDOW + dx, wy * WINDOW + dy);
                }
            }
            let n = (WINDOW * WINDOW) as f64;
            ma /= n;
            mb /= n;
            let (mut va, mut vb, mut cab) = (0.0, 0.0, 0.0);
            for dy in 0..WINDOW {
                for dx in 0..WINDOW {
                    let da = lum(a, wx * WINDOW + dx, wy * WINDOW + dy) - ma;
                    let db = lum(b, wx * WINDOW + dx, wy * WINDOW + dy) - mb;
                    va += da * da;
                    vb += db * db;
                    cab += da * db;
                }
            }
            va /= n - 1.0;
            vb /= n - 1.0;
            cab /= n - 1.0;
            sum += (2.0 * ma * mb + C1) * (2.0 * cab + C2)
                / ((ma * ma + mb * mb + C1) * (va + vb + C2));
        }
    }
    sum / (nx * ny) as f64
}

fn main() {
    let cli = Cli::parse();
    let (w, h) = parse_viewport(&cli.viewport);

    let renderer = Renderer::new();
    let (ref_g, ref_pose) = gaussamer_io::read_scene_with_pose(&cli.reference);
    let bbox = Bbox::from_positions_robust(&ref_g.positions);
    let camera = camera_from_sidecar(&bbox, &ref_pose);
    let inv = ref_pose.t_standard_dataset.inverse();
    let ref_pixels = renderer.render_splats(&ref_g, inv, &camera, w, h);

    if let Some(out) = &cli.out {
        std::fs::create_dir_all(out).unwrap();
        let img = image::RgbaImage::from_raw(w, h, ref_pixels.clone()).unwrap();
        img.save(out.join("reference.png")).unwrap();
    }

    let bytes = std::fs::read(&cli.pspz).unwrap();
    let header = pspz::parse_header(&bytes);
    let mut acc = pspz::ProgAccum::with_capacity(header.num_points, header.sh_degree);

    eprintln!("tier\tcum_splats\tcum_pct\tpsnr_dB\tssim\tcum_bytes");
    let mut cum_bytes = header.tiers[0].file_offset;
    for (i, tier) in header.tiers.iter().enumerate() {
        pspz::decode_tier(
            &bytes[tier.file_offset..tier.file_offset + tier.compressed_size],
            tier,
            header.sh_degree,
            header.flags,
            &mut acc,
        );
        cum_bytes += tier.compressed_size;
        let mut g = acc.snapshot(header.sh_degree);
        if ref_pose.t_standard_dataset != glam::Mat4::IDENTITY {
            gaussamer_io::apply_transform(&mut g, &ref_pose.t_standard_dataset);
        }
        let pixels = renderer.render_splats(&g, inv, &camera, w, h);
        let p = psnr(&ref_pixels, &pixels);
        let s = ssim_rgba(&ref_pixels, &pixels, w, h);
        let pct = g.count() as f64 / header.num_points as f64 * 100.0;
        eprintln!("{i}\t{}\t{pct:.1}\t{p:.2}\t{s:.4}\t{cum_bytes}", g.count());

        if let Some(out) = &cli.out {
            let img = image::RgbaImage::from_raw(w, h, pixels).unwrap();
            img.save(out.join(format!("tier{i}.png"))).unwrap();
        }
    }
}
