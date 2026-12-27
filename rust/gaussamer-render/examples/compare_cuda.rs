//! Renders a scene with CUDA and wgpu from several views, and reports speed and similarity.
//!
//! `compare_cuda <scene> <output folder> [--cpu]`

use std::path::Path;
use std::time::Instant;

use gaussamer_io::read_scene_with_transform;
use gaussamer_render::{Bbox, Camera, HEADLESS_FORMAT, Renderer, cuda};
use glam::Vec3;
use image::RgbaImage;

const FRAMES: usize = 60;
const SIZE: (u32, u32) = (1920, 1080);
const VIEWS: u32 = 6;

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let squared: f64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    // Alpha is always equal, so only three of four channels count.
    let mean = squared / (a.len() as f64 * 0.75);
    20.0 * 255_f64.log10() - 10.0 * mean.log10()
}

/// Renders with `frame` until warm, then returns its median time in milliseconds.
fn median_ms(frames: usize, mut frame: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..2 * frames)
        .map(|_| {
            let start = Instant::now();
            frame();
            start.elapsed().as_secs_f64() * 1e3
        })
        .skip(frames)
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (scene, transform) = read_scene_with_transform(Path::new(&args[0]));
    let output = Path::new(&args[1]);
    let bbox = Bbox::from_positions_robust(&scene.positions);

    let frames = if args.len() > 2 { 1 } else { FRAMES };
    let mut cuda = match args.get(2).map(String::as_str) {
        #[cfg(feature = "cuda-cpu")]
        Some("--cpu") => cuda::Renderer::on_cpu(),
        Some(other) => panic!("{other}"),
        None => cuda::Renderer::new(),
    };
    println!("{} splats on {}", scene.count(), cuda.device_name());
    let mut cuda_scene = cuda.build_splats_resources(&scene);
    cuda_scene.set_sh_rot_inv(transform.inverse());

    let wgpu = Renderer::new();
    let mut wgpu_scene = wgpu.build_splats_resources(&scene);
    wgpu_scene.set_sh_rot_inv(transform.inverse());
    let texture = wgpu.make_output_texture(SIZE.0, SIZE.1);
    assert_eq!(texture.format(), HEADLESS_FORMAT);
    let view = texture.create_view(&Default::default());

    for index in 0..VIEWS {
        // Alternates between the whole scene and close-ups.
        let distance = bbox.diag() * if index % 2 == 0 { 0.8 } else { 0.25 };
        let angle = index as f32 * std::f32::consts::TAU / VIEWS as f32;
        let camera = Camera::look_at(
            bbox.center() + Vec3::new(angle.cos(), angle.sin(), 0.35) * distance,
            bbox.center(),
            Vec3::Z,
            1.0,
            SIZE.0 as f32 / SIZE.1 as f32,
            bbox.diag() * 0.01,
            bbox.diag() * 100.0,
        );
        // Both leave the frame in CPU memory.
        let cuda_ms = median_ms(frames, || {
            cuda.render(&cuda_scene, &camera, SIZE);
        });
        let cuda_pixels = cuda.render(&cuda_scene, &camera, SIZE).to_vec();
        let mut wgpu_pixels = vec![];
        let wgpu_ms = median_ms(frames, || {
            wgpu.render_splats_to_view(&view, &wgpu_scene, &camera, SIZE);
            wgpu_pixels = wgpu.read_back_texture(SIZE.0, SIZE.1, &texture);
        });

        println!(
            "view {index}: cuda {cuda_ms:.2} ms, wgpu {wgpu_ms:.2} ms, PSNR {:.1} dB",
            psnr(&cuda_pixels, &wgpu_pixels)
        );
        for (name, pixels) in [("cuda", cuda_pixels), ("wgpu", wgpu_pixels)] {
            RgbaImage::from_raw(SIZE.0, SIZE.1, pixels)
                .unwrap()
                .save(output.join(format!("{index}-{name}.png")))
                .unwrap();
        }
    }
}
