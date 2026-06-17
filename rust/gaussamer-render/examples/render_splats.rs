use std::env;
use std::path::PathBuf;
use std::time::Instant;

use gaussamer_io::read_scene;
use gaussamer_render::{Bbox, Camera, Renderer};
use image::RgbaImage;

fn main() {
    let mut args = env::args().skip(1);
    let scene_arg = args.next().unwrap();
    let out_arg = args.next().unwrap();
    let scene_path: PathBuf = scene_arg.into();
    let out_path: PathBuf = out_arg.into();
    let (width, height) = (1024u32, 768u32);

    let t = Instant::now();
    let gaussians = read_scene(&scene_path);
    println!(
        "loaded {:.2}M gaussians in {:.3}s",
        gaussians.count() as f64 / 1e6,
        t.elapsed().as_secs_f64(),
    );

    let bbox = Bbox::from_positions(&gaussians.positions);
    let camera = Camera::fit_to_bbox(&bbox, width as f32 / height as f32);

    let renderer = Renderer::new();
    let t = Instant::now();
    let pixels = renderer.render_splats(&gaussians, glam::Mat4::IDENTITY, &camera, width, height);
    println!("rendered in {:.3}s", t.elapsed().as_secs_f64());

    let img = RgbaImage::from_raw(width, height, pixels).unwrap();
    img.save(&out_path).unwrap();
    println!("wrote {}", out_path.display());
}
