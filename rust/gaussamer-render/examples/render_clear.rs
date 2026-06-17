use std::env;
use std::path::PathBuf;

use gaussamer_render::{Color, Renderer};
use image::RgbaImage;

fn main() {
    let out: PathBuf = env::args().nth(1).unwrap().into();
    let (width, height) = (640, 480);

    let renderer = Renderer::new();
    let pixels = renderer.render_clear(
        width,
        height,
        Color {
            r: 0.1,
            g: 0.4,
            b: 0.8,
            a: 1.0,
        },
    );

    let img = RgbaImage::from_raw(width, height, pixels).unwrap();
    img.save(&out).unwrap();
    println!("wrote {}", out.display());
}
