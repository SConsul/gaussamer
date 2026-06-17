use std::path::Path;

use gaussamer_render::Renderer;
use glam::Vec3;
use image::RgbaImage;

use crate::orbit::{OrbitParams, OrbitSetup, project_to_screen};

const ORBIT_SAMPLES: usize = 128;
const RGBA_CYAN: [u8; 4] = [0, 255, 255, 255];
const RGBA_GREEN: [u8; 4] = [0, 255, 0, 255];
const RGBA_RED: [u8; 4] = [255, 60, 60, 255];
const RGBA_YELLOW: [u8; 4] = [255, 255, 0, 255];

pub(crate) fn preview_orbit(
    renderer: &Renderer,
    scene: &Path,
    viewport: (u32, u32),
    out: &Path,
    params: &OrbitParams,
) {
    let setup = OrbitSetup::from_scene(scene, params);
    let (w, h) = viewport;
    let aspect = w as f32 / h as f32;
    let camera = setup.camera_at_yaw(setup.start_yaw, aspect);
    let pixels = renderer.render_splats(&setup.gaussians, setup.scene_transform_inv, &camera, w, h);
    let mut img = RgbaImage::from_raw(w, h, pixels).unwrap();
    let vp = camera.view_proj();

    draw_orbit_circle(&mut img, &setup, vp);
    draw_crosshair(&mut img, vp, setup.target, RGBA_RED, 20);
    draw_up_arrow(&mut img, &setup, vp);
    draw_cardinal_cameras(&mut img, &setup, vp);
    draw_eye_marker(&mut img, vp, camera.eye);

    img.save(out).unwrap();
    eprintln!("preview: {}", out.display());
    let extent = setup.bbox_max - setup.bbox_min;
    eprintln!(
        "  target=({:.2}, {:.2}, {:.2})  radius={:.2}  height={:.2}  fov={:.1}°  diag={:.1}",
        setup.target.x,
        setup.target.y,
        setup.target.z,
        setup.horiz_radius,
        setup.cam_height,
        setup.fov_y.to_degrees(),
        setup.diag,
    );
    eprintln!(
        "  bbox min=({:.1}, {:.1}, {:.1})  max=({:.1}, {:.1}, {:.1})  extent=({:.1}, {:.1}, {:.1})",
        setup.bbox_min.x,
        setup.bbox_min.y,
        setup.bbox_min.z,
        setup.bbox_max.x,
        setup.bbox_max.y,
        setup.bbox_max.z,
        extent.x,
        extent.y,
        extent.z,
    );
}

fn draw_orbit_circle(img: &mut RgbaImage, setup: &OrbitSetup, vp: glam::Mat4) {
    let (w, h) = (img.width(), img.height());
    let mut prev = None;
    for i in 0..=ORBIT_SAMPLES {
        let yaw = i as f32 / ORBIT_SAMPLES as f32 * std::f32::consts::TAU;
        let world = setup.orbit_point(yaw);
        let cur = project_to_screen(vp, world, w, h);
        if let (Some(p0), Some(p1)) = (prev, cur) {
            draw_line(img, p0, p1, RGBA_CYAN);
        }
        prev = cur;
    }
}

fn draw_up_arrow(img: &mut RgbaImage, setup: &OrbitSetup, vp: glam::Mat4) {
    let (w, h) = (img.width(), img.height());
    let up = Vec3::Z;
    let arrow_len = setup.horiz_radius * 0.3;
    let tip = setup.target + up * arrow_len;
    if let (Some(base), Some(end)) = (
        project_to_screen(vp, setup.target, w, h),
        project_to_screen(vp, tip, w, h),
    ) {
        draw_line(img, base, end, RGBA_GREEN);
        draw_crosshair(img, vp, tip, RGBA_GREEN, 4);
    }
}

fn draw_cardinal_cameras(img: &mut RgbaImage, setup: &OrbitSetup, vp: glam::Mat4) {
    let (w, h) = (img.width(), img.height());
    let target_px = project_to_screen(vp, setup.target, w, h);
    for q in [0, 1, 2, 3] {
        let yaw = q as f32 * std::f32::consts::FRAC_PI_2;
        let pos = setup.orbit_point(yaw);
        if let Some(pt) = project_to_screen(vp, pos, w, h) {
            if let Some(tp) = target_px {
                draw_line_thin(img, tp, pt, [0, 255, 255, 100]);
            }
            draw_filled_circle(img, pt, 6, RGBA_YELLOW);
        }
    }
}

fn draw_eye_marker(img: &mut RgbaImage, vp: glam::Mat4, eye: Vec3) {
    let (w, h) = (img.width(), img.height());
    if let Some(pt) = project_to_screen(vp, eye, w, h) {
        draw_filled_circle(img, pt, 8, [255, 128, 0, 255]);
    }
}

fn draw_crosshair(img: &mut RgbaImage, vp: glam::Mat4, pos: Vec3, color: [u8; 4], arm: i32) {
    let (w, h) = (img.width(), img.height());
    if let Some((cx, cy)) = project_to_screen(vp, pos, w, h) {
        draw_line(img, (cx - arm, cy), (cx + arm, cy), color);
        draw_line(img, (cx, cy - arm), (cx, cy + arm), color);
    }
}

fn draw_line(img: &mut RgbaImage, p0: (i32, i32), p1: (i32, i32), color: [u8; 4]) {
    draw_line_thin(img, p0, p1, color);
    for d in [-1, 1] {
        draw_line_thin(img, (p0.0 + d, p0.1), (p1.0 + d, p1.1), color);
        draw_line_thin(img, (p0.0, p0.1 + d), (p1.0, p1.1 + d), color);
    }
}

fn draw_line_thin(img: &mut RgbaImage, p0: (i32, i32), p1: (i32, i32), color: [u8; 4]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (mut x0, mut y0) = p0;
    let (x1, y1) = p1;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
            img.put_pixel(x0 as u32, y0 as u32, image::Rgba(color));
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_filled_circle(img: &mut RgbaImage, center: (i32, i32), radius: i32, color: [u8; 4]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (cx, cy) = center;
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                let (px, py) = (cx + dx, cy + dy);
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, image::Rgba(color));
                }
            }
        }
    }
}
