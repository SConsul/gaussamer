use super::Orbit;
use gaussamer_render::Bbox;
use glam::{Vec2, Vec3};

const LANDSCAPE: Vec2 = Vec2::new(1920.0, 1080.0);
const PORTRAIT: Vec2 = Vec2::new(1170.0, 2532.0);

const fn tilted_orbit() -> Orbit {
    Orbit {
        far: 1000.0,
        fov_y: 1.0,
        near: 0.01,
        pitch: 0.4,
        radius: 5.0,
        roll: 0.3,
        target: Vec3::new(1.0, 2.0, 3.0),
        yaw: 0.7,
    }
}

fn project(orbit: &Orbit, point: Vec3, viewport: Vec2) -> Vec2 {
    let ndc = orbit
        .camera(viewport.x / viewport.y)
        .view_proj()
        .project_point3(point);
    Vec2::new(ndc.x + 1.0, 1.0 - ndc.y) * 0.5 * viewport
}

fn assert_pinched_point_follows(from: Vec2, to: Vec2, zoom: f32, viewport: Vec2) {
    let mut orbit = tilted_orbit();
    let (_, right, up) = orbit.local_basis();
    let on_target_plane = |x: f32, y: f32| orbit.target + right * x + up * y;
    let origin = project(&orbit, orbit.target, viewport);
    let px_per_world = project(&orbit, on_target_plane(1.0, 0.0), viewport).x - origin.x;
    let offset = (from - origin) / px_per_world;
    let point = on_target_plane(offset.x, -offset.y);
    assert!(project(&orbit, point, viewport).distance(from) < 0.1);

    orbit.pinch(from, to, zoom, viewport);

    let landed = project(&orbit, point, viewport);
    assert!(landed.distance(to) < 0.1, "{landed} {to}");
    assert!((orbit.radius - 5.0 / zoom).abs() < 1e-5);
}

#[test]
fn pinched_point_stays_between_the_fingers() {
    let from = Vec2::new(900.0, 400.0);
    for viewport in [LANDSCAPE, PORTRAIT] {
        for zoom in [0.5, 1.0, 2.0] {
            assert_pinched_point_follows(from, from, zoom, viewport);
            assert_pinched_point_follows(from, Vec2::new(300.0, 800.0), zoom, viewport);
        }
    }
}

#[test]
fn splats_close_to_a_camera_inside_the_scene_are_visible() {
    let bbox = Bbox {
        max: Vec3::splat(50.0),
        min: Vec3::splat(-50.0),
    };
    let orbit = Orbit::from_bbox(&bbox, None);
    let camera = orbit.camera(1.0);
    let forward = (orbit.target - camera.eye).normalize();
    let splat = camera.eye + forward * bbox.diag() * 0.002;
    assert!(camera.view_proj().project_point3(splat).z > 0.0);
}
