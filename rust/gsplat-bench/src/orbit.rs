use std::path::Path;

use glam::{Mat4, Vec3, Vec4};
use gsplat_io::read_scene_with_pose;
use gsplat_render::{Bbox, Camera};
use gsplat_types::Gaussians;

pub(crate) struct OrbitSetup {
    pub(crate) bbox_max: Vec3,
    pub(crate) bbox_min: Vec3,
    pub(crate) cam_height: f32,
    pub(crate) diag: f32,
    pub(crate) fov_y: f32,
    pub(crate) gaussians: Gaussians,
    pub(crate) horiz_radius: f32,
    pub(crate) scene_transform_inv: Mat4,
    pub(crate) start_yaw: f32,
    pub(crate) target: Vec3,
}

pub(crate) struct OrbitParams {
    pub(crate) fov_y_deg: f32,
    pub(crate) height: Option<f32>,
    pub(crate) orbit_radius: Option<f32>,
    pub(crate) pitch_deg: f32,
    pub(crate) radius_scale_mult: f32,
}

impl OrbitSetup {
    pub(crate) fn from_scene(scene: &Path, params: &OrbitParams) -> Self {
        let OrbitParams {
            fov_y_deg,
            height,
            orbit_radius,
            pitch_deg,
            radius_scale_mult,
        } = *params;

        let (gaussians, pose) = read_scene_with_pose(scene);
        let bbox = Bbox::from_positions_robust(&gaussians.positions);
        let diag = bbox.diag();

        let target = pose
            .camera
            .and_then(|c| c.target)
            .unwrap_or_else(|| bbox.center());

        let sidecar_radius = pose.camera.and_then(|c| c.radius);
        let r = match sidecar_radius {
            Some(r) => r,
            None => diag * 1.5 * radius_scale_mult,
        };
        let pitch = pose
            .camera
            .and_then(|c| c.pitch_deg)
            .unwrap_or(pitch_deg);
        let (horiz_radius, cam_height) = match (orbit_radius, height) {
            (Some(r), Some(h)) => (r, h),
            _ => {
                let elev = pitch.to_radians();
                (r * elev.cos(), r * elev.sin())
            }
        };

        let fov_y = pose
            .camera
            .and_then(|c| c.fov_y_deg)
            .unwrap_or(fov_y_deg)
            .to_radians();

        let start_yaw = pose
            .camera
            .and_then(|c| c.yaw_deg)
            .unwrap_or(0.0)
            .to_radians();

        Self {
            bbox_max: bbox.max,
            bbox_min: bbox.min,
            cam_height,
            diag,
            fov_y,
            gaussians,
            horiz_radius,
            scene_transform_inv: pose.t_standard_dataset.inverse(),
            start_yaw,
            target,
        }
    }

    /// Camera at a given yaw angle. Z-up: orbits in XY, Z is height.
    pub(crate) fn camera_at_yaw(&self, yaw: f32, aspect: f32) -> Camera {
        let eye = self.target
            + Vec3::new(
                self.horiz_radius * yaw.cos(),
                self.horiz_radius * yaw.sin(),
                self.cam_height,
            );
        let (near, far) = (self.diag * 0.01, self.diag * 100.0);
        Camera::look_at(eye, self.target, Vec3::Z, self.fov_y, aspect, near, far)
    }

    pub(crate) fn orbit_point(&self, yaw: f32) -> Vec3 {
        self.target
            + Vec3::new(
                self.horiz_radius * yaw.cos(),
                self.horiz_radius * yaw.sin(),
                self.cam_height,
            )
    }
}

pub(crate) fn project_to_screen(
    view_proj: Mat4,
    world_pos: Vec3,
    width: u32,
    height: u32,
) -> Option<(i32, i32)> {
    let clip = view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 0.0 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    let sx = ((ndc_x + 1.0) * 0.5 * width as f32) as i32;
    let sy = ((1.0 - ndc_y) * 0.5 * height as f32) as i32;
    Some((sx, sy))
}
