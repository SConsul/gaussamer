use glam::{Mat4, Vec3};

pub struct Bbox {
    pub max: Vec3,
    pub min: Vec3,
}

impl Bbox {
    pub fn from_positions(positions: &[Vec3]) -> Self {
        assert!(!positions.is_empty());
        let (min, max) = positions.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), p| (min.min(*p), max.max(*p)),
        );
        Self { max, min }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn diag(&self) -> f32 {
        (self.max - self.min).length()
    }
}

pub struct Camera {
    pub eye: Vec3,
    pub proj: Mat4,
    pub view: Mat4,
}

impl Camera {
    pub fn look_at(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            eye,
            proj: Mat4::perspective_rh(fov_y, aspect, near, far),
            view: Mat4::look_at_rh(eye, target, up),
        }
    }

    pub fn fit_to_bbox(bbox: &Bbox, aspect: f32) -> Self {
        let diag = bbox.diag();
        let eye = bbox.center() + Vec3::new(0.0, 0.0, diag * 1.5);
        Self::look_at(
            eye,
            bbox.center(),
            Vec3::Y,
            60_f32.to_radians(),
            aspect,
            diag * 0.01,
            diag * 10.0,
        )
    }

    pub fn view_proj(&self) -> Mat4 {
        self.proj * self.view
    }
}
