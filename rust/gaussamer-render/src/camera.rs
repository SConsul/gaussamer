use glam::camera::rh::proj::directx::perspective;
use glam::camera::rh::view::look_at_mat4;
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

    /// Distance between the positions that [`Self::from_positions_robust`] looks at.
    pub(crate) const fn robust_sample_step(count: usize) -> usize {
        const SAMPLE: usize = 16384;
        count.div_ceil(SAMPLE)
    }

    /// Robust bbox using the 2nd / 98th percentile per axis on a stratified
    /// sample of positions. Skips far-outlier splats (e.g. background-sky points
    /// in drone captures) that otherwise inflate the diagonal and push the
    /// orbit camera way past the interesting geometry.
    pub fn from_positions_robust(positions: &[Vec3]) -> Self {
        assert!(!positions.is_empty());
        const LOW_Q: f32 = 0.02;
        const HIGH_Q: f32 = 0.98;
        let step = Self::robust_sample_step(positions.len());
        let mut xs: Vec<f32> = positions.iter().step_by(step).map(|p| p.x).collect();
        let mut ys: Vec<f32> = positions.iter().step_by(step).map(|p| p.y).collect();
        let mut zs: Vec<f32> = positions.iter().step_by(step).map(|p| p.z).collect();
        xs.sort_unstable_by(|a, b| a.total_cmp(b));
        ys.sort_unstable_by(|a, b| a.total_cmp(b));
        zs.sort_unstable_by(|a, b| a.total_cmp(b));
        let pct = |v: &[f32], q: f32| {
            let i = ((v.len() - 1) as f32 * q).round() as usize;
            v[i]
        };
        let min = Vec3::new(pct(&xs, LOW_Q), pct(&ys, LOW_Q), pct(&zs, LOW_Q));
        let max = Vec3::new(pct(&xs, HIGH_Q), pct(&ys, HIGH_Q), pct(&zs, HIGH_Q));
        Self { min, max }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn diag(&self) -> f32 {
        (self.max - self.min).length()
    }
}

#[derive(Clone, Copy)]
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
            proj: perspective(fov_y, aspect, near, far),
            view: look_at_mat4(eye, target, up),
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
