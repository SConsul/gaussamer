use gaussamer_render::Camera;
use gaussamer_render::cuda::{Renderer, SplatsResources};
use gaussamer_types::Gaussians;
use glam::Mat4;

pub(crate) struct Backend {
    renderer: Renderer,
    resources: SplatsResources,
}

impl Backend {
    pub(crate) fn new(gaussians: &Gaussians, sh_rot_inv: Mat4) -> Self {
        let renderer = Renderer::new();
        let mut resources = renderer.build_splats_resources(gaussians);
        resources.set_sh_rot_inv(sh_rot_inv);
        Self {
            renderer,
            resources,
        }
    }

    pub(crate) fn update(&mut self, gaussians: &Gaussians) {
        self.resources = self.renderer.build_splats_resources(gaussians);
    }

    /// Renders to row-major RGBA8 pixels.
    pub(crate) fn render(
        &mut self,
        camera: &Camera,
        size: (u32, u32),
        foveated_strength: f32,
    ) -> Vec<u8> {
        self.resources.set_foveated_strength(foveated_strength);
        self.renderer.render(&self.resources, camera, size).to_vec()
    }
}
