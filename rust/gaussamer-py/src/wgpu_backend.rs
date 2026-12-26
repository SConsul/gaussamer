use gaussamer_render::{Camera, Renderer, SplatsResources};
use gaussamer_types::Gaussians;
use glam::Mat4;

pub(crate) struct Backend {
    renderer: Renderer,
    resources: SplatsResources,
    target: Option<Target>,
}

struct Target {
    size: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Backend {
    pub(crate) fn new(gaussians: &Gaussians, sh_rot_inv: Mat4) -> Self {
        let renderer = Renderer::new();
        let mut resources = renderer.build_splats_resources(gaussians);
        resources.set_sh_rot_inv(sh_rot_inv);
        Self {
            renderer,
            resources,
            target: None,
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
        if self
            .target
            .as_ref()
            .is_none_or(|target| target.size != size)
        {
            let texture = self.renderer.make_output_texture(size.0, size.1);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.target = Some(Target {
                size,
                texture,
                view,
            });
        }
        let Target {
            size: _,
            texture,
            view,
        } = self.target.as_ref().unwrap();
        self.renderer
            .render_splats_to_view(view, &self.resources, camera, size);
        self.renderer.read_back_texture(size.0, size.1, texture)
    }
}
