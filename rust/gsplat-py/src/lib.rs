// pyo3 0.22's proc macros generate unsafe calls without explicit unsafe
// blocks; that trips the 2024-edition `unsafe_op_in_unsafe_fn` lint inside
// the expanded #[pymethods] code. Suppress crate-wide — upstream fix is in
// newer pyo3 releases.
#![allow(unsafe_op_in_unsafe_fn)]

//! Python bindings for the gsplat_rs renderer, exposed as the `gsplat_rs`
//! module. Built with maturin; see `pyproject.toml` for build config and
//! `python/examples/` for usage / a Viser comparison harness.
//!
//! Minimal API:
//!   gsplat_rs.Scene.from_path("data/luigi.ply")   → Scene
//!   scene.count                                   → int
//!   scene.sh_degree                               → int
//!   scene.bbox_min  / scene.bbox_max              → list[float]
//!   scene.render(eye, target, up, fov_y_deg, w, h, foveated_strength=0)
//!                                                  → bytes (RGBA8, length 4*w*h)

use std::sync::Mutex;

use glam::Vec3;
use gsplat_render::{Camera, Renderer, SplatsResources};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Output texture cached per (width, height). Re-allocated on viewport change.
struct CachedTarget {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// All of the wgpu state we don't want to reconstruct per-frame.
/// Holds the renderer (device + pipelines), the per-scene resources
/// (GPU buffers + bind group), and the cached output texture for the
/// most recent viewport size. One Mutex because pyo3 methods take
/// `&self`.
struct Inner {
    renderer: Renderer,
    resources: SplatsResources,
    target: Option<CachedTarget>,
}

#[pyclass]
struct Scene {
    bbox_min: Vec3,
    bbox_max: Vec3,
    splat_count: usize,
    sh_deg: u8,
    inner: Mutex<Inner>,
}

#[pymethods]
impl Scene {
    /// Load a scene from disk, applying `<path>.transform.txt` if present.
    /// Builds the GPU resources (gbuf, sh_rest_buf, sort_buf, bind_group)
    /// once here; subsequent `render()` calls reuse them.
    #[staticmethod]
    fn from_path(path: &str) -> Self {
        let (gaussians, transform) =
            gsplat_io::read_scene_with_transform(std::path::Path::new(path));
        let mut bbox_min = Vec3::splat(f32::INFINITY);
        let mut bbox_max = Vec3::splat(f32::NEG_INFINITY);
        for p in &gaussians.positions {
            bbox_min = bbox_min.min(*p);
            bbox_max = bbox_max.max(*p);
        }
        let splat_count = gaussians.count();
        let sh_deg = gaussians.sh_degree.get();
        let renderer = Renderer::new();
        let mut resources = renderer.build_splats_resources(&gaussians);
        resources.set_sh_rot_inv(transform.inverse());
        Self {
            bbox_min,
            bbox_max,
            splat_count,
            sh_deg,
            inner: Mutex::new(Inner {
                renderer,
                resources,
                target: None,
            }),
        }
    }

    #[getter]
    const fn count(&self) -> usize {
        self.splat_count
    }

    #[getter]
    const fn sh_degree(&self) -> u8 {
        self.sh_deg
    }

    #[getter]
    fn bbox_min(&self) -> [f32; 3] {
        self.bbox_min.into()
    }

    #[getter]
    fn bbox_max(&self) -> [f32; 3] {
        self.bbox_max.into()
    }

    /// Render the scene from a look-at camera. Returns raw RGBA8 bytes,
    /// length `4 * width * height`. Decode with PIL / numpy:
    ///
    /// ```python
    /// import numpy as np
    /// pixels = scene.render([3,2,5], [0,0,0], [0,1,0], 60.0, 1280, 720)
    /// img = np.frombuffer(pixels, dtype=np.uint8).reshape(720, 1280, 4)
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        eye, target, up, fov_y_deg, width, height, foveated_strength = 0.0,
    ))]
    fn render(
        &self,
        py: Python<'_>,
        eye: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        fov_y_deg: f32,
        width: u32,
        height: u32,
        foveated_strength: f32,
    ) -> PyObject {
        let aspect = (width as f32) / (height as f32);
        let diag = (Vec3::from(eye) - Vec3::from(target)).length().max(1e-3);
        let camera = Camera::look_at(
            Vec3::from(eye),
            Vec3::from(target),
            Vec3::from(up),
            fov_y_deg.to_radians(),
            aspect,
            diag * 0.001,
            diag * 1000.0,
        );
        let pixels = py.allow_threads(|| {
            let mut inner = self.inner.lock().unwrap();
            inner.resources.set_foveated_strength(foveated_strength);
            let need_new = match &inner.target {
                Some(t) => t.width != width || t.height != height,
                None => true,
            };
            if need_new {
                let texture = inner.renderer.make_output_texture(width, height);
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                inner.target = Some(CachedTarget {
                    width,
                    height,
                    texture,
                    view,
                });
            }
            // Split borrows: we need `renderer` and `target` simultaneously
            // (one calls into the other). Take them as immutable refs after
            // the mutable mutation above.
            let target = inner.target.as_ref().unwrap();
            inner.renderer.render_splats_to_view(
                &target.view,
                &inner.resources,
                &camera,
                (width, height),
            );
            inner
                .renderer
                .read_back_texture(width, height, &target.texture)
        });
        PyBytes::new_bound(py, &pixels).into()
    }
}

#[pymodule]
fn gsplat_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scene>()?;
    Ok(())
}
