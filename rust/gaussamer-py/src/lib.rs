#[cfg(not(any(feature = "cuda", feature = "wgpu")))]
compile_error!("enable the `cuda` or `wgpu` feature");

#[cfg(feature = "cuda")]
#[path = "cuda_backend.rs"]
mod backend;
#[cfg(all(feature = "wgpu", not(feature = "cuda")))]
#[path = "wgpu_backend.rs"]
mod backend;
mod viewer;

use std::sync::Mutex;

use backend::Backend;
use gaussamer_render::Camera;
use gaussamer_types::{Gaussians, ShDegree};
use glam::{Mat4, Vec3};
use numpy::ndarray::Array3;
use numpy::{PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

#[pyclass]
struct Scene {
    bbox_max: Vec3,
    bbox_min: Vec3,
    backend: Mutex<Backend>,
    sh_deg: u8,
    splat_count: usize,
}

fn numpy_to_gaussians(
    positions: PyReadonlyArray2<'_, f32>,
    rotations: PyReadonlyArray2<'_, f32>,
    scales: PyReadonlyArray2<'_, f32>,
    sh_dc: PyReadonlyArray2<'_, f32>,
    opacity: PyReadonlyArray1<'_, f32>,
    sh_degree: u8,
    sh_rest: Option<PyReadonlyArray2<'_, f32>>,
) -> Gaussians {
    let n = positions.shape()[0];
    assert_eq!(positions.shape(), [n, 3]);
    assert_eq!(rotations.shape(), [n, 4]);
    assert_eq!(scales.shape(), [n, 3]);
    assert_eq!(sh_dc.shape(), [n, 3]);
    assert_eq!(opacity.shape(), [n]);

    let pos_raw = positions.as_slice().unwrap();
    let positions_vec: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(pos_raw).to_vec();

    let rot_raw = rotations.as_slice().unwrap();
    let rotations_vec: Vec<[f32; 4]> = bytemuck::cast_slice::<f32, [f32; 4]>(rot_raw).to_vec();

    let sc_raw = scales.as_slice().unwrap();
    let scales_vec: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(sc_raw).to_vec();

    let dc_raw = sh_dc.as_slice().unwrap();
    let sh_dc_vec: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(dc_raw).to_vec();

    let opacity_vec = opacity.as_slice().unwrap().to_vec();

    let sh_rest_vec = match sh_rest {
        Some(arr) => arr.as_slice().unwrap().to_vec(),
        None => vec![],
    };

    Gaussians::new(
        opacity_vec,
        positions_vec,
        rotations_vec,
        scales_vec,
        sh_dc_vec,
        ShDegree::new(sh_degree),
        sh_rest_vec,
    )
}

fn compute_bbox(positions: &[Vec3]) -> (Vec3, Vec3) {
    let mut bbox_min = Vec3::splat(f32::INFINITY);
    let mut bbox_max = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        bbox_min = bbox_min.min(*p);
        bbox_max = bbox_max.max(*p);
    }
    (bbox_min, bbox_max)
}

#[pymethods]
impl Scene {
    #[staticmethod]
    fn from_path(path: &str) -> Self {
        let (gaussians, transform) =
            gaussamer_io::read_scene_with_transform(std::path::Path::new(path));
        let (bbox_min, bbox_max) = compute_bbox(&gaussians.positions);
        let splat_count = gaussians.count();
        let sh_deg = gaussians.sh_degree.get();
        let backend = Backend::new(&gaussians, transform.inverse());
        Self {
            bbox_max,
            bbox_min,
            splat_count,
            sh_deg,
            backend: Mutex::new(backend),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (positions, rotations, scales, sh_dc, opacity, sh_degree=0, sh_rest=None))]
    fn from_numpy(
        positions: PyReadonlyArray2<'_, f32>,
        rotations: PyReadonlyArray2<'_, f32>,
        scales: PyReadonlyArray2<'_, f32>,
        sh_dc: PyReadonlyArray2<'_, f32>,
        opacity: PyReadonlyArray1<'_, f32>,
        sh_degree: u8,
        sh_rest: Option<PyReadonlyArray2<'_, f32>>,
    ) -> Self {
        let gaussians = numpy_to_gaussians(
            positions, rotations, scales, sh_dc, opacity, sh_degree, sh_rest,
        );
        let (bbox_min, bbox_max) = compute_bbox(&gaussians.positions);
        let splat_count = gaussians.count();
        let sh_deg = gaussians.sh_degree.get();
        let backend = Backend::new(&gaussians, Mat4::IDENTITY);
        Self {
            bbox_max,
            bbox_min,
            splat_count,
            sh_deg,
            backend: Mutex::new(backend),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (positions, rotations, scales, sh_dc, opacity, sh_degree=0, sh_rest=None))]
    fn update(
        &mut self,
        positions: PyReadonlyArray2<'_, f32>,
        rotations: PyReadonlyArray2<'_, f32>,
        scales: PyReadonlyArray2<'_, f32>,
        sh_dc: PyReadonlyArray2<'_, f32>,
        opacity: PyReadonlyArray1<'_, f32>,
        sh_degree: u8,
        sh_rest: Option<PyReadonlyArray2<'_, f32>>,
    ) {
        let gaussians = numpy_to_gaussians(
            positions, rotations, scales, sh_dc, opacity, sh_degree, sh_rest,
        );
        let (bbox_min, bbox_max) = compute_bbox(&gaussians.positions);
        self.bbox_min = bbox_min;
        self.bbox_max = bbox_max;
        self.splat_count = gaussians.count();
        self.sh_deg = gaussians.sh_degree.get();
        self.backend.lock().unwrap().update(&gaussians);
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

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        eye, target, up, fov_y_deg, width, height, foveated_strength = 0.0,
    ))]
    fn render<'py>(
        &self,
        py: Python<'py>,
        eye: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        fov_y_deg: f32,
        width: u32,
        height: u32,
        foveated_strength: f32,
    ) -> Bound<'py, PyArray3<u8>> {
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
        let pixels = py.detach(|| {
            self.backend
                .lock()
                .unwrap()
                .render(&camera, (width, height), foveated_strength)
        });
        let arr = Array3::from_shape_vec((height as usize, width as usize, 4), pixels).unwrap();
        PyArray3::from_owned_array(py, arr)
    }
}

#[pymodule]
fn gaussamer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scene>()?;
    m.add_class::<viewer::Viewer>()?;
    Ok(())
}
