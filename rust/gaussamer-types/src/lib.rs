#![doc = include_str!("../README.md")]

use std::future::Future;

use glam::Vec3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShDegree(u8);

impl ShDegree {
    pub const fn new(degree: u8) -> Self {
        assert!(degree <= 3);
        Self(degree)
    }

    pub const fn get(self) -> u8 {
        self.0
    }

    pub const fn rest_floats_per_gaussian(self) -> usize {
        ((self.0 as usize + 1).pow(2) - 1) * 3
    }
}

pub struct Gaussians {
    pub opacity: Vec<f32>,
    pub positions: Vec<Vec3>,
    pub rotation: Vec<[f32; 4]>,
    pub scale: Vec<Vec3>,
    pub sh_dc: Vec<Vec3>,
    pub sh_degree: ShDegree,
    pub sh_rest: Vec<f32>,
}

impl Gaussians {
    pub fn new(
        opacity: Vec<f32>,
        positions: Vec<Vec3>,
        rotation: Vec<[f32; 4]>,
        scale: Vec<Vec3>,
        sh_dc: Vec<Vec3>,
        sh_degree: ShDegree,
        sh_rest: Vec<f32>,
    ) -> Self {
        let count = positions.len();
        assert_eq!(opacity.len(), count);
        assert_eq!(rotation.len(), count);
        assert_eq!(scale.len(), count);
        assert_eq!(sh_dc.len(), count);
        assert_eq!(sh_rest.len(), count * sh_degree.rest_floats_per_gaussian());
        Self {
            opacity,
            positions,
            rotation,
            scale,
            sh_dc,
            sh_degree,
            sh_rest,
        }
    }

    pub const fn count(&self) -> usize {
        self.positions.len()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn spawn<F: Future<Output = ()> + Send + 'static>(fut: F) {
    drop(tokio::spawn(fut));
}

#[cfg(target_arch = "wasm32")]
pub fn spawn<F: Future<Output = ()> + 'static>(fut: F) {
    wasm_bindgen_futures::spawn_local(fut);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_rest_floats_match_inria_layout() {
        assert_eq!(ShDegree::new(0).rest_floats_per_gaussian(), 0);
        assert_eq!(ShDegree::new(1).rest_floats_per_gaussian(), 9);
        assert_eq!(ShDegree::new(2).rest_floats_per_gaussian(), 24);
        assert_eq!(ShDegree::new(3).rest_floats_per_gaussian(), 45);
    }
}
