#![doc = include_str!("../README.md")]

#[cfg(not(any(feature = "cuda", feature = "wgpu")))]
compile_error!("enable the `cuda` or `wgpu` feature");

pub use crate::camera::{Bbox, Camera};
#[cfg(feature = "wgpu")]
pub use crate::webgpu::*;

mod camera;
#[cfg(feature = "cuda")]
pub mod cuda;
mod packing;
#[cfg(feature = "wgpu")]
mod webgpu;
