#[cfg(not(any(feature = "cuda", feature = "wgpu")))]
compile_error!("enable the `cuda` or `wgpu` feature");

pub use crate::io_timings::IoTimings;
pub use crate::scene_update::{SceneOp, SceneUpdate};
#[cfg(feature = "wgpu")]
pub use crate::webgpu_app::{App, BenchSpec, run_app, run_app_with_io, run_app_with_options};

#[cfg(feature = "cuda")]
pub mod cuda_app;
mod io_timings;
#[cfg(not(target_arch = "wasm32"))]
pub mod listen;
mod orbit;
mod scene_update;
#[cfg(feature = "wgpu")]
mod webgpu_app;
