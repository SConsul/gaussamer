#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::env;
    use std::path::PathBuf;

    use gsplat_viewer::IoTimings;

    let scene_path: PathBuf = env::args().nth(1).unwrap().into();
    let (gaussians, pose) = gsplat_io::read_scene_with_pose(&scene_path);
    gsplat_viewer::run_app_with_options(
        gaussians,
        pose.t_standard_dataset.inverse(),
        IoTimings::default(),
        None,
        pose.camera,
        None,
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {}
