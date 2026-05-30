#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::env;
    use std::path::PathBuf;

    use gsplat_viewer::IoTimings;

    let scene_path: PathBuf = env::args().nth(1).unwrap().into();
    let (gaussians, pose) = gsplat_io::read_scene_with_pose(&scene_path);
    let init_scale = pose.init_scale.unwrap_or(1.0);
    gsplat_viewer::run_app_with_options(
        gaussians,
        pose.transform.inverse(),
        IoTimings::default(),
        None,
        init_scale,
        None,
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {}
