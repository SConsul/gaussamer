#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::env;
    use std::path::PathBuf;

    let scene_path: PathBuf = env::args().nth(1).unwrap().into();
    let (gaussians, transform) = gsplat_io::read_scene_with_transform(&scene_path);
    gsplat_viewer::run_app(gaussians, transform.inverse());
}

#[cfg(target_arch = "wasm32")]
fn main() {}
