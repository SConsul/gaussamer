#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::env;
    use std::path::PathBuf;

    let args: Vec<String> = env::args().collect();
    let listen_idx = args.iter().position(|a| a == "--listen");
    let listen_addr = listen_idx.map(|i| args[i + 1].clone());

    let scene_args: Vec<&str> = args[1..]
        .iter()
        .enumerate()
        .filter(|&(i, _)| {
            let abs = i + 1;
            listen_idx.is_none_or(|li| abs != li && abs != li + 1)
        })
        .map(|(_, s)| s.as_str())
        .collect();

    let (gaussians, sh_rot_inv, camera) = if let Some(path_str) = scene_args.first() {
        let scene_path: PathBuf = (*path_str).into();
        let (g, pose) = gaussamer_io::read_scene_with_pose(&scene_path);
        (g, pose.t_standard_dataset.inverse(), pose.camera)
    } else {
        assert!(
            listen_addr.is_some(),
            "usage: gaussamer <scene> [--listen <addr>]"
        );
        // Two splats, because the camera distance scales with the scene's extent.
        let empty = gaussamer_types::Gaussians::new(
            vec![0.0; 2],
            vec![glam::Vec3::NEG_ONE, glam::Vec3::ONE],
            vec![[1.0, 0.0, 0.0, 0.0]; 2],
            vec![glam::Vec3::splat(0.001); 2],
            vec![glam::Vec3::ZERO; 2],
            gaussamer_types::ShDegree::new(0),
            vec![],
        );
        (empty, glam::Mat4::IDENTITY, None)
    };

    let scene_update = gaussamer_viewer::SceneUpdate::new();
    if let Some(addr) = listen_addr {
        gaussamer_viewer::listen::spawn_listener(&addr, scene_update.clone());
    }

    #[cfg(feature = "cuda")]
    gaussamer_viewer::cuda_app::run(
        gaussamer_render::cuda::Renderer::new(),
        &gaussians,
        sh_rot_inv,
        camera,
        scene_update,
    );
    #[cfg(not(feature = "cuda"))]
    gaussamer_viewer::run_app_with_options(
        gaussians,
        sh_rot_inv,
        gaussamer_viewer::IoTimings::default(),
        None,
        camera,
        Some(scene_update),
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {}
