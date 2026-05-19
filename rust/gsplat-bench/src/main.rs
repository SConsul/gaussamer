use std::path::{Path, PathBuf};

use clap::Parser;
use glam::Vec3;
use gsplat_io::read_scene;
use gsplat_render::{Bbox, Camera, Renderer};
use image::RgbaImage;
use web_time::Instant;

#[derive(Parser)]
#[command(about = "Headless gsplat render benchmark — frame_ms percentiles + PSNR gate")]
struct Cli {
    /// Scene paths. Empty = the standard corpus under data/.
    scenes: Vec<PathBuf>,

    /// Warm-up frames per scene (not timed).
    #[arg(long, default_value_t = 30)]
    warmup: usize,

    /// Timed frames per scene.
    #[arg(long, default_value_t = 200)]
    frames: usize,

    /// Viewport WIDTHxHEIGHT.
    #[arg(long, default_value = "1280x720")]
    viewport: String,

    /// Render the golden frame for each scene and write to <dir>/<basename>.png.
    /// Skips timing.
    #[arg(long)]
    lock_goldens: Option<PathBuf>,

    /// Directory holding golden PNGs to compare against; PSNR is reported per
    /// scene. Defaults to scratch/goldens/ at the repo root.
    #[arg(long)]
    goldens: Option<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    let scenes = if cli.scenes.is_empty() {
        let data = repo_root().join("data");
        vec![
            data.join("luigi.ply"),
            data.join("train_30k.ply"),
            data.join("garden.splat"),
        ]
    } else {
        cli.scenes.clone()
    };
    let (vw, vh) = parse_viewport(&cli.viewport);
    let goldens = cli
        .goldens
        .clone()
        .unwrap_or_else(|| repo_root().join("scratch").join("goldens"));

    let renderer = Renderer::new();

    if let Some(out_dir) = cli.lock_goldens.as_ref() {
        std::fs::create_dir_all(out_dir).unwrap();
        for scene in &scenes {
            lock_golden(&renderer, scene, (vw, vh), out_dir);
        }
        return;
    }

    let mut all_p50: Vec<f64> = Vec::new();
    let mut overall = "ok";
    for scene in &scenes {
        match bench_scene(&renderer, scene, (vw, vh), cli.warmup, cli.frames, &goldens) {
            Some(r) => {
                print_scene(&r);
                if r.status == "regress" && overall == "ok" {
                    overall = "regress";
                }
                if let Some(p) = r.frame_ms_p50 {
                    all_p50.push(p);
                }
            }
            None => {
                overall = "crash";
            }
        }
    }
    let geomean = if all_p50.is_empty() {
        0.0
    } else {
        all_p50.iter().map(|x| x.ln()).sum::<f64>() / all_p50.len() as f64
    };
    let geomean = if all_p50.is_empty() {
        0.0
    } else {
        geomean.exp()
    };

    println!("===");
    println!("geomean_frame_ms_p50: {:.2}", geomean);
    println!("status_overall:       {overall}");
    if overall == "crash" {
        std::process::exit(1);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn parse_viewport(s: &str) -> (u32, u32) {
    let (w, h) = s.split_once('x').unwrap();
    (w.parse().unwrap(), h.parse().unwrap())
}

struct SceneResult {
    build_resources_ms: f64,
    encode_ms_p50: f64,
    file_bytes: u64,
    frame_ms_mean: f64,
    frame_ms_p50: Option<f64>,
    frame_ms_p95: f64,
    frame_ms_p99: f64,
    gaussians: usize,
    load_resident_mb: f64,
    load_total_ms: f64,
    name: String,
    psnr: Option<f64>,
    read_scene_ms: f64,
    sh_degree: u8,
    sort_ms_p50: f64,
    status: String,
    submit_ms_p50: f64,
    viewport: (u32, u32),
    warmup: usize,
    timed: usize,
}

fn bench_scene(
    renderer: &Renderer,
    scene: &Path,
    viewport: (u32, u32),
    warmup: usize,
    timed: usize,
    goldens: &Path,
) -> Option<SceneResult> {
    let file_bytes = std::fs::metadata(scene).map(|m| m.len()).unwrap_or(0);
    let mem_before = memory_stats::memory_stats()
        .map(|s| s.physical_mem)
        .unwrap_or(0);
    let load_start = Instant::now();
    let gaussians = read_scene(scene);
    let read_scene_ms = load_start.elapsed().as_secs_f64() * 1e3;
    let gaussian_count = gaussians.count();
    let sh_degree = gaussians.sh_degree.get();
    let build_start = Instant::now();
    let resources = renderer.build_splats_resources(&gaussians);
    // Drop the parsed Gaussians (sh_rest, rotation, scale, opacity, sh_dc) —
    // resources already holds the GPU buffers + the positions clone needed
    // for per-frame depth sort.
    drop(gaussians);
    let build_resources_ms = build_start.elapsed().as_secs_f64() * 1e3;
    let load_total_ms = load_start.elapsed().as_secs_f64() * 1e3;
    let mem_after = memory_stats::memory_stats()
        .map(|s| s.physical_mem)
        .unwrap_or(0);
    let load_resident_mb = (mem_after.saturating_sub(mem_before)) as f64 / (1024.0 * 1024.0);
    let bbox = Bbox::from_positions(resources.positions());

    let texture = renderer.make_output_texture(viewport.0, viewport.1);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let cameras = canned_orbit(&bbox, warmup + timed, viewport);

    // Warm up the GPU pipeline + driver caches. RenderTimings isn't must_use,
    // so we just discard the return value.
    for c in &cameras[..warmup] {
        renderer.render_splats_to_view(&view, &resources, c, viewport);
    }
    renderer.poll();

    // Timed frames.
    let mut frame_ms = Vec::with_capacity(timed);
    let mut sort_ms = Vec::with_capacity(timed);
    let mut encode_ms = Vec::with_capacity(timed);
    let mut submit_ms = Vec::with_capacity(timed);
    for c in &cameras[warmup..warmup + timed] {
        let t = Instant::now();
        let timings = renderer.render_splats_to_view(&view, &resources, c, viewport);
        // Block CPU until GPU work for this frame is done, so wall-time
        // includes GPU pass time. (Without this we'd time CPU submit only.)
        renderer.poll();
        frame_ms.push(t.elapsed().as_secs_f64() * 1e3);
        sort_ms.push(timings.sort_ns as f64 / 1e6);
        encode_ms.push(timings.encode_ns as f64 / 1e6);
        submit_ms.push(timings.submit_ns as f64 / 1e6);
    }

    let psnr = compare_golden(renderer, scene, &cameras[0], viewport, goldens);

    let status = match psnr {
        Some(p) if p < 28.0 => "regress",
        _ => "ok",
    }
    .to_string();

    Some(SceneResult {
        build_resources_ms,
        encode_ms_p50: percentile(&mut encode_ms, 0.50),
        file_bytes,
        frame_ms_mean: mean(&frame_ms),
        frame_ms_p50: Some(percentile(&mut frame_ms.clone(), 0.50)),
        frame_ms_p95: percentile(&mut frame_ms.clone(), 0.95),
        frame_ms_p99: percentile(&mut frame_ms, 0.99),
        gaussians: gaussian_count,
        load_resident_mb,
        load_total_ms,
        name: scene.file_name().unwrap().to_string_lossy().into_owned(),
        psnr,
        read_scene_ms,
        sh_degree,
        sort_ms_p50: percentile(&mut sort_ms, 0.50),
        status,
        submit_ms_p50: percentile(&mut submit_ms, 0.50),
        viewport,
        warmup,
        timed,
    })
}

fn lock_golden(renderer: &Renderer, scene: &Path, viewport: (u32, u32), out_dir: &Path) {
    let gaussians = read_scene(scene);
    let bbox = Bbox::from_positions(&gaussians.positions);
    let camera = canned_orbit(&bbox, 1, viewport).pop().unwrap();
    let pixels = renderer.render_splats(&gaussians, &camera, viewport.0, viewport.1);
    let img = RgbaImage::from_raw(viewport.0, viewport.1, pixels).unwrap();
    let stem = scene.file_stem().unwrap().to_string_lossy();
    let path = out_dir.join(format!("{stem}.png"));
    img.save(&path).unwrap();
    eprintln!("locked golden: {}", path.display());
}

fn compare_golden(
    renderer: &Renderer,
    scene: &Path,
    camera: &Camera,
    viewport: (u32, u32),
    goldens: &Path,
) -> Option<f64> {
    let stem = scene.file_stem()?.to_string_lossy().into_owned();
    let golden_path = goldens.join(format!("{stem}.png"));
    if !golden_path.exists() {
        return None;
    }
    let gaussians = read_scene(scene);
    let pixels = renderer.render_splats(&gaussians, camera, viewport.0, viewport.1);
    let golden = image::open(&golden_path).ok()?.to_rgba8();
    if golden.dimensions() != (viewport.0, viewport.1) {
        return None;
    }
    Some(psnr(&pixels, golden.as_raw()))
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        100.0
    } else {
        10.0 * (255.0_f64.powi(2) / mse).log10()
    }
}

fn canned_orbit(bbox: &Bbox, n: usize, viewport: (u32, u32)) -> Vec<Camera> {
    let aspect = viewport.0 as f32 / viewport.1 as f32;
    let target = bbox.center();
    let radius = bbox.diag() * 1.5;
    let fov_y = 60_f32.to_radians();
    let near = bbox.diag() * 0.01;
    let far = bbox.diag() * 100.0;
    let pitch = 0.2_f32;
    (0..n)
        .map(|i| {
            let yaw = (i as f32) / (n.max(1) as f32) * std::f32::consts::TAU;
            let dir = Vec3::new(
                pitch.cos() * yaw.sin(),
                pitch.sin(),
                pitch.cos() * yaw.cos(),
            );
            let eye = target + dir * radius;
            let side = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
            let up = dir.cross(side);
            Camera::look_at(eye, target, up, fov_y, aspect, near, far)
        })
        .collect()
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() - 1) as f64 * q).round() as usize;
    values[idx]
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn print_scene(r: &SceneResult) {
    println!("---");
    println!("scene:            {}", r.name);
    println!("gaussians:        {}", r.gaussians);
    println!("sh_degree:        {}", r.sh_degree);
    println!("viewport:         {}x{}", r.viewport.0, r.viewport.1);
    println!("warmup_frames:    {}", r.warmup);
    println!("timed_frames:     {}", r.timed);
    println!(
        "file_mb:          {:.2}",
        r.file_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("read_scene_ms:    {:.1}", r.read_scene_ms);
    println!("build_gpu_ms:     {:.1}", r.build_resources_ms);
    println!("load_total_ms:    {:.1}", r.load_total_ms);
    println!("load_rss_mb:      {:.1}", r.load_resident_mb);
    println!("frame_ms_mean:    {:.3}", r.frame_ms_mean);
    if let Some(p) = r.frame_ms_p50 {
        println!("frame_ms_p50:     {:.3}", p);
    }
    println!("frame_ms_p95:     {:.3}", r.frame_ms_p95);
    println!("frame_ms_p99:     {:.3}", r.frame_ms_p99);
    println!("sort_ms_p50:      {:.3}", r.sort_ms_p50);
    println!("encode_ms_p50:    {:.3}", r.encode_ms_p50);
    println!("submit_ms_p50:    {:.3}", r.submit_ms_p50);
    match r.psnr {
        Some(p) => println!("psnr_vs_baseline: {:.2}", p),
        None => println!("psnr_vs_baseline: skipped (no golden found)"),
    }
    println!("status:           {}", r.status);
}
