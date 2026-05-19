use std::path::{Path, PathBuf};

use clap::Parser;
use glam::Vec3;
use gsplat_io::read_scene_with_transform;
use gsplat_render::{Bbox, Camera, Renderer};
use gsplat_types::Gaussians;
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

struct ProgressivePoint {
    fraction: f64,
    splats: usize,
    cumulative_ms: f64,
    psnr: f64,
}

struct SceneResult {
    build_resources_ms: f64,
    counters: gsplat_render::ProfileCounters,
    encode_ms_p50: f64,
    file_bytes: u64,
    frame_ms_mean: f64,
    frame_ms_p50: Option<f64>,
    frame_ms_p95: f64,
    frame_ms_p99: f64,
    gaussians: usize,
    gpu_ms_p50: f64,
    load_resident_mb: f64,
    load_total_ms: f64,
    name: String,
    progressive: Vec<ProgressivePoint>,
    psnr: Option<f64>,
    read_scene_ms: f64,
    sh_degree: u8,
    sort_ms_p50: f64,
    status: String,
    visible_p50: u32,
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
    let (gaussians, transform) = read_scene_with_transform(scene);
    let read_scene_ms = load_start.elapsed().as_secs_f64() * 1e3;
    let gaussian_count = gaussians.count();
    let sh_degree = gaussians.sh_degree.get();
    let build_start = Instant::now();
    let mut resources = renderer.build_splats_resources(&gaussians);
    resources.set_sh_rot_inv(transform.inverse());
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
    let bbox = Bbox::from_positions_robust(resources.positions());

    let texture = renderer.make_output_texture(viewport.0, viewport.1);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let cameras = canned_orbit(&bbox, warmup + timed, viewport);

    // Warm up the GPU pipeline + driver caches. RenderTimings isn't must_use,
    // so we just discard the return value.
    for c in &cameras[..warmup] {
        renderer.render_splats_to_view(&view, &resources, c, viewport);
    }
    renderer.poll();
    // One profile frame on the first camera — gives per-stage cull/LOD bucket
    // counts. Slower than a timed frame; runs once outside the timed loop.
    let counters = renderer.profile_one_frame(&resources, &cameras[0], viewport);

    // Timed frames.
    let mut frame_ms = Vec::with_capacity(timed);
    let mut sort_ms = Vec::with_capacity(timed);
    let mut encode_ms = Vec::with_capacity(timed);
    let mut submit_ms = Vec::with_capacity(timed);
    let mut gpu_ms = Vec::with_capacity(timed);
    let mut visible: Vec<u32> = Vec::with_capacity(timed);
    for c in &cameras[warmup..warmup + timed] {
        let t = Instant::now();
        let timings = renderer.render_splats_to_view(&view, &resources, c, viewport);
        // Block CPU until GPU work for this frame is done, so wall-time
        // includes GPU pass time. (Without this we'd time CPU submit only.)
        renderer.poll();
        let frame = t.elapsed().as_secs_f64() * 1e3;
        let sort = timings.sort_ns as f64 / 1e6;
        let enc = timings.encode_ns as f64 / 1e6;
        let sub = timings.submit_ns as f64 / 1e6;
        frame_ms.push(frame);
        sort_ms.push(sort);
        encode_ms.push(enc);
        submit_ms.push(sub);
        gpu_ms.push((frame - sort - enc - sub).max(0.0));
        visible.push(timings.visible_count);
    }

    let psnr = compare_golden(renderer, scene, &cameras[0], viewport, goldens);

    let progressive = progressive_load(renderer, scene, viewport, &cameras[0], goldens);

    let status = match psnr {
        Some(p) if p < 28.0 => "regress",
        _ => "ok",
    }
    .to_string();

    Some(SceneResult {
        build_resources_ms,
        counters,
        encode_ms_p50: percentile(&mut encode_ms, 0.50),
        file_bytes,
        frame_ms_mean: mean(&frame_ms),
        frame_ms_p50: Some(percentile(&mut frame_ms.clone(), 0.50)),
        frame_ms_p95: percentile(&mut frame_ms.clone(), 0.95),
        frame_ms_p99: percentile(&mut frame_ms, 0.99),
        gaussians: gaussian_count,
        gpu_ms_p50: percentile(&mut gpu_ms, 0.50),
        load_resident_mb,
        load_total_ms,
        progressive,
        visible_p50: percentile_u32(&mut visible, 0.50),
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
    let (gaussians, transform) = read_scene_with_transform(scene);
    let bbox = Bbox::from_positions_robust(&gaussians.positions);
    let camera = canned_orbit(&bbox, 1, viewport).pop().unwrap();
    let pixels = renderer.render_splats(
        &gaussians,
        transform.inverse(),
        &camera,
        viewport.0,
        viewport.1,
    );
    let img = RgbaImage::from_raw(viewport.0, viewport.1, pixels).unwrap();
    let stem = scene.file_stem().unwrap().to_string_lossy();
    let path = out_dir.join(format!("{stem}.png"));
    img.save(&path).unwrap();
    eprintln!("locked golden: {}", path.display());
}

/// Simulate progressive (importance-ordered) loading: sort the parsed scene by
/// per-splat importance (max axis scale × sigmoid(opacity_logit)), then build
/// + render at 10%, 25%, 50%, 100% prefix sizes.
///
/// Each row reports cumulative wall-clock latency (read + sort + build_for_prefix)
/// and PSNR vs the golden at that prefix — analogous to a progressive-JPEG
/// quality curve.
fn progressive_load(
    renderer: &Renderer,
    scene: &Path,
    viewport: (u32, u32),
    camera: &Camera,
    goldens: &Path,
) -> Vec<ProgressivePoint> {
    let stem = match scene.file_stem() {
        Some(s) => s.to_string_lossy().into_owned(),
        None => return Vec::new(),
    };
    let golden_path = goldens.join(format!("{stem}.png"));
    if !golden_path.exists() {
        return Vec::new();
    }
    let golden = match image::open(&golden_path).ok() {
        Some(img) => img.to_rgba8(),
        None => return Vec::new(),
    };
    if golden.dimensions() != viewport {
        return Vec::new();
    }

    let t0 = Instant::now();
    let (gaussians, transform) = read_scene_with_transform(scene);
    let inv = transform.inverse();
    let sorted = importance_sort(gaussians);
    let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
    let total = sorted.count();
    let fractions = [0.10, 0.25, 0.50, 1.00];
    let mut out = Vec::with_capacity(fractions.len());
    for f in fractions {
        let k = ((total as f64 * f).round() as usize).max(1).min(total);
        let prefix = truncate(&sorted, k);
        let t = Instant::now();
        let pixels = renderer.render_splats(&prefix, inv, camera, viewport.0, viewport.1);
        let build_render_ms = t.elapsed().as_secs_f64() * 1e3;
        let psnr_val = psnr(&pixels, golden.as_raw());
        let cumulative_ms = prep_ms + build_render_ms;
        out.push(ProgressivePoint {
            fraction: f,
            splats: k,
            cumulative_ms,
            psnr: psnr_val,
        });
    }
    out
}

/// Stable-sort gaussian field arrays by per-splat importance descending, so
/// the top-K prefix matches what a progressive-load preprocessor would ship
/// first. importance = max(exp(scale.x), exp(scale.y), exp(scale.z)) ·
/// sigmoid(opacity_logit) — same proxy the GPU's importance cull uses.
fn importance_sort(g: Gaussians) -> Gaussians {
    let n = g.count();
    let mut order: Vec<u32> = (0..n as u32).collect();
    let scores: Vec<f32> = (0..n)
        .map(|i| {
            let s = g.scale[i];
            let max_scale = s.x.exp().max(s.y.exp()).max(s.z.exp());
            let op = 1.0 / (1.0 + (-g.opacity[i]).exp());
            max_scale * op
        })
        .collect();
    order.sort_unstable_by(|a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
    let rest_per = g.sh_degree.rest_floats_per_gaussian();
    let mut positions = Vec::with_capacity(n);
    let mut rotation = Vec::with_capacity(n);
    let mut scale = Vec::with_capacity(n);
    let mut sh_dc = Vec::with_capacity(n);
    let mut opacity = Vec::with_capacity(n);
    let mut sh_rest = Vec::with_capacity(n * rest_per);
    for idx in &order {
        let i = *idx as usize;
        positions.push(g.positions[i]);
        rotation.push(g.rotation[i]);
        scale.push(g.scale[i]);
        sh_dc.push(g.sh_dc[i]);
        opacity.push(g.opacity[i]);
        sh_rest.extend_from_slice(&g.sh_rest[i * rest_per..(i + 1) * rest_per]);
    }
    Gaussians::new(
        opacity,
        positions,
        rotation,
        scale,
        sh_dc,
        g.sh_degree,
        sh_rest,
    )
}

fn truncate(g: &Gaussians, k: usize) -> Gaussians {
    let rest_per = g.sh_degree.rest_floats_per_gaussian();
    Gaussians::new(
        g.opacity[..k].to_vec(),
        g.positions[..k].to_vec(),
        g.rotation[..k].to_vec(),
        g.scale[..k].to_vec(),
        g.sh_dc[..k].to_vec(),
        g.sh_degree,
        g.sh_rest[..k * rest_per].to_vec(),
    )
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
    let (gaussians, transform) = read_scene_with_transform(scene);
    let pixels = renderer.render_splats(
        &gaussians,
        transform.inverse(),
        camera,
        viewport.0,
        viewport.1,
    );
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

fn percentile_u32(values: &mut [u32], q: f64) -> u32 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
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
    println!("gpu_ms_p50:       {:.3}", r.gpu_ms_p50);
    println!("visible_p50:      {}", r.visible_p50);
    let cull_pct = if r.gaussians > 0 {
        100.0 * (1.0 - r.visible_p50 as f64 / r.gaussians as f64)
    } else {
        0.0
    };
    println!("cpu_cull_pct:     {:.1}", cull_pct);
    match r.psnr {
        Some(p) => println!("psnr_vs_baseline: {:.2}", p),
        None => println!("psnr_vs_baseline: skipped (no golden found)"),
    }
    println!("status:           {}", r.status);
    let c = &r.counters;
    // Numerators are the GPU-side culls; denominator is what the CPU pre-cull
    // forwarded to the GPU (vs_dispatches). Showing as fractions-of-dispatched
    // makes "GPU still has work to do" clear after CPU catches most.
    let dispatched = c.vs_dispatches.max(1) as f64;
    println!(
        "cull_breakdown:   vs_dispatches={} (cpu_pct={:.1}%) gpu_culls: behind={:.1}% ndc={:.1}% opacity={:.1}% det={:.1}% importance={:.1}% aabb={:.1}% drawn={:.1}%",
        c.vs_dispatches,
        100.0 * (1.0 - c.vs_dispatches as f64 / r.gaussians.max(1) as f64),
        100.0 * c.cull_behind_camera as f64 / dispatched,
        100.0 * c.cull_coarse_ndc as f64 / dispatched,
        100.0 * c.cull_opacity as f64 / dispatched,
        100.0 * c.cull_degenerate_cov as f64 / dispatched,
        100.0 * c.cull_importance as f64 / dispatched,
        100.0 * c.cull_aabb_off_screen as f64 / dispatched,
        100.0 * c.drawn as f64 / dispatched,
    );
    let drawn_total = c.drawn.max(1) as f64;
    println!(
        "sh_lod_buckets:   sh0={:.1}% sh1={:.1}% sh2={:.1}% sh3={:.1}% (of drawn)",
        100.0 * c.bucket_sh0 as f64 / drawn_total,
        100.0 * c.bucket_sh1 as f64 / drawn_total,
        100.0 * c.bucket_sh2 as f64 / drawn_total,
        100.0 * c.bucket_sh3 as f64 / drawn_total,
    );
    if !r.progressive.is_empty() {
        println!("progressive_load:");
        for p in &r.progressive {
            println!(
                "  {:>5.1}%  {:>9} splats  {:>9.1} ms  psnr {:>5.2}",
                p.fraction * 100.0,
                p.splats,
                p.cumulative_ms,
                p.psnr,
            );
        }
    }
}
