use std::path::{Path, PathBuf};

use clap::Parser;
use glam::{Mat3, Vec3};
use gsplat_io::{orbit_transform_from_up, read_scene_with_pose};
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

    /// Camera trajectory across the timed frames. `orbit` (the default) is
    /// the historical constant-distance horizontal sweep that locks the
    /// goldens. `zoom-in` and `zoom-orbit` exercise zoom-aware behavior
    /// (foveated, sort scaling, fragment overdraw at different distances).
    #[arg(long, value_enum, default_value_t = Trajectory::Orbit)]
    trajectory: Trajectory,

    /// Apply the viewer's adaptive-foveated policy per frame
    /// (`strength = clamp((bbox_diag/radius - 1) · 0.5, 0, 1)`) — engages
    /// automatically as the trajectory zooms in. Default off so the
    /// historical `orbit` run keeps matching the locked goldens.
    #[arg(long, default_value_t = false)]
    adaptive_foveated: bool,

    /// Render a full horizontal orbit loop about the scene (at the sidecar
    /// load pose's pitch + radius, starting at yaw 0) and encode it to this
    /// MP4 via ffmpeg. Skips timing.
    #[arg(long)]
    spin_video: Option<PathBuf>,

    /// Frames in the `--spin-video` loop (one full 2π revolution).
    #[arg(long, default_value_t = 180)]
    video_frames: usize,

    /// Downward camera pitch (degrees) for `--spin-video`. Higher = more
    /// top-down. Sutro is a thin near-flat aerial slab, so a near-horizontal
    /// pitch sweeps edge-on; elevate to keep the map readable all the way
    /// around. Ignored when `--video-height` and `--video-orbit-radius` are
    /// both set.
    #[arg(long, default_value_t = 22.0)]
    video_pitch_deg: f32,

    /// Orbit radius multiplier for `--spin-video` (× the sidecar load
    /// radius). >1 pulls back to frame the whole scene. Ignored when
    /// `--video-orbit-radius` is set.
    #[arg(long, default_value_t = 2.5)]
    video_radius_scale: f32,

    /// Vertical field of view (degrees) for `--spin-video`.
    #[arg(long, default_value_t = 60.0)]
    video_fov_y_deg: f32,

    /// Camera height above the orbit target in scene units (the "translation"
    /// axis). When set together with `--video-orbit-radius`, overrides the
    /// pitch + radius-scale parameterisation entirely.
    #[arg(long)]
    video_height: Option<f32>,

    /// Horizontal orbit radius in scene units (the "zoom" axis). When set
    /// together with `--video-height`, overrides the pitch + radius-scale
    /// parameterisation entirely.
    #[arg(long)]
    video_orbit_radius: Option<f32>,

    /// Scene "up" direction for `--spin-video` orbit (3 floats, e.g.
    /// "0 1 0"). Overrides the sidecar `camera_up:` field. Default:
    /// sidecar value, or +Y if absent.
    #[arg(long)]
    video_up: Option<String>,

    /// ffmpeg `-crf` value for `--spin-video`. Lower = higher quality / larger
    /// file (0 = lossless). Default 18 is visually transparent for most
    /// content; drop to 10 or 0 for PSNR evaluation.
    #[arg(long, default_value_t = 18)]
    video_crf: u32,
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

    if let Some(out) = cli.spin_video.as_ref() {
        spin_video(
            &renderer,
            &scenes[0],
            (vw, vh),
            out,
            cli.video_frames,
            cli.video_pitch_deg,
            cli.video_radius_scale,
            cli.video_fov_y_deg,
            cli.video_height,
            cli.video_orbit_radius,
            cli.video_up
                .as_ref()
                .map(|s| orbit_transform_from_up(parse_vec3(s))),
            cli.video_crf,
        );
        return;
    }

    let mut all_p50: Vec<f64> = Vec::new();
    let mut overall = "ok";
    println!("trajectory:           {:?}", cli.trajectory);
    println!("adaptive_foveated:    {}", cli.adaptive_foveated);
    for scene in &scenes {
        match bench_scene(
            &renderer,
            scene,
            (vw, vh),
            cli.warmup,
            cli.frames,
            &goldens,
            cli.trajectory,
            cli.adaptive_foveated,
        ) {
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

fn parse_vec3(s: &str) -> Vec3 {
    let v: Vec<f32> = s.split_whitespace().map(|t| t.parse().unwrap()).collect();
    assert!(v.len() == 3);
    Vec3::new(v[0], v[1], v[2])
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
    /// Median `bbox_diag / orbit_radius` across the trajectory's timed frames.
    /// 1.0 means the camera was at the default load distance for the whole
    /// trajectory; higher means the camera dipped inside the scene at some point.
    radius_ratio_p50: f64,
    /// Median adaptive-foveated strength across the trajectory's timed
    /// frames. 0 when `--adaptive-foveated` is off (the default).
    fovea_p50: f64,
    /// Per-phase `(p50_ms, p95_ms, sample_count)` for the four
    /// [`Phase`]s of [`Trajectory::Flythrough`]. `None` for other
    /// trajectories. Lets a regression alert pinpoint *which* part of
    /// the flythrough slowed down (close-up rendering, transition,
    /// far view, etc.).
    per_phase_flythrough: Option<[(f64, f64, usize); 4]>,
}

#[allow(clippy::too_many_arguments)]
fn bench_scene(
    renderer: &Renderer,
    scene: &Path,
    viewport: (u32, u32),
    warmup: usize,
    timed: usize,
    goldens: &Path,
    trajectory: Trajectory,
    adaptive_foveated: bool,
) -> Option<SceneResult> {
    let file_bytes = std::fs::metadata(scene).map(|m| m.len()).unwrap_or(0);
    let mem_before = memory_stats::memory_stats()
        .map(|s| s.physical_mem)
        .unwrap_or(0);
    let load_start = Instant::now();
    let (gaussians, pose) = read_scene_with_pose(scene);
    let read_scene_ms = load_start.elapsed().as_secs_f64() * 1e3;
    let gaussian_count = gaussians.count();
    let sh_degree = gaussians.sh_degree.get();
    let build_start = Instant::now();
    let mut resources = renderer.build_splats_resources(&gaussians);
    resources.set_sh_rot_inv(pose.transform.inverse());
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
    let bbox_diag = bbox.diag();
    // Sidecar may pin the close-up radius explicitly; bench uses that
    // when present and falls back to `diag · 1.5` otherwise.
    let radius_scale = camera_radius_scale(pose.camera, bbox_diag);

    let texture = renderer.make_output_texture(viewport.0, viewport.1);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    // Warmup cameras and timed cameras come from separate sweeps of the
    // trajectory so the warmup pass doesn't consume part of the timed
    // window (otherwise e.g. Flythrough's `hold_close` quarter would
    // shrink to a handful of frames). Warmup just hammers the first
    // frame; timed spans t ∈ [0, 1) evenly across `timed` samples.
    let warmup_cameras =
        canned_trajectory(&bbox, warmup.max(1), viewport, trajectory, radius_scale);
    let cameras_with_r = canned_trajectory(&bbox, timed, viewport, trajectory, radius_scale);

    // Warm up the GPU pipeline + driver caches. RenderTimings isn't must_use,
    // so we just discard the return value.
    for (c, r) in &warmup_cameras[..warmup.min(warmup_cameras.len())] {
        if adaptive_foveated {
            resources.set_foveated_strength(adaptive_foveated_strength(*r, bbox_diag));
        }
        renderer.render_splats_to_view(&view, &resources, c, viewport);
    }
    renderer.poll();
    // One profile frame on the first camera — gives per-stage cull/LOD bucket
    // counts. Slower than a timed frame; runs once outside the timed loop.
    let counters = renderer.profile_one_frame(&resources, &cameras_with_r[0].0, viewport);

    // Timed frames.
    let mut frame_ms = Vec::with_capacity(timed);
    let mut sort_ms = Vec::with_capacity(timed);
    let mut encode_ms = Vec::with_capacity(timed);
    let mut submit_ms = Vec::with_capacity(timed);
    let mut gpu_ms = Vec::with_capacity(timed);
    let mut visible: Vec<u32> = Vec::with_capacity(timed);
    let mut radius_ratio: Vec<f64> = Vec::with_capacity(timed);
    let mut fovea: Vec<f64> = Vec::with_capacity(timed);
    // Per-phase frame_ms — only populated when the trajectory is
    // `Flythrough`; other trajectories leave the buckets empty so the
    // printer skips them. Indexed by `Phase::ALL`.
    let mut per_phase_ms: [Vec<f64>; 4] = Default::default();
    let total_frames = timed as f32;
    for (i, (c, r)) in cameras_with_r.iter().enumerate() {
        if adaptive_foveated {
            let s = adaptive_foveated_strength(*r, bbox_diag);
            resources.set_foveated_strength(s);
            fovea.push(s as f64);
        }
        radius_ratio.push(if bbox_diag > 0.0 {
            (bbox_diag / *r) as f64
        } else {
            0.0
        });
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
        if trajectory == Trajectory::Flythrough {
            let t_norm = i as f32 / total_frames;
            let idx = Phase::ALL
                .iter()
                .position(|p| *p == flythrough_phase(t_norm))
                .unwrap();
            per_phase_ms[idx].push(frame);
        }
    }
    let per_phase = if trajectory == Trajectory::Flythrough {
        Some(per_phase_ms.map(|mut v| {
            (
                percentile(&mut v.clone(), 0.50),
                percentile(&mut v, 0.95),
                v.len(),
            )
        }))
    } else {
        None
    };

    let psnr = compare_golden(renderer, scene, &cameras_with_r[0].0, viewport, goldens);

    let progressive = progressive_load(renderer, scene, viewport, &cameras_with_r[0].0, goldens);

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
        radius_ratio_p50: percentile(&mut radius_ratio, 0.50),
        fovea_p50: if fovea.is_empty() {
            0.0
        } else {
            percentile(&mut fovea, 0.50)
        },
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
        per_phase_flythrough: per_phase,
    })
}

/// Render a full orbit loop and encode to MP4 via ffmpeg.
///
/// The orbit is computed in a canonical Y-up frame: eye sweeps
/// `(sin·r, h, cos·r)`. `orbit_rot` (a 3×3 rotation from
/// [`orbit_transform_from_up`] or from the sidecar's
/// `camera_orbit_transform`) maps that into world space.
/// Camera look_at up is always +Y so the tower stays upright.
#[allow(clippy::too_many_arguments)]
fn spin_video(
    renderer: &Renderer,
    scene: &Path,
    viewport: (u32, u32),
    out: &Path,
    frames: usize,
    pitch_deg: f32,
    radius_scale_mult: f32,
    fov_y_deg: f32,
    height: Option<f32>,
    orbit_radius: Option<f32>,
    orbit_transform_override: Option<Mat3>,
    crf: u32,
) {
    let (gaussians, pose) = read_scene_with_pose(scene);
    let bbox = Bbox::from_positions_robust(&gaussians.positions);
    let diag = bbox.diag();

    let target = pose
        .camera
        .and_then(|c| c.target)
        .unwrap_or_else(|| bbox.center() + pose.camera.map_or(Vec3::ZERO, |c| c.target_offset));

    let orbit_rot = orbit_transform_override
        .or_else(|| pose.camera.and_then(|c| c.orbit_transform))
        .unwrap_or(Mat3::IDENTITY);

    let base_radius = pose.camera.and_then(|c| c.radius).unwrap_or(diag * 1.5);
    let (horiz_radius, cam_height) = match (orbit_radius, height) {
        (Some(r), Some(h)) => (r, h),
        _ => {
            let elev = pitch_deg.to_radians();
            let r = base_radius * radius_scale_mult;
            (r * elev.cos(), r * elev.sin())
        }
    };

    let aspect = viewport.0 as f32 / viewport.1 as f32;
    let (fov_y, near, far) = (fov_y_deg.to_radians(), diag * 0.01, diag * 100.0);
    let cameras: Vec<Camera> = (0..frames)
        .map(|i| {
            let yaw = i as f32 / frames as f32 * std::f32::consts::TAU;
            let canonical = Vec3::new(
                horiz_radius * yaw.sin(),
                cam_height,
                horiz_radius * yaw.cos(),
            );
            let eye = target + orbit_rot * canonical;
            Camera::look_at(eye, target, orbit_rot.y_axis, fov_y, aspect, near, far)
        })
        .collect();
    let inv = pose.transform.inverse();

    let frame_dir = std::env::temp_dir().join("gsplat_spin_frames");
    if frame_dir.exists() {
        std::fs::remove_dir_all(&frame_dir).unwrap();
    }
    std::fs::create_dir_all(&frame_dir).unwrap();
    for (i, camera) in cameras.iter().enumerate() {
        let pixels = renderer.render_splats(&gaussians, inv, camera, viewport.0, viewport.1);
        let img = RgbaImage::from_raw(viewport.0, viewport.1, pixels).unwrap();
        img.save(frame_dir.join(format!("f{i:04}.png"))).unwrap();
    }
    let status = std::process::Command::new("ffmpeg")
        .args(["-y", "-framerate", "30", "-i"])
        .arg(frame_dir.join("f%04d.png"))
        .args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            &crf.to_string(),
        ])
        .arg(out)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed");
    eprintln!("wrote {} ({frames} frames @ 30 fps)", out.display());
}

fn lock_golden(renderer: &Renderer, scene: &Path, viewport: (u32, u32), out_dir: &Path) {
    let (gaussians, pose) = read_scene_with_pose(scene);
    let bbox = Bbox::from_positions_robust(&gaussians.positions);
    let radius_scale = camera_radius_scale(pose.camera, bbox.diag());
    let camera = canned_orbit(&bbox, 1, viewport, radius_scale)
        .pop()
        .unwrap();
    let pixels = renderer.render_splats(
        &gaussians,
        pose.transform.inverse(),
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
    let (gaussians, pose) = read_scene_with_pose(scene);
    let inv = pose.transform.inverse();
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
    let (gaussians, pose) = read_scene_with_pose(scene);
    let pixels = renderer.render_splats(
        &gaussians,
        pose.transform.inverse(),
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

/// One quarter of the [`Trajectory::Flythrough`] cycle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    HoldClose,
    FlyOut,
    HoldFar,
    FlyIn,
}

impl Phase {
    const ALL: [Self; 4] = [Self::HoldClose, Self::FlyOut, Self::HoldFar, Self::FlyIn];

    const fn label(self) -> &'static str {
        match self {
            Self::HoldClose => "hold_close",
            Self::FlyOut => "fly_out",
            Self::HoldFar => "hold_far",
            Self::FlyIn => "fly_in",
        }
    }
}

fn flythrough_phase(t: f32) -> Phase {
    if t < 0.25 {
        Phase::HoldClose
    } else if t < 0.50 {
        Phase::FlyOut
    } else if t < 0.75 {
        Phase::HoldFar
    } else {
        Phase::FlyIn
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum)]
enum Trajectory {
    /// Constant-distance horizontal orbit (the historical bench camera).
    /// `radius = 1.5 · bbox_diag · radius_scale`. Same camera that locks the
    /// goldens.
    Orbit,
    /// Static yaw; radius shrinks from 1.5 · diag down to 0.3 · diag over
    /// the course of N frames. Exercises "zoom in to inspect" behavior and
    /// the adaptive foveated path.
    ZoomIn,
    /// Yaw orbits AND radius shrinks. Combined trajectory closer to what a
    /// user actually does: walk around while leaning in. Roughly half the
    /// frames are at default zoom, half at zoomed-in levels.
    ZoomOrbit,
    /// Four-phase flythrough that exercises both regimes a user actually
    /// hits: hold close (`radius_scale · 1.5 · diag`), fly out to the bbox-edge
    /// view (`1.5 · diag`), hold far, fly back in. Yaw sweeps one full
    /// revolution across the whole trajectory. Each phase gets one quarter
    /// of the timed frames; per-phase p50/p95 are reported separately so
    /// close-vs-far regressions don't average out.
    Flythrough,
}

impl Trajectory {
    fn camera_at(
        self,
        bbox: &Bbox,
        t: f32,
        viewport: (u32, u32),
        radius_scale: f32,
    ) -> (Camera, f32) {
        // `t` in [0, 1) is the trajectory parameter. Returns the camera and
        // the orbit `radius` so a caller can compute adaptive foveated.
        // `radius_scale` multiplies the radius (sourced from the scene's
        // sidecar `radius_scale:`) so per-scene starting distance carries
        // through to the bench-locked goldens.
        let aspect = viewport.0 as f32 / viewport.1 as f32;
        let target = bbox.center();
        let diag = bbox.diag();
        let fov_y = 60_f32.to_radians();
        let near = diag * 0.01;
        let far = diag * 100.0;
        let pitch = 0.2_f32;
        let (yaw, radius) = match self {
            Self::Orbit => (t * std::f32::consts::TAU, diag * 1.5 * radius_scale),
            // Smooth zoom: radius_t = lerp(1.5, 0.3, t)
            Self::ZoomIn => (0.0, diag * (1.5 + (0.3 - 1.5) * t) * radius_scale),
            // Orbit yaw + zoom: yaw makes one full revolution while
            // radius cycles 1.5 → 0.5 → 1.5 once.
            Self::ZoomOrbit => {
                let yaw = t * std::f32::consts::TAU;
                let r = diag * (1.0 + 0.5 * (yaw).cos()) * radius_scale;
                (yaw, r)
            }
            // Four-phase flythrough. Yaw is linear across the whole [0, 1]
            // window so each phase covers a 90° sector. Radius oscillates
            // between the scene's authored close distance and the historical
            // far distance:
            //   phase 0  [0.00, 0.25) — hold close
            //   phase 1  [0.25, 0.50) — fly out (smoothstep close → far)
            //   phase 2  [0.50, 0.75) — hold far
            //   phase 3  [0.75, 1.00) — fly in  (smoothstep far → close)
            Self::Flythrough => {
                let yaw = t * std::f32::consts::TAU;
                let close = diag * 1.5 * radius_scale;
                let far = diag * 1.5;
                let r = match flythrough_phase(t) {
                    Phase::HoldClose => close,
                    Phase::FlyOut => {
                        let u = ((t - 0.25) / 0.25).clamp(0.0, 1.0);
                        let s = u * u * (3.0 - 2.0 * u);
                        close + (far - close) * s
                    }
                    Phase::HoldFar => far,
                    Phase::FlyIn => {
                        let u = ((t - 0.75) / 0.25).clamp(0.0, 1.0);
                        let s = u * u * (3.0 - 2.0 * u);
                        far + (close - far) * s
                    }
                };
                (yaw, r)
            }
        };
        let dir = Vec3::new(
            pitch.cos() * yaw.sin(),
            pitch.sin(),
            pitch.cos() * yaw.cos(),
        );
        let eye = target + dir * radius;
        let side = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let up = dir.cross(side);
        (
            Camera::look_at(eye, target, up, fov_y, aspect, near, far),
            radius,
        )
    }
}

fn canned_trajectory(
    bbox: &Bbox,
    n: usize,
    viewport: (u32, u32),
    kind: Trajectory,
    radius_scale: f32,
) -> Vec<(Camera, f32)> {
    (0..n)
        .map(|i| {
            let t = (i as f32) / (n.max(1) as f32);
            kind.camera_at(bbox, t, viewport, radius_scale)
        })
        .collect()
}

/// Backward-compat helper for the lock_golden + compare_golden paths, which
/// only ever use a single frame from the orbit trajectory.
fn canned_orbit(bbox: &Bbox, n: usize, viewport: (u32, u32), radius_scale: f32) -> Vec<Camera> {
    canned_trajectory(bbox, n, viewport, Trajectory::Orbit, radius_scale)
        .into_iter()
        .map(|(c, _r)| c)
        .collect()
}

/// Convert the optional sidecar [`gsplat_io::CameraPose`] to a bench
/// "radius scale" — `radius / (diag · 1.5)`, i.e. a multiplier on the
/// historical bench default radius. `None` → 1.0. Lets the existing
/// trajectory math keep its scalar-multiplier shape while still
/// honouring the explicit-radius authoring path.
fn camera_radius_scale(camera: Option<gsplat_io::CameraPose>, bbox_diag: f32) -> f32 {
    match camera.and_then(|c| c.radius) {
        Some(r) if bbox_diag > 0.0 => r / (bbox_diag * 1.5),
        _ => 1.0,
    }
}

/// Same adaptive-foveated policy the viewer uses: 0 at default load distance,
/// ramps to 1.0 as the user zooms inside. Lets the bench measure the savings
/// the viewer would actually get on a zoom trajectory.
fn adaptive_foveated_strength(radius: f32, bbox_diag: f32) -> f32 {
    if bbox_diag <= 0.0 {
        return 0.0;
    }
    let zoom_in = (bbox_diag / radius - 1.0).max(0.0);
    (zoom_in * 0.5).clamp(0.0, 1.0)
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
    println!("radius_ratio_p50: {:.3}", r.radius_ratio_p50);
    println!("fovea_p50:        {:.3}", r.fovea_p50);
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
    if let Some(per_phase) = r.per_phase_flythrough {
        println!("flythrough_phases:");
        for (i, (p50, p95, n)) in per_phase.iter().enumerate() {
            println!(
                "  {:>10}  p50 {:>7.3} ms  p95 {:>7.3} ms  n={}",
                Phase::ALL[i].label(),
                p50,
                p95,
                n,
            );
        }
    }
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
