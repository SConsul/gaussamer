use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use web_time::Instant;

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiState;
use glam::{Mat4, Vec3};
use gsplat_render::{Bbox, Camera, Renderer, SplatsResources};
use gsplat_types::Gaussians;
use vantage::FrameStats;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

pub use crate::io_timings::IoTimings;

mod io_timings;

#[derive(Clone, Copy)]
struct Orbit {
    far: f32,
    fov_y: f32,
    near: f32,
    pitch: f32,
    radius: f32,
    /// Roll angle in radians, applied to the camera's up vector around the
    /// view axis. 0 = up aligned with world-Y-derived up (standard orbit).
    roll: f32,
    target: Vec3,
    yaw: f32,
}

impl Orbit {
    fn from_bbox(bbox: &Bbox, init_scale: f32) -> Self {
        let diag = bbox.diag();
        // `init_scale` is the per-scene multiplier on the historical
        // default radius (`diag * 1.5`). Sidecars use it to pull the
        // start camera inward when the bbox is dominated by background
        // splats and the foreground subject lives near the centre — e.g.
        // sutro_tower's surrounding city panorama drowns the tower at
        // the bbox-diag default radius. 1.0 = unchanged.
        Self {
            far: diag * 100.0,
            fov_y: 60_f32.to_radians(),
            near: diag * 0.01,
            pitch: 0.0,
            radius: diag * 1.5 * init_scale,
            roll: 0.0,
            target: bbox.center(),
            yaw: 0.0,
        }
    }

    fn camera(&self, aspect: f32) -> Camera {
        let (forward, _right, up) = self.local_basis();
        let eye = self.target - forward * self.radius;
        Camera::look_at(
            eye,
            self.target,
            up,
            self.fov_y,
            aspect,
            self.near,
            self.far,
        )
    }

    /// Camera-local orthonormal basis in world space, with pitch + yaw + roll
    /// all baked in: `(forward, right, up)`.
    ///   * `forward` is where the camera looks (eye → target).
    ///   * `right`   is the camera's strafe-right direction.
    ///   * `up`      is the camera's vertical, *including* roll — so it
    ///     follows the camera when banked, not world-Y.
    ///
    /// Used to drive both the projection (`look_at` up vector) and WASD/QE
    /// translation, so they stay consistent.
    fn local_basis(&self) -> (Vec3, Vec3, Vec3) {
        // `dir_e_from_t` points from target to eye; `forward` is the opposite.
        let dir_e_from_t = Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        );
        let forward = -dir_e_from_t;
        let side = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        let up_unrolled = dir_e_from_t.cross(side);
        // Apply roll: rotate (side, up) around the view axis. With dir ⊥ up ⊥
        // side, Rodrigues reduces to a 2D rotation in the (side, up) plane.
        let (sr, cr) = self.roll.sin_cos();
        let up = up_unrolled * cr - side * sr;
        let right = side * cr + up_unrolled * sr;
        (forward, right, up)
    }

    /// Translate the orbit rig along the camera-local basis (first-person fly
    /// camera). All three axes follow pitch, yaw, *and roll*, so when the
    /// camera is rolled, Q/E rises in the direction the camera reads as up.
    /// Each unit = `5 % × radius` so the visual rate stays constant across
    /// zoom levels.
    fn fly(&mut self, forward: f32, right: f32, up: f32) {
        let (f, r, u) = self.local_basis();
        let step = self.radius * 0.05;
        self.target += (f * forward + r * right + u * up) * step;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProfilerTab {
    Camera,
    Flame,
    Io,
    Performance,
}

impl ProfilerTab {
    // Display order (intentionally NOT alphabetical).
    const ORDER: [Self; 4] = [Self::Flame, Self::Performance, Self::Io, Self::Camera];

    const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera",
            Self::Flame => "Flame",
            Self::Io => "IO",
            Self::Performance => "Performance",
        }
    }

    fn cycle(self, delta: i32) -> Self {
        let n = Self::ORDER.len() as i32;
        let i = Self::ORDER.iter().position(|t| *t == self).unwrap() as i32;
        Self::ORDER[((i + delta).rem_euclid(n)) as usize]
    }
}

const MS_BUDGET: f64 = 33.333; // 30 FPS — anything above this is red.
const MS_GOOD: f64 = 16.667; // 60 FPS — anything below this is green.

/// Headless benchmark mode for the web viewer. Mirrors the native
/// `gsplat-bench` Orbit trajectory: yaw sweeps a full 2π over the timed
/// frames at constant pitch + radius (whatever `Orbit::from_bbox` produced
/// at scene load). After the timed range completes, the viewer
/// `console.log`s a single `bench.*` line per metric so a Playwright
/// harness can grep the numbers.
#[derive(Clone, Copy, Debug)]
pub struct BenchSpec {
    /// Untimed frames before measurement starts — gives wgpu's pipelines
    /// + the browser compositor a chance to warm up.
    pub warmup: u32,
    /// Number of timed frames recorded after warmup.
    pub timed: u32,
}

impl Default for BenchSpec {
    fn default() -> Self {
        Self {
            warmup: 30,
            timed: 120,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BenchSample {
    total_ms: f64,
    sort_ms: f64,
    encode_ms: f64,
    submit_ms: f64,
    visible: u32,
}

struct BenchState {
    spec: BenchSpec,
    /// 0..warmup → warmup frame. warmup..warmup+timed → timed frame.
    /// Once we hit warmup+timed we flush stats and set `done = true`.
    frame_idx: u32,
    /// Camera yaw at scene load — sweep relative to this so the trajectory
    /// matches `gsplat-bench`'s Orbit (starts at the "natural" view).
    initial_yaw: f32,
    samples: Vec<BenchSample>,
    done: bool,
}

impl BenchState {
    fn new(spec: BenchSpec, initial_yaw: f32) -> Self {
        Self {
            spec,
            frame_idx: 0,
            initial_yaw,
            samples: Vec::with_capacity(spec.timed as usize),
            done: false,
        }
    }
}

/// Stable sort + quantile-by-index. Returns the value at the given quantile
/// of the sample vector (0.5 = median). Safe on empty input (returns 0.0).
fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((values.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    values[k.min(values.len() - 1)]
}

fn emit_bench_results(bench: &BenchState) {
    let n = bench.samples.len();
    if n == 0 {
        boot_log("bench: no samples collected (timed = 0?)");
        return;
    }
    let mut total: Vec<f64> = bench.samples.iter().map(|s| s.total_ms).collect();
    let mut sort: Vec<f64> = bench.samples.iter().map(|s| s.sort_ms).collect();
    let mut encode: Vec<f64> = bench.samples.iter().map(|s| s.encode_ms).collect();
    let mut submit: Vec<f64> = bench.samples.iter().map(|s| s.submit_ms).collect();
    let visible_avg =
        bench.samples.iter().map(|s| s.visible as u64).sum::<u64>() / n as u64;

    let p50 = percentile(&mut total.clone(), 0.50);
    let p95 = percentile(&mut total.clone(), 0.95);
    let p99 = percentile(&mut total.clone(), 0.99);
    let mean = total.iter().sum::<f64>() / n as f64;
    let sort_p50 = percentile(&mut sort, 0.50);
    let encode_p50 = percentile(&mut encode, 0.50);
    let submit_p50 = percentile(&mut submit, 0.50);

    // Log each metric on its own line so a Playwright/console-capture
    // harness can grep them cleanly. Match the native gsplat-bench
    // column names so the two paths report comparable numbers.
    boot_log(&format!(
        "bench: bench.n={n} bench.warmup={} bench.timed={}",
        bench.spec.warmup, bench.spec.timed
    ));
    boot_log(&format!(
        "bench: bench.frame_ms_p50={p50:.3} bench.frame_ms_p95={p95:.3} bench.frame_ms_p99={p99:.3} bench.frame_ms_mean={mean:.3}"
    ));
    boot_log(&format!(
        "bench: bench.sort_ms_p50={sort_p50:.3} bench.encode_ms_p50={encode_p50:.3} bench.submit_ms_p50={submit_p50:.3}"
    ));
    boot_log(&format!("bench: bench.visible_avg={visible_avg}"));
}

/// Per-keypress rotation step ≈ 3°. Key repeat rate makes holding feel smooth.
const ROT_STEP_RAD: f32 = 0.05;

/// Map "how zoomed in is the user" → foveated-cull strength.
///
/// `radius` is the orbit distance from the look-at target; `bbox_diag` is the
/// scene's robust-bbox diagonal. At the default load-time orbit
/// (radius = 1.5 · bbox_diag) the user can see the whole scene, so foveated
/// rendering would just degrade visible content — return 0. As they zoom in
/// (radius shrinks), most of the frame is one region of the scene and the
/// periphery is wasted work — ramp the foveated strength up.
///
/// The ramp: 0 while `radius ≥ bbox_diag`, linear up to 1.0 by the time
/// `radius ≤ 0.3 · bbox_diag`. The renderer's importance threshold scales as
/// `1.85 · (1 + strength · ndc_r²)`, so at strength = 1.0 the periphery
/// (ndc_r² ≈ 1) needs ~3.7 px·opacity to draw, vs 1.85 at center.
fn foveated_strength_for_zoom(radius: f32, bbox_diag: f32) -> f32 {
    if bbox_diag <= 0.0 {
        return 0.0;
    }
    let zoom_in = (bbox_diag / radius - 1.0).max(0.0);
    (zoom_in * 0.5).clamp(0.0, 1.0)
}

fn health_color(ms: f64) -> egui::Color32 {
    if ms < MS_GOOD {
        egui::Color32::from_rgb(46, 204, 113) // green
    } else if ms < MS_BUDGET {
        egui::Color32::from_rgb(241, 196, 15) // yellow
    } else {
        egui::Color32::from_rgb(231, 76, 60) // red
    }
}

/// Per-frame workload signals — gsplat-app-specific metrics that go
/// alongside vantage's automatic system row (frame_ms / memory_mb /
/// io_*). The `frame_ms` field stays for the existing perf_tab; the
/// Flame tab reads frame timing from vantage instead.
#[derive(Clone, Copy)]
struct FrameRecord {
    encode_ms: f64,
    frame_ms: f64,
    sh_degree: u8,
    sort_ms: f64,
    submit_ms: f64,
    visible: u32,
}

const FRAME_HISTORY_LEN: usize = 256;

const METRICS: &[vantage::viz::Metric<FrameRecord>] = &[
    vantage::viz::Metric::new("sort_ms", sort_ms_of, "ms"),
    vantage::viz::Metric::new("encode_ms", encode_ms_of, "ms"),
    vantage::viz::Metric::new("submit_ms", submit_ms_of, "ms"),
    vantage::viz::Metric::new("visible", visible_of, "splats").as_integer(),
    vantage::viz::Metric::new("sh_degree", sh_degree_of, "").as_integer(),
];

const fn sort_ms_of(r: &FrameRecord) -> f64 {
    r.sort_ms
}
const fn encode_ms_of(r: &FrameRecord) -> f64 {
    r.encode_ms
}
const fn submit_ms_of(r: &FrameRecord) -> f64 {
    r.submit_ms
}
const fn visible_of(r: &FrameRecord) -> f64 {
    r.visible as f64
}
const fn sh_degree_of(r: &FrameRecord) -> f64 {
    r.sh_degree as f64
}

struct State {
    /// Robust-bbox diagonal captured at scene load; reference for the
    /// adaptive foveated-strength ramp (engage as user zooms inside the
    /// scene).
    bbox_diag: f32,
    drag: bool,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    egui_state: EguiState,
    expanded: bool,
    expansion_t: f32,
    /// Last value set on `resources.foveated_strength`; rendered in HUD.
    foveated_strength: f32,
    frame_history: VecDeque<FrameRecord>,
    frame_stats: FrameStats,
    gaussians: Gaussians,
    /// Wall-time measurements captured during `App::resumed` — surfaced in
    /// the IO tab so users can see where startup time went.
    io_timings: IoTimings,
    /// Headless bench driver. `Some` from scene-load until the timed
    /// frames finish + we emit the `bench.*` console log; then `None`.
    bench: Option<BenchState>,
    flame: vantage::viz::PanelState,
    /// Initial orbit at scene load — restored on double-click.
    initial_orbit: Orbit,
    last_anim_at: Instant,
    last_frame_at: Instant,
    /// Timestamp of the most recent left mouse press. Two presses within
    /// the double-click window reset the orbit to `initial_orbit`.
    last_left_press: Option<Instant>,
    last_mouse: Option<(f64, f64)>,
    orbit: Orbit,
    paused: bool,
    pinned_frame: Option<usize>,
    renderer: Renderer,
    resources: SplatsResources,
    selected_tab: ProfilerTab,
    sort_stats: FrameStats,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
}

pub struct App {
    gaussians: Option<Gaussians>,
    pending: Rc<RefCell<Option<State>>>,
    /// Inverse of the scene transform applied at load time. Forwarded to the
    /// renderer so view-direction is rotated back into the SH frame.
    sh_rot_inv: Mat4,
    state: Option<State>,
    /// Pre-populated IO timings from the launcher (gsplat-web fills in
    /// fetch/parse; gsplat-serve / gsplat-viewer pass empty).
    io_seed: IoTimings,
    /// `Some` when the launcher requested headless bench mode.
    bench: Option<BenchSpec>,
    /// Multiplier on the orbit's default radius — sourced from the
    /// scene's `init_scale:` sidecar key (or 1.0 if absent).
    init_scale: f32,
}

impl App {
    pub fn new(
        gaussians: Gaussians,
        sh_rot_inv: Mat4,
        io_seed: IoTimings,
        bench: Option<BenchSpec>,
        init_scale: f32,
    ) -> Self {
        Self {
            gaussians: Some(gaussians),
            pending: Rc::new(RefCell::new(None)),
            sh_rot_inv,
            state: None,
            io_seed,
            bench,
            init_scale,
        }
    }

    fn promote_pending(&mut self) {
        if self.state.is_some() {
            return;
        }
        let Some(mut state) = self.pending.borrow_mut().take() else {
            return;
        };
        // Build_state ran async and may have configured the surface against a
        // stale (or 0×0) canvas size. Sync to the current size now, before the
        // first redraw.
        let size = state.window.inner_size();
        state.surface_config.width = size.width.max(1);
        state.surface_config.height = size.height.max(1);
        state
            .surface
            .configure(state.renderer.device(), &state.surface_config);
        self.state = Some(state);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_app(gaussians: Gaussians, sh_rot_inv: Mat4) {
    run_app_with_options(gaussians, sh_rot_inv, IoTimings::default(), None, 1.0);
}

#[cfg(target_arch = "wasm32")]
pub fn run_app(gaussians: Gaussians, sh_rot_inv: Mat4) {
    run_app_with_options(gaussians, sh_rot_inv, IoTimings::default(), None, 1.0);
}

/// Back-compat shim: same as [`run_app_with_options`] with `bench = None`
/// and default `init_scale = 1.0`.
pub fn run_app_with_io(gaussians: Gaussians, sh_rot_inv: Mat4, io_seed: IoTimings) {
    run_app_with_options(gaussians, sh_rot_inv, io_seed, None, 1.0);
}

/// Launch the viewer with a pre-populated [`IoTimings`] from the caller
/// (e.g. gsplat-web fills in `fetch_ms` + `parse_ms` before launching),
/// an optional [`BenchSpec`] that drives a headless fixed-orbit bench, and
/// `init_scale` (per-scene multiplier on the default orbit radius —
/// `1.0` keeps the historical default; the scene's sidecar value pulls
/// the camera inward when the bbox is dominated by background splats).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app_with_options(
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    init_scale: f32,
) {
    let event_loop = EventLoop::new().unwrap();
    let mut app = App::new(gaussians, sh_rot_inv, io_seed, bench, init_scale);
    event_loop.run_app(&mut app).unwrap();
}

#[cfg(target_arch = "wasm32")]
pub fn run_app_with_options(
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    init_scale: f32,
) {
    use winit::platform::web::EventLoopExtWebSys;
    let event_loop = EventLoop::new().unwrap();
    let app = App::new(gaussians, sh_rot_inv, io_seed, bench, init_scale);
    event_loop.spawn_app(app);
}

#[cfg(target_arch = "wasm32")]
fn boot_log(msg: &str) {
    web_sys::console::log_1(&wasm_bindgen::JsValue::from_str(&format!(
        "gsplat-viewer: {msg}"
    )));
}

#[cfg(not(target_arch = "wasm32"))]
fn boot_log(msg: &str) {
    eprintln!("gsplat-viewer: {msg}");
}

async fn build_state(
    window: Arc<Window>,
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    init_scale: f32,
) -> State {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY | wgpu::Backends::BROWSER_WEBGPU,
        flags: wgpu::InstanceFlags::empty(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
    });
    boot_log("creating surface");
    let surface = instance.create_surface(window.clone()).unwrap();
    boot_log("requesting adapter");
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        })
        .await
        .unwrap();
    let info = adapter.get_info();
    boot_log(&format!(
        "adapter: {} ({:?}, backend {:?})",
        info.name, info.device_type, info.backend
    ));
    // On wasm, WebGPU's spec-default limits are the safe ask. Requesting
    // adapter.limits() works on native but may exceed what some browsers
    // grant during request_device. We do bump `max_storage_buffer_binding_size`
    // up to what the adapter allows — SH-3 scenes (sutro_tower ~2M splats,
    // train_30k ~1M) need ~200 MB of sh_rest buffer, well over the 128 MB
    // WebGPU spec default.
    #[cfg(target_arch = "wasm32")]
    let req_limits = {
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::defaults().using_resolution(adapter_limits.clone());
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits
    };
    #[cfg(not(target_arch = "wasm32"))]
    let req_limits = adapter.limits();
    // The profile pipeline (used by gsplat-bench's diagnostic frame) writes
    // counters from the vertex shader. Request the feature when available so
    // bench-via-viewer-runtimes also get profile output. WebGPU base spec
    // doesn't include VERTEX_WRITABLE_STORAGE, so the request only succeeds
    // on native / Chrome with experimental features.
    let req_features = adapter.features() & wgpu::Features::VERTEX_WRITABLE_STORAGE;
    boot_log("requesting device");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: req_features,
            required_limits: req_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        })
        .await
        .unwrap();
    let size = window.inner_size();
    let surface_caps = surface.get_capabilities(&adapter);
    let format = surface_caps
        .formats
        .iter()
        .copied()
        .find(|f| !f.is_srgb())
        .unwrap_or(surface_caps.formats[0]);
    // Prefer Opaque so what we render is what the user sees, regardless of
    // any premultiplied-alpha quirks during canvas composition.
    let alpha_mode = if surface_caps
        .alpha_modes
        .contains(&wgpu::CompositeAlphaMode::Opaque)
    {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        surface_caps.alpha_modes[0]
    };
    boot_log(&format!(
        "surface format={format:?} alpha_mode={alpha_mode:?} size={}x{}",
        size.width, size.height
    ));
    let surface_config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: size.width.max(1),
        height: size.height.max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode,
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&device, &surface_config);
    boot_log("surface configured");

    let renderer_start = Instant::now();
    let renderer = Renderer::from_device(device, queue, format);
    let renderer_init_ms = renderer_start.elapsed().as_secs_f64() * 1e3;
    let build_start = Instant::now();
    let mut resources = renderer.build_splats_resources(&gaussians);
    let build_resources_ms = build_start.elapsed().as_secs_f64() * 1e3;
    // Extend the launcher's IO seed with the per-renderer timings; the IO
    // tab in the egui sidebar reads from this merged struct.
    let mut io_timings = io_seed;
    io_timings.renderer_init_ms = Some(renderer_init_ms);
    io_timings.build_resources_ms = Some(build_resources_ms);
    boot_log(&format!(
        "io.renderer_init_ms={renderer_init_ms:.1} io.build_resources_ms={build_resources_ms:.1}"
    ));
    // Robust bbox skips outlier splats (background/sky points in drone
    // captures, sutro_tower's 22× inflated diagonal) so the orbit places
    // the camera where the interesting geometry actually is.
    let bbox = Bbox::from_positions_robust(&gaussians.positions);
    let bbox_diag = bbox.diag();
    let orbit = Orbit::from_bbox(&bbox, init_scale);
    let initial_orbit = orbit;
    // If a transform sidecar was applied, feed its inverse to the renderer
    // so SH view-direction rotates back into the pre-transform frame.
    resources.set_sh_rot_inv(sh_rot_inv);

    let egui_ctx = egui::Context::default();
    let egui_state = EguiState::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        window.as_ref(),
        Some(window.scale_factor() as f32),
        None,
        None,
    );
    let egui_renderer = EguiRenderer::new(
        renderer.device(),
        format,
        RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: false,
            predictable_texture_filtering: false,
        },
    );

    let now = Instant::now();
    vantage::enable();
    State {
        bbox_diag,
        drag: false,
        egui_ctx,
        egui_renderer,
        egui_state,
        expanded: false,
        expansion_t: 0.0,
        flame: vantage::viz::PanelState::new(vantage::viz::PanelConfig::FRAME_MS),
        foveated_strength: 0.0,
        frame_history: VecDeque::with_capacity(FRAME_HISTORY_LEN),
        frame_stats: FrameStats::new(),
        gaussians,
        io_timings,
        bench: bench.map(|spec| BenchState::new(spec, orbit.yaw)),
        initial_orbit,
        last_anim_at: now,
        last_frame_at: now,
        last_left_press: None,
        last_mouse: None,
        orbit,
        paused: false,
        pinned_frame: None,
        renderer,
        resources,
        selected_tab: ProfilerTab::Flame,
        sort_stats: FrameStats::new(),
        surface,
        surface_config,
        window,
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() || self.gaussians.is_none() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("gsplat-viewer")
            .with_inner_size(LogicalSize::new(1280, 720));
        #[cfg(target_arch = "wasm32")]
        let attrs = {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;
            let canvas = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("gsplat-canvas"))
                .and_then(|c| c.dyn_into::<web_sys::HtmlCanvasElement>().ok());
            // Don't preventDefault on every input — that swallows the browser's
            // shortcuts (Cmd+Shift+I for DevTools, etc.). We still receive all
            // events through winit; we just let the browser act on ones we
            // don't consume.
            attrs.with_canvas(canvas).with_prevent_default(false)
        };
        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        let gaussians = self.gaussians.take().unwrap();
        let sh_rot_inv = self.sh_rot_inv;
        let io_seed = self.io_seed.clone();
        let bench = self.bench;
        let init_scale = self.init_scale;

        #[cfg(not(target_arch = "wasm32"))]
        {
            let state = pollster::block_on(build_state(
                window, gaussians, sh_rot_inv, io_seed, bench, init_scale,
            ));
            self.state = Some(state);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending.clone();
            let win_for_redraw = window.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let state =
                    build_state(window, gaussians, sh_rot_inv, io_seed, bench, init_scale).await;
                *slot.borrow_mut() = Some(state);
                win_for_redraw.request_redraw();
            });
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        self.promote_pending();
        let Some(state) = self.state.as_mut() else {
            return;
        };

        // Intercept TAB + arrow keys before egui (egui-winit swallows TAB/arrows for
        // focus navigation and widget control). One-shot shortcuts (TAB, P, tab
        // cycling) only fire on the initial press; arrow-key pan honors key repeat.
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    state: ElementState::Pressed,
                    physical_key: PhysicalKey::Code(code),
                    repeat,
                    ..
                },
            ..
        } = &event
        {
            let is_repeat = *repeat;
            let mut handled = true;
            match code {
                KeyCode::Tab if !is_repeat => state.expanded = !state.expanded,
                KeyCode::ArrowLeft if state.expanded && !is_repeat => {
                    state.selected_tab = state.selected_tab.cycle(-1);
                }
                KeyCode::ArrowRight if state.expanded && !is_repeat => {
                    state.selected_tab = state.selected_tab.cycle(1);
                }
                KeyCode::KeyP if state.expanded && !is_repeat => state.paused = !state.paused,
                // Camera-relative fly controls (viser-style): forward/back via
                // W/S/↑/↓, strafe via A/D/←/→, vertical (world-axis) via Q/E.
                // Honors key repeat so holding the key keeps moving at the OS
                // repeat rate.
                KeyCode::KeyW | KeyCode::ArrowUp if !state.expanded => {
                    state.orbit.fly(1.0, 0.0, 0.0);
                }
                KeyCode::KeyS | KeyCode::ArrowDown if !state.expanded => {
                    state.orbit.fly(-1.0, 0.0, 0.0);
                }
                KeyCode::KeyA | KeyCode::ArrowLeft if !state.expanded => {
                    state.orbit.fly(0.0, -1.0, 0.0);
                }
                KeyCode::KeyD | KeyCode::ArrowRight if !state.expanded => {
                    state.orbit.fly(0.0, 1.0, 0.0);
                }
                KeyCode::KeyE if !state.expanded => state.orbit.fly(0.0, 0.0, 1.0),
                KeyCode::KeyQ if !state.expanded => state.orbit.fly(0.0, 0.0, -1.0),
                // Rotation cluster (right-hand keys, mirroring WASD/QE on the
                // left). Each press is one `ROT_STEP_RAD` increment; key repeat
                // gives continuous rotation. Signs are chosen so pressing in a
                // direction makes the scene appear to move in that direction.
                //
                //   PITCH (look up / down):   I = up,    K = down
                //   YAW   (look left / right):J = left,  L = right
                //   ROLL  (bank L / R):       U = left,  O = right
                KeyCode::KeyI if !state.expanded => state.orbit.pitch -= ROT_STEP_RAD,
                KeyCode::KeyK if !state.expanded => state.orbit.pitch += ROT_STEP_RAD,
                KeyCode::KeyJ if !state.expanded => state.orbit.yaw += ROT_STEP_RAD,
                KeyCode::KeyL if !state.expanded => state.orbit.yaw -= ROT_STEP_RAD,
                KeyCode::KeyU if !state.expanded => state.orbit.roll -= ROT_STEP_RAD,
                KeyCode::KeyO if !state.expanded => state.orbit.roll += ROT_STEP_RAD,
                _other => handled = false,
            }
            if handled {
                state.window.request_redraw();
                return;
            }
        }

        let egui_response = state
            .egui_state
            .on_window_event(state.window.as_ref(), &event);
        if egui_response.repaint {
            state.window.request_redraw();
        }
        if egui_response.consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                state.surface_config.width = size.width;
                state.surface_config.height = size.height;
                state
                    .surface
                    .configure(state.renderer.device(), &state.surface_config);
                state.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                // Two presses within 400 ms = double-click → reset to the
                // initial orbit. egui's consumed-event check earlier in the
                // function suppresses this when the click hits a widget.
                let now = Instant::now();
                let double_click = state
                    .last_left_press
                    .is_some_and(|t| now.duration_since(t).as_secs_f32() < 0.4);
                if double_click {
                    state.orbit = state.initial_orbit;
                    state.last_left_press = None;
                    state.drag = false;
                } else {
                    state.last_left_press = Some(now);
                    state.drag = true;
                }
                state.last_mouse = None;
                state.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                state.drag = false;
                state.last_mouse = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x, position.y);
                if state.drag
                    && let Some((px, py)) = state.last_mouse
                {
                    let dx = (x - px) as f32;
                    let dy = (y - py) as f32;
                    state.orbit.yaw -= dx * 0.005;
                    state.orbit.pitch += dy * 0.005;
                    state.window.request_redraw();
                }
                state.last_mouse = Some((x, y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                state.orbit.radius *= (-scroll * 0.1).exp();
                state.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                redraw(state);
                state.window.request_redraw();
            }
            _unhandled => {}
        }
    }
}

fn redraw(state: &mut State) {
    let frame_start = Instant::now();
    let dt_ns = frame_start
        .saturating_duration_since(state.last_frame_at)
        .as_nanos() as u64;
    if dt_ns > 0 {
        state.frame_stats.record_ns(dt_ns);
    }
    state.last_frame_at = frame_start;

    // Bench mode: drive `orbit.yaw` deterministically before camera is
    // sampled, so the timed frames render a known trajectory. Yaw sweeps
    // a full 2π across the *timed* range (warmup frames sit at the
    // initial yaw to give pipelines / browser compositor time to settle).
    if let Some(bench) = state.bench.as_mut()
        && !bench.done
    {
        let warmup = bench.spec.warmup;
        let timed = bench.spec.timed.max(1);
        if bench.frame_idx >= warmup {
            let t = (bench.frame_idx - warmup) as f32 / timed as f32;
            state.orbit.yaw = bench.initial_yaw + t * std::f32::consts::TAU;
        }
    }

    // Slide animation: exponential ease toward target (open=1, closed=0).
    let dt_anim = frame_start
        .saturating_duration_since(state.last_anim_at)
        .as_secs_f32();
    state.last_anim_at = frame_start;
    let target = if state.expanded { 1.0 } else { 0.0 };
    let speed = 10.0;
    state.expansion_t += (target - state.expansion_t) * (1.0 - (-speed * dt_anim).exp());
    state.expansion_t = state.expansion_t.clamp(0.0, 1.0);

    let frame = match state.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
            state
                .surface
                .configure(state.renderer.device(), &state.surface_config);
            return;
        }
        wgpu::CurrentSurfaceTexture::Validation => panic!("surface validation"),
    };
    let view = frame
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    let (w, h) = (state.surface_config.width, state.surface_config.height);
    let camera = state.orbit.camera(w as f32 / h as f32);

    // Adaptive foveated culling: zero when looking at the full scene,
    // ramps to 1 as user zooms inside. Cheap per-frame state update on
    // the cached SplatsResources.
    state.foveated_strength = foveated_strength_for_zoom(state.orbit.radius, state.bbox_diag);
    state.resources.set_foveated_strength(state.foveated_strength);

    let sort_start = Instant::now();
    let timings = state
        .renderer
        .render_splats_to_view(&view, &state.resources, &camera, (w, h));
    let render_total_ns = sort_start.elapsed().as_nanos() as u64;
    state.sort_stats.record_ns(render_total_ns);

    if !state.paused {
        state.flame.tick();
        let record = FrameRecord {
            encode_ms: timings.encode_ns as f64 / 1e6,
            frame_ms: (dt_ns.max(1)) as f64 / 1e6,
            sh_degree: state.gaussians.sh_degree.get(),
            sort_ms: timings.sort_ns as f64 / 1e6,
            submit_ms: timings.submit_ns as f64 / 1e6,
            visible: timings.visible_count,
        };
        if state.frame_history.len() >= FRAME_HISTORY_LEN {
            state.frame_history.pop_front();
            if let Some(idx) = state.pinned_frame {
                state.pinned_frame = idx.checked_sub(1);
            }
        }
        state.frame_history.push_back(record);
    }

    // Bench mode: record timed-range frames + emit stats once we hit the
    // target count. We sample `render_total_ns` (CPU wall-time around
    // `render_splats_to_view`) since that captures both the encode + the
    // synchronous part of submit; vsync gating shows up only in
    // `frame_ms`, which the egui sidebar already exposes.
    if let Some(bench) = state.bench.as_mut()
        && !bench.done
    {
        let warmup = bench.spec.warmup;
        let timed = bench.spec.timed;
        if bench.frame_idx >= warmup && bench.frame_idx < warmup + timed {
            bench.samples.push(BenchSample {
                total_ms: render_total_ns as f64 / 1e6,
                sort_ms: timings.sort_ns as f64 / 1e6,
                encode_ms: timings.encode_ns as f64 / 1e6,
                submit_ms: timings.submit_ns as f64 / 1e6,
                visible: timings.visible_count,
            });
        }
        bench.frame_idx += 1;
        if bench.frame_idx >= warmup + timed {
            emit_bench_results(bench);
            bench.done = true;
        }
    }

    let raw_input = state.egui_state.take_egui_input(state.window.as_ref());
    let full_output = state.egui_ctx.clone().run_ui(raw_input, |ui| {
        build_ui(ui, state);
    });
    state
        .egui_state
        .handle_platform_output(state.window.as_ref(), full_output.platform_output);
    let primitives = state
        .egui_ctx
        .tessellate(full_output.shapes, full_output.pixels_per_point);
    let screen_descriptor = ScreenDescriptor {
        size_in_pixels: [w, h],
        pixels_per_point: state.window.scale_factor() as f32,
    };
    for (id, image_delta) in &full_output.textures_delta.set {
        state.egui_renderer.update_texture(
            state.renderer.device(),
            state.renderer.queue(),
            *id,
            image_delta,
        );
    }
    let mut encoder =
        state
            .renderer
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("egui"),
            });
    state.egui_renderer.update_buffers(
        state.renderer.device(),
        state.renderer.queue(),
        &mut encoder,
        &primitives,
        &screen_descriptor,
    );
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui.pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        state
            .egui_renderer
            .render(&mut pass.forget_lifetime(), &primitives, &screen_descriptor);
    }
    for id in &full_output.textures_delta.free {
        state.egui_renderer.free_texture(id);
    }
    state
        .renderer
        .queue()
        .submit(std::iter::once(encoder.finish()));
    frame.present();
}

fn build_ui(ui: &mut egui::Ui, state: &mut State) {
    let fps = if state.frame_stats.count() > 0 {
        1e9 / state.frame_stats.mean_ns().max(1.0)
    } else {
        0.0
    };
    let frame_ms = state.frame_stats.mean_ns() / 1e6;

    egui::Panel::bottom("hud").show_inside(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("{fps:5.1} FPS")).strong());
            ui.label(format!("frame {frame_ms:5.2} ms"));
            ui.label(format!(
                "splats {:.2}M",
                state.gaussians.count() as f64 / 1e6,
            ));
            ui.label(format!("sh{}", state.gaussians.sh_degree.get()));
            ui.label(format!(
                "yaw {:+.1}° pitch {:+.1}° r {:.2}",
                state.orbit.yaw.to_degrees(),
                state.orbit.pitch.to_degrees(),
                state.orbit.radius,
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    "TAB · WASD fwd/strafe · QE up/dn · IK pitch · JL yaw · UO roll · 2×click reset",
                );
            });
        });
    });

    if state.expansion_t > 0.001 {
        let max_h = ui.ctx().content_rect().height() * 0.45;
        // Smoothstep for nicer easing of the visible height.
        let t = state.expansion_t * state.expansion_t * (3.0 - 2.0 * state.expansion_t);
        let panel_h = t * max_h;
        egui::Panel::bottom("profiler")
            .resizable(false)
            .exact_size(panel_h)
            .show_inside(ui, |ui| {
                ui.set_clip_rect(ui.max_rect());
                tabs_bar(ui, state);
                ui.separator();
                tab_content(ui, state);
            });
    }
}

fn tabs_bar(ui: &mut egui::Ui, state: &mut State) {
    ui.horizontal(|ui| {
        for tab in ProfilerTab::ORDER {
            let selected = state.selected_tab == tab;
            if ui.selectable_label(selected, tab.label()).clicked() {
                state.selected_tab = tab;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label("←/→ tabs · TAB close");
        });
    });
}

fn tab_content(ui: &mut egui::Ui, state: &mut State) {
    match state.selected_tab {
        ProfilerTab::Flame => {
            vantage::viz::show(ui, &mut state.flame, &state.frame_history, METRICS)
        }
        ProfilerTab::Performance => perf_tab(ui, state),
        ProfilerTab::Io => io_tab(ui, state),
        ProfilerTab::Camera => camera_tab(ui, state),
    }
}

fn io_tab(ui: &mut egui::Ui, state: &mut State) {
    let io = &state.io_timings;
    ui.label(egui::RichText::new("Scene load / startup IO").strong());
    ui.add_space(4.0);
    let row = |ui: &mut egui::Ui, k: &str, v: String| {
        ui.horizontal(|ui| {
            ui.label(format!("{k:<24}"));
            ui.label(egui::RichText::new(v).monospace());
        });
    };
    if let Some(b) = io.scene_file_bytes {
        row(ui, "scene_file_mb", format!("{:.2}", b as f64 / (1024.0 * 1024.0)));
    } else {
        row(ui, "scene_file_mb", "—".into());
    }
    match (io.fetch_ms, io.fetch_mb_per_s()) {
        (Some(ms), Some(mbps)) => row(ui, "fetch_ms", format!("{ms:.1} ({mbps:.1} MB/s)")),
        (Some(ms), None) => row(ui, "fetch_ms", format!("{ms:.1}")),
        (None, _) => row(ui, "fetch_ms", "— (native, no fetch)".into()),
    }
    if let Some(ms) = io.parse_ms {
        row(ui, "parse_ms", format!("{ms:.1}"));
    } else {
        row(ui, "parse_ms", "—".into());
    }
    if let Some(ms) = io.renderer_init_ms {
        row(ui, "renderer_init_ms", format!("{ms:.1}"));
    }
    if let Some(ms) = io.build_resources_ms {
        row(ui, "build_resources_ms", format!("{ms:.1}"));
    }
    if let Some(ms) = io.time_to_first_frame_ms {
        row(ui, "time_to_first_frame_ms", format!("{ms:.1}"));
    }
    ui.add_space(8.0);
    ui.label(
        egui::RichText::new(
            "fetch / parse are populated only on the web build (gsplat-web); native is launched with already-parsed scenes by gsplat-serve.",
        )
        .small()
        .color(egui::Color32::GRAY),
    );
}

fn perf_tab(ui: &mut egui::Ui, state: &mut State) {
    let fps = if state.frame_stats.count() > 0 {
        1e9 / state.frame_stats.mean_ns().max(1.0)
    } else {
        0.0
    };

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.heading(format!("{fps:.1} FPS"));
            ui.add_space(12.0);
            ui.label(egui::RichText::new("● 60+").color(health_color(0.0)));
            ui.label(egui::RichText::new("● 30–60").color(health_color(20.0)));
            ui.label(egui::RichText::new("● <30").color(health_color(40.0)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("reset stats").clicked() {
                    state.frame_stats.clear();
                    state.sort_stats.clear();
                    state.frame_history.clear();
                    state.pinned_frame = None;
                }
                let pause_label = if state.paused { "▶ resume (P)" } else { "⏸ pause (P)" };
                if ui.button(pause_label).clicked() {
                    state.paused = !state.paused;
                }
            });
        });
        ui.add_space(2.0);

        // Per-frame health bars. Click any bar to pin it for inspection.
        ui.label(egui::RichText::new("Frame timeline · click a bar to inspect").strong());
        frame_bars(ui, state);

        if let Some(idx) = state.pinned_frame
            && let Some(rec) = state.frame_history.get(idx)
        {
            let from_end = state.frame_history.len().saturating_sub(idx + 1);
            ui.colored_label(
                health_color(rec.frame_ms),
                format!(
                    "frame -{from_end:3}  total {:6.2} ms   sort {:5.2} ms   encode {:5.2} ms   submit {:5.2} ms",
                    rec.frame_ms, rec.sort_ms, rec.encode_ms, rec.submit_ms,
                ),
            );
        } else if let Some(rec) = state.frame_history.back() {
            ui.label(format!(
                "latest:      total {:6.2} ms   sort {:5.2} ms   encode {:5.2} ms   submit {:5.2} ms",
                rec.frame_ms, rec.sort_ms, rec.encode_ms, rec.submit_ms,
            ));
        }
        ui.separator();

        // Tracks: main thread vs sort workers.
        ui.label(egui::RichText::new("Thread tracks (last frame)").strong());
        let latest = state.frame_history.back().copied();
        let (sort_ms, main_ms) = match latest {
            Some(r) => (r.sort_ms, r.encode_ms + r.submit_ms),
            None => (0.0, 0.0),
        };
        track_row(ui, "main (encode+submit)", main_ms);
        track_row(ui, "rayon workers (sort)", sort_ms);
        ui.add_space(4.0);

        ui.label(egui::RichText::new("Memory").strong());
        if let Some(rss) = vantage::current_memory_bytes() {
            ui.label(format!("process RSS:    {:7.1} MB", rss as f64 / 1e6));
        }
        let gauss_bytes = state.gaussians.count() as f64 * 64.0;
        let sh_rest_bytes = state.gaussians.count() as f64 * 180.0;
        ui.label(format!(
            "gaussians:      {:7.1} MB  ({} × 64 B)",
            gauss_bytes / 1e6,
            state.gaussians.count(),
        ));
        ui.label(format!(
            "sh_rest buffer: {:7.1} MB  ({} × 45 × 4)",
            sh_rest_bytes / 1e6,
            state.gaussians.count(),
        ));
        ui.label(format!(
            "approx GPU res: {:7.1} MB",
            (gauss_bytes + sh_rest_bytes) / 1e6,
        ));
        ui.add_space(4.0);

        ui.label(egui::RichText::new("Scene").strong());
        ui.label(format!(
            "splats: {:.2}M   sh degree: {}   viewport: {} × {}",
            state.gaussians.count() as f64 / 1e6,
            state.gaussians.sh_degree.get(),
            state.surface_config.width,
            state.surface_config.height,
        ));
    });
}

fn frame_bars(ui: &mut egui::Ui, state: &mut State) {
    let desired = egui::vec2(ui.available_width().min(800.0), 90.0);
    let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, egui::Color32::from_gray(18));

    let n = state.frame_history.len();
    if n == 0 {
        return;
    }
    let slot_w = rect.width() / FRAME_HISTORY_LEN as f32;
    let bar_w = (slot_w - 1.0).max(1.0);
    let y_max = MS_BUDGET as f32 * 1.5;

    // 60 FPS guideline.
    let y_60 = rect.bottom() - rect.height() * (MS_GOOD as f32 / y_max);
    painter.line_segment(
        [
            egui::pos2(rect.left(), y_60),
            egui::pos2(rect.right(), y_60),
        ],
        egui::Stroke::new(1.0, egui::Color32::from_rgb(46, 204, 113)),
    );
    let y_30 = rect.bottom() - rect.height() * (MS_BUDGET as f32 / y_max);
    painter.line_segment(
        [
            egui::pos2(rect.left(), y_30),
            egui::pos2(rect.right(), y_30),
        ],
        egui::Stroke::new(1.0, egui::Color32::from_rgb(231, 76, 60)),
    );

    let base_x = rect.right() - (n as f32) * slot_w;
    for (i, rec) in state.frame_history.iter().enumerate() {
        let x = base_x + (i as f32) * slot_w;
        let h = (rec.frame_ms as f32 / y_max).clamp(0.02, 1.0) * rect.height();
        let bar = egui::Rect::from_min_max(
            egui::pos2(x, rect.bottom() - h),
            egui::pos2(x + bar_w, rect.bottom()),
        );
        painter.rect_filled(bar, 0.0, health_color(rec.frame_ms));
    }

    if let Some(idx) = state.pinned_frame
        && idx < n
    {
        let x = base_x + (idx as f32) * slot_w + bar_w * 0.5;
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            egui::Stroke::new(1.5, egui::Color32::WHITE),
        );
    }

    if let Some(pos) = response.hover_pos() {
        let rel = (pos.x - base_x) / slot_w;
        if rel >= 0.0 && (rel as usize) < n {
            let idx = rel as usize;
            let x = base_x + (idx as f32) * slot_w + bar_w * 0.5;
            painter.line_segment(
                [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                egui::Stroke::new(1.0, egui::Color32::from_gray(200)),
            );
            if response.clicked() {
                state.pinned_frame = Some(idx);
                state.paused = true;
            }
        }
    }
}

fn track_row(ui: &mut egui::Ui, label: &str, ms: f64) {
    ui.horizontal(|ui| {
        ui.set_min_width(180.0);
        ui.label(label);
        let progress = (ms / MS_BUDGET).clamp(0.0, 1.0) as f32;
        ui.add_sized(
            [220.0, 14.0],
            egui::ProgressBar::new(progress).fill(egui::Color32::from_rgb(100, 149, 237)),
        );
        ui.label(format!("{ms:6.3} ms"));
    });
}

fn camera_tab(ui: &mut egui::Ui, state: &State) {
    ui.heading("Camera");
    ui.label(format!(
        "yaw:    {:+.3} rad  ({:+.2}°)",
        state.orbit.yaw,
        state.orbit.yaw.to_degrees(),
    ));
    ui.label(format!(
        "pitch:  {:+.3} rad  ({:+.2}°)",
        state.orbit.pitch,
        state.orbit.pitch.to_degrees(),
    ));
    ui.label(format!(
        "roll:   {:+.3} rad  ({:+.2}°)",
        state.orbit.roll,
        state.orbit.roll.to_degrees(),
    ));
    ui.label(format!("radius: {:.4}", state.orbit.radius));
    ui.label(format!(
        "target: ({:.3}, {:.3}, {:.3})",
        state.orbit.target.x, state.orbit.target.y, state.orbit.target.z,
    ));
    ui.label(format!("fov_y:  {:.1}°", state.orbit.fov_y.to_degrees()));
    ui.label(format!("near:   {:.4}", state.orbit.near));
    ui.label(format!("far:    {:.4}", state.orbit.far));
    ui.add_space(4.0);
    ui.label(egui::RichText::new("Adaptive cull").strong());
    let zoom_ratio = if state.bbox_diag > 0.0 {
        state.bbox_diag / state.orbit.radius
    } else {
        0.0
    };
    ui.label(format!(
        "bbox_diag / radius:  {:.2}×  (1.0 = scene-fit; >1 = zoomed in)",
        zoom_ratio,
    ));
    ui.label(format!(
        "foveated_strength:   {:.2}  (0 = uniform, 1 = max periphery cull)",
        state.foveated_strength,
    ));
}
