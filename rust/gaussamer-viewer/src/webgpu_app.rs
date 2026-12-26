use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use web_time::Instant;

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiState;
use gaussamer_render::{Bbox, Camera, CullResult, Renderer, SplatsResources};
use gaussamer_types::Gaussians;
use glam::{Mat4, Vec3};
use vor::FrameStats;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    ElementState, KeyEvent, MouseButton, MouseScrollDelta, Touch, TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

pub use crate::io_timings::IoTimings;

#[cfg(not(target_arch = "wasm32"))]
pub mod listen;

mod adaptive_lod;
mod axis_indicator;
mod io_timings;

use adaptive_lod::AdaptiveLod;

/// A queued scene refinement applied by the viewer's redraw.
pub enum SceneOp {
    /// Replace the whole scene and frame the camera on it.
    Open(Gaussians),
    /// Replace the whole scene — full rebuild (or fast SH-rest-only swap
    /// when only SH-rest changed). Used by the NGSP streaming swaps.
    Replace(Gaussians),
    /// Rebuild resources with the given capacity target, seeded with the
    /// given gaussians. Used by the progressive path's first tier so the
    /// viewer can be launched with a 1-splat placeholder up front (the
    /// window, WebGPU device and egui / TAB profiler come up while the scene
    /// is still being fetched) and then re-sized correctly when tier 0
    /// arrives with the real `num_points`.
    ReplaceWithCapacity {
        gaussians: Gaussians,
        capacity: usize,
    },
    /// Append a progressive tier's splats to the tail of capacity-built
    /// resources — cheap incremental GPU upload, no rebuild.
    AppendTier(Gaussians),
}

/// FIFO queue the launcher writes to and the viewer's per-frame redraw
/// drains one [`SceneOp`] at a time, in push order — order matters since
/// each op layers on the previous (rotation swap → SH-rest swap; tier →
/// tier). `capacity` is `Some` for progressive loads, telling the viewer
/// to pre-size GPU buffers for the full splat count so tiers append.
///
/// On wasm the producer and consumer share one thread (the
/// `wasm_bindgen_futures::spawn_local` task and the `winit` event
/// loop), but the type is still `Send` so the same shape works on
/// native if a future caller decides to stream there too.
#[derive(Clone, Default)]
pub struct SceneUpdate {
    inner: Arc<Mutex<VecDeque<SceneOp>>>,
    /// Splat capacity to pre-size GPU buffers for, when the viewer should
    /// build incrementally (progressive). `None` → build sized to the
    /// initial scene (the eager / NGSP-swap path).
    capacity: Option<usize>,
}

impl SceneUpdate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct for incremental (progressive) loading: GPU buffers are
    /// pre-sized for `capacity` splats and grown by [`SceneOp::AppendTier`].
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VecDeque::new())),
            capacity: Some(capacity),
        }
    }

    pub const fn capacity(&self) -> Option<usize> {
        self.capacity
    }

    /// Enqueue an op for the viewer to apply on a later frame, in push order.
    pub fn push(&self, op: SceneOp) {
        self.inner.lock().unwrap().push_back(op);
    }

    pub fn take(&self) -> Option<SceneOp> {
        self.inner.lock().unwrap().pop_front()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ControlFrame {
    Camera,
    Standard,
}

impl ControlFrame {
    const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera",
            Self::Standard => "Standard",
        }
    }

    const fn toggle(self) -> Self {
        match self {
            Self::Camera => Self::Standard,
            Self::Standard => Self::Camera,
        }
    }
}

#[derive(Clone, Copy)]
struct Orbit {
    far: f32,
    fov_y: f32,
    near: f32,
    pitch: f32,
    radius: f32,
    /// Roll angle in radians, applied to the camera's up vector around the
    /// view axis. 0 = up aligned with world-Z-derived up (standard orbit).
    roll: f32,
    target: Vec3,
    yaw: f32,
}

impl Orbit {
    /// Build the load-time orbit. `camera` is the optional sidecar
    /// override: any of its `Option` fields supplied → that value
    /// wins. Anything left as `None` → bbox-derived default (radius =
    /// `diag · 1.5`, yaw/pitch/roll = 0, target = `bbox.center()`).
    /// Authors typically only fill `radius` to tighten the framing
    /// on scenes where `bbox_diag` is inflated by outlier splats.
    fn from_bbox(bbox: &Bbox, camera: Option<gaussamer_io::CameraPose>) -> Self {
        let diag = bbox.diag();
        let cam = camera.unwrap_or_default();
        let radius = cam.radius.unwrap_or(diag * 1.5);
        let yaw = cam.yaw_deg.unwrap_or(0.0).to_radians();
        let pitch = cam.pitch_deg.unwrap_or(0.0).to_radians();
        let roll = cam.roll_deg.unwrap_or(0.0).to_radians();
        let fov_y = cam.fov_y_deg.unwrap_or(60.0).to_radians();
        let target = cam.target.unwrap_or_else(|| bbox.center());
        Self {
            far: diag * 100.0,
            fov_y,
            near: diag * 0.01,
            pitch,
            radius,
            roll,
            target,
            yaw,
        }
    }

    fn camera(&self, aspect: f32) -> Camera {
        let (forward, _right, up) = self.local_basis();
        let eye = self.target - forward * self.radius;
        let fov_y = if aspect < 1.0 {
            2.0 * ((self.fov_y * 0.5).tan() / aspect).atan()
        } else {
            self.fov_y
        };
        Camera::look_at(eye, self.target, up, fov_y, aspect, self.near, self.far)
    }

    /// Camera-local orthonormal basis (Z-up standard frame).
    ///
    /// Returns `(forward, right, up)` with roll applied. Yaw orbits in
    /// XY, pitch tilts toward +Z. At yaw=0, pitch=0 the eye sits at +X
    /// from target, looking along -X.
    fn local_basis(&self) -> (Vec3, Vec3, Vec3) {
        let dir_e_from_t = Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
        );
        let forward = -dir_e_from_t;
        let side = Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0);
        let up_unrolled = dir_e_from_t.cross(side);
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

    /// Translate the orbit rig along the standard (world) frame axes.
    /// W/S = +/-Y, A/D = -/+X, Q/E = -/+Z. Step scales with radius.
    fn fly_standard(&mut self, x: f32, y: f32, z: f32) {
        let step = self.radius * 0.05;
        self.target += Vec3::new(x, y, z) * step;
    }

    /// Pan the orbit target in the camera's screen plane (right/up), keeping
    /// depth unchanged. Used by right-drag and shift+scroll.
    fn pan(&mut self, right_px: f32, up_px: f32) {
        let (_, r, u) = self.local_basis();
        let scale = self.radius * 0.002;
        self.target += (r * right_px + u * up_px) * scale;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProfilerTab {
    Camera,
    Performance,
}

impl ProfilerTab {
    // Display order (intentionally NOT alphabetical).
    const ORDER: [Self; 2] = [Self::Performance, Self::Camera];

    const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera",
            Self::Performance => "Performance",
        }
    }

    fn cycle(self, delta: i32) -> Self {
        let n = Self::ORDER.len() as i32;
        let i = Self::ORDER.iter().position(|t| *t == self).unwrap() as i32;
        Self::ORDER[((i + delta).rem_euclid(n)) as usize]
    }
}

/// Headless benchmark mode for the web viewer. Mirrors the native
/// `gaussamer-bench` Orbit trajectory: yaw sweeps a full 2π over the timed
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
    /// matches `gaussamer-bench`'s Orbit (starts at the "natural" view).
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
    let total: Vec<f64> = bench.samples.iter().map(|s| s.total_ms).collect();
    let mut sort: Vec<f64> = bench.samples.iter().map(|s| s.sort_ms).collect();
    let mut encode: Vec<f64> = bench.samples.iter().map(|s| s.encode_ms).collect();
    let mut submit: Vec<f64> = bench.samples.iter().map(|s| s.submit_ms).collect();
    let visible_avg = bench.samples.iter().map(|s| s.visible as u64).sum::<u64>() / n as u64;

    let p50 = percentile(&mut total.clone(), 0.50);
    let p95 = percentile(&mut total.clone(), 0.95);
    let p99 = percentile(&mut total.clone(), 0.99);
    let mean = total.iter().sum::<f64>() / n as f64;
    let sort_p50 = percentile(&mut sort, 0.50);
    let encode_p50 = percentile(&mut encode, 0.50);
    let submit_p50 = percentile(&mut submit, 0.50);

    // Log each metric on its own line so a Playwright/console-capture
    // harness can grep them cleanly. Match the native gaussamer-bench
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

/// Auto-orbit angular rate (`R` toggle): ~0.5 rad/s → a full revolution in
/// ~12.6 s.
const AUTO_SPIN_RAD_PER_S: f32 = 0.5;

/// Minimum wall-clock gap between rendered frames during auto-spin, capping
/// it to ~60 fps. On a 120 Hz (ProMotion) display, free-running the redraw
/// loop at the native rAF rate presents on an uneven mix of vsync slots
/// (e.g. an 81 fps average = frames bouncing between the 8.3 ms and 16.7 ms
/// slots), which reads as judder even though the average is high. Rendering
/// on a fixed ~16.7 ms cadence locks presentation to a clean vsync divisor
/// (every 2nd refresh at 120 Hz, every refresh at 60 Hz). `AUTO_SPIN_RAD_PER_S`
/// is dt-based, so the rotation speed is unchanged. 1/70 s (~14.3 ms) leaves
/// tolerance so the eligible rAF is the ~16.7 ms one, not the 8.3 ms one.
const AUTO_SPIN_MIN_FRAME_S: f32 = 1.0 / 70.0;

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

/// Per-frame workload signals — app-specific metrics that go
/// alongside vor's automatic system row (frame_ms / memory_mb /
/// io_*). The `frame_ms` field stays for the existing perf_tab; the
/// Flame tab reads frame timing from vor instead.
#[derive(Clone, Copy)]
struct FrameRecord {
    encode_ms: f64,
    sh_degree: u8,
    sort_ms: f64,
    submit_ms: f64,
    visible: u32,
}

const FRAME_HISTORY_LEN: usize = 256;

const METRICS: &[vor::viz::Metric<FrameRecord>] = &[
    vor::viz::Metric::new("sort_ms", sort_ms_of, "ms"),
    vor::viz::Metric::new("encode_ms", encode_ms_of, "ms"),
    vor::viz::Metric::new("submit_ms", submit_ms_of, "ms"),
    vor::viz::Metric::new("visible", visible_of, "splats").as_integer(),
    vor::viz::Metric::new("sh_degree", sh_degree_of, "").as_integer(),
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
    /// Runtime frame-budget controller. `Some` ⇒ the controller owns the
    /// prefix-LOD fraction and steps it to hold ~60 fps; `None` ⇒ LOD is
    /// static (native default off, or a `?lod=` / `?adapt=0` web opt-out).
    adaptive_lod: Option<AdaptiveLod>,
    /// Robust-bbox diagonal captured at scene load; reference for the
    /// adaptive foveated-strength ramp (engage as user zooms inside the
    /// scene).
    bbox_diag: f32,
    /// Continuous horizontal auto-orbit: when on, `redraw` advances
    /// `orbit.yaw` each frame at the current pitch + radius about
    /// `orbit.target`, keeping the object centred. Toggled with `R`.
    auto_spin: bool,
    control_frame: ControlFrame,
    drag: bool,
    right_drag: bool,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    egui_state: EguiState,
    expanded: bool,
    expansion_t: f32,
    /// Last value set on `resources.foveated_strength`; rendered in HUD.
    foveated_strength: f32,
    frame_history: VecDeque<FrameRecord>,
    last_cull: Option<CullResult>,
    last_cull_importance: f32,
    last_cull_view: Option<Mat4>,
    last_visible: u32,
    frame_stats: FrameStats,
    pending_cull: Option<std::sync::mpsc::Receiver<CullResult>>,
    gaussians: Gaussians,
    /// Wall-time measurements captured during `App::resumed` — surfaced in
    /// the IO tab so users can see where startup time went.
    io_timings: IoTimings,
    /// Headless bench driver. `Some` from scene-load until the timed
    /// frames finish + we emit the `bench.*` console log; then `None`.
    bench: Option<BenchState>,
    flame: vor::viz::PanelState,
    /// Initial orbit at scene load — restored on double-click.
    initial_orbit: Orbit,
    last_anim_at: Instant,
    last_frame_at: Instant,
    /// Timestamp of the last frame we actually rendered under auto-spin
    /// pacing. Distinct from `last_frame_at` (which records every presented
    /// frame for the FPS readout) — this one only advances on rendered
    /// frames and gates the 60 fps auto-spin cap.
    last_spin_render_at: Instant,
    last_motion_at: Option<Instant>,
    /// Timestamp of the most recent left mouse press. Two presses within
    /// the double-click window reset the orbit to `initial_orbit`.
    last_left_press: Option<Instant>,
    last_mouse: Option<(f64, f64)>,
    /// ID of the first active touch contact used for orbit drag. Cleared on
    /// lift; subsequent fingers are ignored so two-finger gestures don't jerk.
    primary_touch: Option<u64>,
    /// Live keyboard modifier state (for Ctrl+click to set the orbit pivot).
    modifiers: ModifiersState,
    /// Window fully hidden (minimized / other space / covered). While
    /// set, the continuous redraw loop is parked so a backgrounded
    /// window neither burns CPU nor records bogus frame timings.
    occluded: bool,
    orbit: Orbit,
    /// Streaming launchers push a fresh `Gaussians` here when SH-rest
    /// (or any other update) finishes decoding. [`redraw`] drains the
    /// slot once per frame and rebuilds [`Self::resources`] from the
    /// new scene. `None` for the eager (non-streaming) load path.
    pending_scene: Option<SceneUpdate>,
    /// Streaming first-frame instrumentation: `false` until the first
    /// frame reaches glass, then the SH degree most recently logged via
    /// `viewer.*_frame_ms`. Drives the one-shot on-glass console markers
    /// the web streaming bench scrapes.
    #[cfg(target_arch = "wasm32")]
    motion_render: Option<MotionRender>,
    #[cfg(target_arch = "wasm32")]
    presented_first: bool,
    #[cfg(target_arch = "wasm32")]
    presented_sh_degree: u8,
    /// Inverse of the scene transform applied at load time. Cached so
    /// the renderer's `sh_rot_inv` can be re-set when [`pending_scene`]
    /// swaps in a new `Gaussians`.
    sh_rot_inv: Mat4,
    /// Total backing-pixel budget (absolute pixels) the render surface is
    /// capped to, honored on every (re)configure. `None` renders at the
    /// full winit physical size.
    render_px_budget: Option<f32>,
    /// Uniform downscale applied to the physical size to meet
    /// [`Self::render_px_budget`] (`1.0` when uncapped). Multiplies egui's
    /// render-target pixels_per_point so the HUD tessellates into the
    /// scaled surface at the correct scale.
    render_scale: f32,
    renderer: Renderer,
    resources: SplatsResources,
    selected_tab: ProfilerTab,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
}

#[cfg(target_arch = "wasm32")]
struct MotionRender {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
    width: u32,
    height: u32,
}

pub struct App {
    gaussians: Option<Gaussians>,
    pending: Rc<RefCell<Option<State>>>,
    /// Inverse of the scene transform applied at load time. Forwarded to the
    /// renderer so view-direction is rotated back into the SH frame.
    sh_rot_inv: Mat4,
    state: Option<State>,
    /// Pre-populated IO timings from the launcher (gaussamer-web fills in
    /// fetch/parse; gaussamer-serve / gaussamer pass empty).
    io_seed: IoTimings,
    /// `Some` when the launcher requested headless bench mode.
    bench: Option<BenchSpec>,
    /// Optional explicit load-time camera sourced from the scene's
    /// `<scene>.transform.txt` sidecar (`camera_radius` etc.).
    /// `None` → use the bbox-derived defaults in
    /// [`Orbit::from_bbox`].
    camera_pose: Option<gaussamer_io::CameraPose>,
    /// Optional shared slot for streaming updates. The launcher hands
    /// the producer-side back to its own spawned task; the viewer
    /// drains it every frame.
    pending_scene: Option<SceneUpdate>,
}

impl App {
    pub fn new(
        gaussians: Gaussians,
        sh_rot_inv: Mat4,
        io_seed: IoTimings,
        bench: Option<BenchSpec>,
        camera_pose: Option<gaussamer_io::CameraPose>,
        pending_scene: Option<SceneUpdate>,
    ) -> Self {
        Self {
            gaussians: Some(gaussians),
            pending: Rc::new(RefCell::new(None)),
            sh_rot_inv,
            state: None,
            io_seed,
            bench,
            camera_pose,
            pending_scene,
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
        let RenderTarget {
            width,
            height,
            scale,
        } = budgeted_target(
            size.width.max(1),
            size.height.max(1),
            state.render_px_budget,
        );
        state.surface_config.width = width;
        state.surface_config.height = height;
        state.render_scale = scale;
        state
            .surface
            .configure(state.renderer.device(), &state.surface_config);
        self.state = Some(state);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_app(gaussians: Gaussians, sh_rot_inv: Mat4) {
    run_app_with_options(
        gaussians,
        sh_rot_inv,
        IoTimings::default(),
        None,
        None,
        None,
    );
}

#[cfg(target_arch = "wasm32")]
pub fn run_app(gaussians: Gaussians, sh_rot_inv: Mat4) {
    run_app_with_options(
        gaussians,
        sh_rot_inv,
        IoTimings::default(),
        None,
        None,
        None,
    );
}

/// Back-compat shim: same as [`run_app_with_options`] with `bench = None`,
/// no sidecar camera pose, no streaming update channel.
pub fn run_app_with_io(gaussians: Gaussians, sh_rot_inv: Mat4, io_seed: IoTimings) {
    run_app_with_options(gaussians, sh_rot_inv, io_seed, None, None, None);
}

/// Launch the viewer with a pre-populated [`IoTimings`] from the caller
/// (e.g. gaussamer-web fills in `fetch_ms` + `parse_ms` before launching),
/// an optional [`BenchSpec`] that drives a headless fixed-orbit bench,
/// an optional [`gaussamer_io::CameraPose`] sourced from the scene's
/// sidecar (any subset of yaw/pitch/roll/radius/target-offset), and an
/// optional [`SceneUpdate`] producer the streaming load path uses to
/// push the full-quality scene once SH-rest finishes decoding (the
/// viewer launches with a partial SH-0 snapshot and the redraw loop
/// swaps in the new resources when the slot fills).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app_with_options(
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    camera_pose: Option<gaussamer_io::CameraPose>,
    pending_scene: Option<SceneUpdate>,
) {
    let event_loop = EventLoop::new().unwrap();
    let mut app = App::new(
        gaussians,
        sh_rot_inv,
        io_seed,
        bench,
        camera_pose,
        pending_scene,
    );
    event_loop.run_app(&mut app).unwrap();
}

#[cfg(target_arch = "wasm32")]
pub fn run_app_with_options(
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    camera_pose: Option<gaussamer_io::CameraPose>,
    pending_scene: Option<SceneUpdate>,
) {
    use winit::platform::web::EventLoopExtWebSys;
    let event_loop = EventLoop::new().unwrap();
    let app = App::new(
        gaussians,
        sh_rot_inv,
        io_seed,
        bench,
        camera_pose,
        pending_scene,
    );
    event_loop.spawn_app(app);
}

#[cfg(target_arch = "wasm32")]
fn boot_log(msg: &str) {
    web_sys::console::log_1(&wasm_bindgen::JsValue::from_str(&format!(
        "gaussamer: {msg}"
    )));
}

#[cfg(not(target_arch = "wasm32"))]
fn boot_log(msg: &str) {
    eprintln!("gaussamer: {msg}");
}

/// A physical surface size downscaled to fit within a pixel budget.
struct RenderTarget {
    width: u32,
    height: u32,
    scale: f32,
}

/// Downscale a physical surface size uniformly so its total backing-pixel
/// count fits within `budget_px`, preserving aspect. `None` budget → the
/// physical size unchanged (`scale == 1.0`). Never upscales.
fn budgeted_target(physical_w: u32, physical_h: u32, budget_px: Option<f32>) -> RenderTarget {
    assert!(physical_w >= 1 && physical_h >= 1);
    let scale = match budget_px {
        Some(budget) => {
            assert!(budget > 0.0);
            (budget / (physical_w as f32 * physical_h as f32))
                .sqrt()
                .min(1.0)
        }
        None => 1.0,
    };
    RenderTarget {
        width: ((physical_w as f32 * scale) as u32).max(1),
        height: ((physical_h as f32 * scale) as u32).max(1),
        scale,
    }
}

/// `?render_px=<millions>` URL-param backing-pixel budget (wasm only).
///
/// A retina-fullscreen canvas drives 8-12M fragments through the splat
/// raster; splats upscale near-losslessly, so capping the render surface
/// to a pixel budget and letting the browser CSS-stretch it back up trades
/// imperceptible sharpness for a large fragment-shading win. Absent →
/// `None` (render at full physical size).
#[cfg(target_arch = "wasm32")]
fn render_px_budget_from_query() -> Option<f32> {
    let search = web_sys::window()?.location().search().ok()?;
    let q = search.strip_prefix('?').unwrap_or(&search);
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "render_px"
        {
            let millions = v.parse::<f32>().ok()?;
            assert!(millions > 0.0);
            return Some(millions * 1.0e6);
        }
    }
    None
}

/// `?lod=<density>` URL-param override for the view-adaptive importance-prefix
/// LOD (wasm only). `lod=0` disables it (A/B against the full render); any
/// value > 0 enables it with that splats-per-pixel density. Absent → the
/// renderer's per-platform default (on, at the tuned density).
#[cfg(target_arch = "wasm32")]
fn prefix_lod_from_query() -> Option<gaussamer_render::PrefixLodParams> {
    let search = web_sys::window()?.location().search().ok()?;
    let q = search.strip_prefix('?').unwrap_or(&search);
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "lod"
        {
            let density = v.parse::<f32>().ok()?;
            assert!(density >= 0.0);
            let mut params = gaussamer_render::PrefixLodParams::web_default();
            if density == 0.0 {
                params.enabled = false;
            } else {
                params.density = density;
            }
            return Some(params);
        }
    }
    None
}

/// `?adapt=0` disables the runtime adaptive-LOD controller (wasm A/B escape),
/// falling back to the static per-platform prefix-LOD default. Any other value
/// (or absence) leaves the controller on.
#[cfg(target_arch = "wasm32")]
fn adapt_disabled_from_query() -> bool {
    let Some(window) = web_sys::window() else {
        return false;
    };
    let Ok(search) = window.location().search() else {
        return false;
    };
    let q = search.strip_prefix('?').unwrap_or(&search);
    q.split('&').any(|pair| pair == "adapt=0")
}

/// Native opt-in for the adaptive-LOD controller (`GSPLAT_ADAPT=1`). Default
/// off keeps native bench / golden runs byte-identical.
#[cfg(not(target_arch = "wasm32"))]
fn adaptive_enabled_native() -> bool {
    std::env::var("GSPLAT_ADAPT").is_ok_and(|s| s == "1")
}

async fn build_state(
    window: Arc<Window>,
    gaussians: Gaussians,
    sh_rot_inv: Mat4,
    io_seed: IoTimings,
    bench: Option<BenchSpec>,
    camera_pose: Option<gaussamer_io::CameraPose>,
    pending_scene: Option<SceneUpdate>,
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
            apply_limit_buckets: false,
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
        // The GPU radix sort's scatter pass needs ~27 KB of workgroup storage,
        // over WebGPU's 16 KB default. Ask for what the adapter offers; if it
        // can't cover the sort, the renderer falls back to the CPU cull path.
        limits.max_compute_workgroup_storage_size =
            adapter_limits.max_compute_workgroup_storage_size;
        limits
    };
    #[cfg(not(target_arch = "wasm32"))]
    let req_limits = adapter.limits();
    // The profile pipeline (used by gaussamer-bench's diagnostic frame) writes
    // counters from the vertex shader. Request the feature when available so
    // bench-via-viewer-runtimes also get profile output. WebGPU base spec
    // doesn't include VERTEX_WRITABLE_STORAGE, so the request only succeeds
    // on native / Chrome with experimental features.
    #[cfg(not(target_arch = "wasm32"))]
    let want_features = {
        let mut want = wgpu::Features::VERTEX_WRITABLE_STORAGE;
        if gaussamer_render::gpu_timestamps_requested() {
            want |= wgpu::Features::TIMESTAMP_QUERY;
        }
        want
    };
    #[cfg(target_arch = "wasm32")]
    let want_features = wgpu::Features::VERTEX_WRITABLE_STORAGE;
    let req_features = adapter.features() & want_features;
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
    #[cfg(target_arch = "wasm32")]
    let render_px_budget = render_px_budget_from_query();
    #[cfg(not(target_arch = "wasm32"))]
    let render_px_budget: Option<f32> = None;
    let RenderTarget {
        width: render_w,
        height: render_h,
        scale: render_scale,
    } = budgeted_target(size.width.max(1), size.height.max(1), render_px_budget);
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
        "surface format={format:?} alpha_mode={alpha_mode:?} physical={}x{} render={render_w}x{render_h} render_scale={render_scale:.3}",
        size.width, size.height
    ));
    // On wasm, add COPY_SRC to the swapchain usage. `RENDER_ATTACHMENT`
    // alone is enough to draw, but Safari 26.2's WebGPU compositor doesn't
    // pick up the rendered texture — the canvas stays fully transparent
    // even though every frame's texel readback shows real pixels.
    // Configuring the swapchain with COPY_SRC (which forces the driver to
    // keep the texture in a compositor-visible form) makes Safari present
    // correctly; Chrome / WebKit-trunk are unaffected by the extra bit.
    let usage = if cfg!(target_arch = "wasm32") {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT
    };
    let surface_config = wgpu::SurfaceConfiguration {
        usage,
        format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: render_w,
        height: render_h,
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
    // Progressive (`SceneUpdate::with_capacity`) pre-sizes buffers for the
    // full splat count so later tiers append into the tail without a
    // rebuild; otherwise size to the scene as-is.
    let mut resources = match pending_scene.as_ref().and_then(SceneUpdate::capacity) {
        Some(capacity) => renderer.build_splats_resources_capacity(&gaussians, capacity),
        None => renderer.build_splats_resources(&gaussians),
    };
    let build_resources_ms = build_start.elapsed().as_secs_f64() * 1e3;
    // Prefix-LOD mode. A `?lod=` pin or `?adapt=0` opt-out leaves LOD static
    // (controller `None`); otherwise the runtime controller owns the fraction,
    // starting at full quality (K = N) so a device with headroom never leaves
    // it. Native defaults to static/off unless `GSPLAT_ADAPT=1`.
    #[cfg(target_arch = "wasm32")]
    let adaptive_lod = {
        if let Some(params) = prefix_lod_from_query() {
            resources.set_prefix_lod(params);
            None
        } else if adapt_disabled_from_query() {
            None
        } else {
            resources.set_prefix_lod(gaussamer_render::PrefixLodParams::disabled());
            Some(AdaptiveLod::new())
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let adaptive_lod = if adaptive_enabled_native() {
        resources.set_prefix_lod(gaussamer_render::PrefixLodParams::disabled());
        Some(AdaptiveLod::new())
    } else {
        None
    };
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
    let orbit = Orbit::from_bbox(&bbox, camera_pose);
    let initial_orbit = orbit;
    // If a transform sidecar was applied, feed its inverse to the renderer
    // so SH view-direction rotates back into the pre-transform frame.
    resources.set_sh_rot_inv(sh_rot_inv);
    // On the GPU-cull path the per-frame CPU sort never runs, so the position
    // copy `SplatsResources` holds is dead weight; picking reads the retained
    // `Gaussians` instead. Wasm keeps the copy: the progressive `append_tier`
    // recomputes the robust depth-key bbox from it as tiers land.
    #[cfg(not(target_arch = "wasm32"))]
    if resources.uses_gpu_cull() {
        resources.release_positions();
    }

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
    vor::enable();
    State {
        adaptive_lod,
        bbox_diag,
        auto_spin: false,
        #[cfg(target_arch = "wasm32")]
        control_frame: ControlFrame::Standard,
        #[cfg(not(target_arch = "wasm32"))]
        control_frame: ControlFrame::Camera,
        drag: false,
        right_drag: false,
        egui_ctx,
        egui_renderer,
        egui_state,
        expanded: false,
        expansion_t: 0.0,
        flame: vor::viz::PanelState::new(vor::viz::PanelConfig::FRAME_MS),
        foveated_strength: 0.0,
        frame_history: VecDeque::with_capacity(FRAME_HISTORY_LEN),
        frame_stats: FrameStats::new(),
        last_cull: None,
        last_cull_importance: 0.0,
        last_cull_view: None,
        last_visible: 0,
        pending_cull: None,
        gaussians,
        io_timings,
        bench: bench.map(|spec| BenchState::new(spec, orbit.yaw)),
        initial_orbit,
        last_anim_at: now,
        last_frame_at: now,
        last_spin_render_at: now,
        last_motion_at: None,
        last_left_press: None,
        last_mouse: None,
        primary_touch: None,
        modifiers: ModifiersState::empty(),
        occluded: false,
        orbit,
        pending_scene,
        #[cfg(target_arch = "wasm32")]
        motion_render: None,
        #[cfg(target_arch = "wasm32")]
        presented_first: false,
        #[cfg(target_arch = "wasm32")]
        presented_sh_degree: 0,
        sh_rot_inv,
        render_px_budget,
        render_scale,
        renderer,
        resources,
        selected_tab: ProfilerTab::Performance,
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
            .with_title("gaussamer")
            .with_inner_size(LogicalSize::new(1280, 720));
        #[cfg(target_arch = "wasm32")]
        let attrs = {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;
            let canvas = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("gaussamer-canvas"))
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
        let camera_pose = self.camera_pose;
        let pending_scene = self.pending_scene.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let state = pollster::block_on(build_state(
                window,
                gaussians,
                sh_rot_inv,
                io_seed,
                bench,
                camera_pose,
                pending_scene,
            ));
            self.state = Some(state);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending.clone();
            let win_for_redraw = window.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let state = build_state(
                    window,
                    gaussians,
                    sh_rot_inv,
                    io_seed,
                    bench,
                    camera_pose,
                    pending_scene,
                )
                .await;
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
                KeyCode::KeyP if state.expanded && !is_repeat => state.flame.toggle_pause(),
                // Ctrl+Shift+C: toggle control frame between Camera and Standard.
                KeyCode::KeyC
                    if !state.expanded
                        && !is_repeat
                        && state.modifiers.control_key()
                        && state.modifiers.shift_key() =>
                {
                    state.control_frame = state.control_frame.toggle();
                }
                // Fly controls: in Camera mode axes follow the camera basis;
                // in Standard mode axes follow the world frame (X/Y ground, Z up).
                KeyCode::KeyW | KeyCode::ArrowUp if !state.expanded => match state.control_frame {
                    ControlFrame::Camera => state.orbit.fly(1.0, 0.0, 0.0),
                    ControlFrame::Standard => state.orbit.fly_standard(0.0, 1.0, 0.0),
                },
                KeyCode::KeyS | KeyCode::ArrowDown if !state.expanded => {
                    match state.control_frame {
                        ControlFrame::Camera => state.orbit.fly(-1.0, 0.0, 0.0),
                        ControlFrame::Standard => state.orbit.fly_standard(0.0, -1.0, 0.0),
                    }
                }
                KeyCode::KeyA | KeyCode::ArrowLeft if !state.expanded => {
                    match state.control_frame {
                        ControlFrame::Camera => state.orbit.fly(0.0, -1.0, 0.0),
                        ControlFrame::Standard => state.orbit.fly_standard(-1.0, 0.0, 0.0),
                    }
                }
                KeyCode::KeyD | KeyCode::ArrowRight if !state.expanded => {
                    match state.control_frame {
                        ControlFrame::Camera => state.orbit.fly(0.0, 1.0, 0.0),
                        ControlFrame::Standard => state.orbit.fly_standard(1.0, 0.0, 0.0),
                    }
                }
                KeyCode::KeyE if !state.expanded => match state.control_frame {
                    ControlFrame::Camera => state.orbit.fly(0.0, 0.0, 1.0),
                    ControlFrame::Standard => state.orbit.fly_standard(0.0, 0.0, 1.0),
                },
                KeyCode::KeyQ if !state.expanded => match state.control_frame {
                    ControlFrame::Camera => state.orbit.fly(0.0, 0.0, -1.0),
                    ControlFrame::Standard => state.orbit.fly_standard(0.0, 0.0, -1.0),
                },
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
                // "C" (without Ctrl+Shift) — print orbit as a sidecar block.
                KeyCode::KeyC
                    if !state.expanded && !is_repeat && !state.modifiers.control_key() =>
                {
                    print_camera_sidecar(state);
                }
                // "R" toggles continuous horizontal auto-orbit about the
                // current target at the current pitch + radius.
                KeyCode::KeyR if !state.expanded && !is_repeat => {
                    state.auto_spin = !state.auto_spin;
                    state.last_anim_at = Instant::now();
                }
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
            WindowEvent::ModifiersChanged(m) => state.modifiers = m.state(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                let RenderTarget {
                    width,
                    height,
                    scale,
                } = budgeted_target(size.width, size.height, state.render_px_budget);
                state.surface_config.width = width;
                state.surface_config.height = height;
                state.render_scale = scale;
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
                if state.modifiers.control_key() {
                    // Ctrl+click: re-pivot the orbit onto the splat under the
                    // cursor, keeping the current pitch + radius (+ yaw). The
                    // object becomes the centre the camera orbits about.
                    if let Some(target) = pick_target(state) {
                        state.orbit.target = target;
                    }
                    state.drag = false;
                    state.last_mouse = None;
                    state.window.request_redraw();
                    return;
                }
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
            // Right-click: pan (translate in screen plane).
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => {
                state.right_drag = true;
                state.last_mouse = None;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Right,
                ..
            } => {
                state.right_drag = false;
                state.last_mouse = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x, position.y);
                if let Some((px, py)) = state.last_mouse {
                    let dx = (x - px) as f32;
                    let dy = (y - py) as f32;
                    if state.right_drag {
                        state.orbit.pan(-dx, dy);
                        state.window.request_redraw();
                    } else if state.drag {
                        state.orbit.yaw -= dx * 0.005;
                        state.orbit.pitch += dy * 0.005;
                        state.window.request_redraw();
                    }
                }
                state.last_mouse = Some((x, y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (scroll_x, scroll_y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 60.0, p.y as f32 / 60.0),
                };
                if state.modifiers.shift_key() {
                    state.orbit.pan(-scroll_x * 3.0, scroll_y * 3.0);
                } else {
                    state.orbit.radius *= (-scroll_y * 0.1).exp();
                }
                state.window.request_redraw();
            }
            // macOS trackpad pinch-to-zoom.
            WindowEvent::PinchGesture { delta, .. } => {
                state.orbit.radius *= (-(delta as f32)).exp();
                state.window.request_redraw();
            }
            // Single-finger touch: orbit (same sensitivity as mouse drag).
            // Multi-finger contacts are ignored so a second finger starting
            // doesn't jerk the camera; the primary finger keeps control until
            // it lifts. Pinch-to-zoom on mobile is not yet handled.
            WindowEvent::Touch(Touch {
                id,
                phase,
                location,
                ..
            }) => match phase {
                TouchPhase::Started => {
                    if state.primary_touch.is_none() {
                        state.primary_touch = Some(id);
                        state.last_mouse = Some((location.x, location.y));
                    }
                }
                TouchPhase::Moved => {
                    if state.primary_touch == Some(id) {
                        let (x, y) = (location.x, location.y);
                        if let Some((px, py)) = state.last_mouse {
                            state.orbit.yaw -= (x - px) as f32 * 0.005;
                            state.orbit.pitch += (y - py) as f32 * 0.005;
                            state.window.request_redraw();
                        }
                        state.last_mouse = Some((x, y));
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    if state.primary_touch == Some(id) {
                        state.primary_touch = None;
                        state.last_mouse = None;
                    }
                }
            },
            // Park the continuous redraw loop while the window is fully
            // hidden; resume it the moment it's shown again. Under the
            // default `ControlFlow::Wait` not re-arming a redraw lets the
            // event loop sleep instead of spinning.
            WindowEvent::Occluded(occluded) => {
                state.occluded = occluded;
                if !occluded {
                    state.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if state.occluded {
                    return;
                }
                // Pace auto-spin to ~60 fps so presentation lands on a clean
                // vsync divisor instead of bouncing between slots on a 120 Hz
                // panel. Skipped rAFs still re-arm the loop; interactive
                // (drag/zoom) and load-time frames render unthrottled.
                if state.auto_spin && state.bench.is_none() {
                    let now = Instant::now();
                    if now.duration_since(state.last_spin_render_at).as_secs_f32()
                        < AUTO_SPIN_MIN_FRAME_S
                    {
                        state.window.request_redraw();
                        return;
                    }
                    state.last_spin_render_at = now;
                }
                redraw(state);
                state.window.request_redraw();
            }
            _unhandled => {}
        }
    }
}

/// Format the current orbit as a sidecar block and log it.
fn print_camera_sidecar(state: &State) {
    let o = state.orbit;
    let snap = |v: f32| if v.abs() < 1e-3 { 0.0 } else { v };
    let block = format!(
        "# Paste into <scene>.transform.txt under the 4x4 block.\n\
         camera_target: {:.3} {:.3} {:.3}\n\
         camera_radius: {:.3}\n\
         camera_yaw_deg: {:.3}\n\
         camera_pitch_deg: {:.3}\n\
         camera_roll_deg: {:.3}\n\
         camera_fov_y_deg: {:.1}",
        snap(o.target.x),
        snap(o.target.y),
        snap(o.target.z),
        o.radius,
        snap(o.yaw.to_degrees()),
        snap(o.pitch.to_degrees()),
        snap(o.roll.to_degrees()),
        o.fov_y.to_degrees(),
    );
    #[cfg(target_arch = "wasm32")]
    web_sys::console::log_1(&wasm_bindgen::JsValue::from_str(&format!(
        "gaussamer: camera sidecar dump\n{block}"
    )));
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("gaussamer: camera sidecar dump\n{block}");
}

/// NGSP streaming swaps: fast SH-rest-only swap when only SH-rest changed,
/// else a full rebuild.
fn replace_scene(state: &mut State, new_gaussians: Gaussians, start: Instant) {
    let sh_rest_only = state.gaussians.positions.len() == new_gaussians.positions.len()
        && state.gaussians.sh_degree.get() < new_gaussians.sh_degree.get()
        && !new_gaussians.sh_rest.is_empty();
    if sh_rest_only {
        state.renderer.swap_sh_rest(
            &mut state.resources,
            &new_gaussians.sh_rest,
            new_gaussians.sh_degree,
        );
    } else {
        let mut new_resources = state.renderer.build_splats_resources(&new_gaussians);
        new_resources.set_sh_rot_inv(state.sh_rot_inv);
        new_resources.set_foveated_strength(state.foveated_strength);
        // Carry the controller's current fraction onto the rebuilt
        // resources; otherwise honor a static `?lod=` pin.
        if let Some(adaptive) = state.adaptive_lod.as_ref() {
            new_resources.set_prefix_lod(adaptive.params(new_resources.count()));
        }
        #[cfg(target_arch = "wasm32")]
        if state.adaptive_lod.is_none()
            && let Some(params) = prefix_lod_from_query()
        {
            new_resources.set_prefix_lod(params);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if new_resources.uses_gpu_cull() {
            new_resources.release_positions();
        }
        state.resources = new_resources;
    }
    state.gaussians = new_gaussians;
    state.last_cull = None;
    state.last_cull_importance = 0.0;
    state.last_cull_view = None;
    boot_log(&format!(
        "scene_swap_ms={:.1} path={}",
        start.elapsed().as_secs_f64() * 1e3,
        if sh_rest_only { "sh_rest_only" } else { "full" },
    ));
}

fn redraw(state: &mut State) {
    let frame_start = Instant::now();

    // Frame-skip disabled: the < 12ms threshold over-fires on 60 Hz
    // displays with jitter (ProMotion-style brief 120 Hz bursts), turning
    // every short rAF into a 33 ms gap. Render every rAF and let the
    // browser compositor handle vsync alignment.

    // Streaming load: drain any scene the launcher pushed since the
    // last frame. If the new scene differs from the current only in
    // SH-rest (positions/rotations/etc are identical — true for the
    // SH-0-partial → SH-3-full streaming swap), take the fast path
    // and replace just `sh_rest_buf` + the bind group. Saves a
    // ~192 MB re-upload of `gbuf` versus the full rebuild.
    // Set when the scene's resources change this frame (tier append / rebuild);
    // its present interval carries GPU-upload cost, so the adaptive controller
    // must exclude it and restart its warmup window.
    let mut resources_changed = false;
    if let Some(channel) = state.pending_scene.as_ref()
        && let Some(op) = channel.take()
    {
        resources_changed = true;
        let t = Instant::now();
        match op {
            // Progressive: append the tier into the pre-sized buffers.
            // Cheap incremental upload — no rebuild. `state.gaussians`
            // stays the first tier; the loaded count lives on `resources`.
            SceneOp::AppendTier(g) => {
                state.renderer.append_tier(&mut state.resources, &g);
                state.last_cull = None;
                state.last_cull_importance = 0.0;
                state.last_cull_view = None;
                boot_log(&format!(
                    "tier_append_ms={:.1} loaded={}",
                    t.elapsed().as_secs_f64() * 1e3,
                    state.resources.count(),
                ));
            }
            SceneOp::Open(new_gaussians) => {
                let bbox = Bbox::from_positions_robust(&new_gaussians.positions);
                state.bbox_diag = bbox.diag();
                state.orbit = Orbit::from_bbox(&bbox, None);
                state.initial_orbit = state.orbit;
                replace_scene(state, new_gaussians, t);
            }
            // Progressive first tier: rebuild resources at the real target
            // capacity so subsequent AppendTier ops can grow into them.
            // Mirrors the non-sh_rest branch of Replace but goes through
            // `build_splats_resources_capacity`.
            SceneOp::ReplaceWithCapacity {
                gaussians: new_gaussians,
                capacity,
            } => {
                let mut new_resources = state
                    .renderer
                    .build_splats_resources_capacity(&new_gaussians, capacity);
                new_resources.set_sh_rot_inv(state.sh_rot_inv);
                new_resources.set_foveated_strength(state.foveated_strength);
                if let Some(adaptive) = state.adaptive_lod.as_ref() {
                    new_resources.set_prefix_lod(adaptive.params(new_resources.count()));
                }
                #[cfg(target_arch = "wasm32")]
                if state.adaptive_lod.is_none()
                    && let Some(params) = prefix_lod_from_query()
                {
                    new_resources.set_prefix_lod(params);
                }
                #[cfg(not(target_arch = "wasm32"))]
                if new_resources.uses_gpu_cull() {
                    new_resources.release_positions();
                }
                state.resources = new_resources;
                state.gaussians = new_gaussians;
                state.last_cull = None;
                state.last_cull_importance = 0.0;
                state.last_cull_view = None;
                boot_log(&format!(
                    "scene_swap_ms={:.1} path=capacity capacity={capacity}",
                    t.elapsed().as_secs_f64() * 1e3,
                ));
            }
            SceneOp::Replace(new_gaussians) => replace_scene(state, new_gaussians, t),
        }
    }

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
    // Continuous horizontal auto-orbit (toggled with `R`): advance yaw at a
    // fixed angular rate about the current target/pitch/radius. dt-based so
    // the spin rate is frame-rate independent.
    if state.auto_spin && state.bench.is_none() {
        state.orbit.yaw += AUTO_SPIN_RAD_PER_S * dt_anim;
    }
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

    // Record frame cadence only for frames we actually present. The
    // early-return arms above (Occluded / Timeout / Outdated / Lost)
    // skip present(), so recording before them would log microsecond
    // non-frames whenever the loop free-runs unthrottled and blow up
    // the FPS readout.
    let dt_ns = frame_start
        .saturating_duration_since(state.last_frame_at)
        .as_nanos() as u64;
    if dt_ns > 0 {
        state.frame_stats.record_ns(dt_ns);
    }
    state.last_frame_at = frame_start;

    // Runtime adaptive LOD: feed the present interval to the controller and
    // apply any quality step it decides on. Skipped in bench mode so the timed
    // trajectory renders at a fixed K. The controller only adapts once the
    // scene is fully loaded and a post-load warmup has elapsed; a resources
    // change this frame is a tier-upload transient, excluded from the window.
    if dt_ns > 0 && state.bench.is_none() {
        // Fully loaded once the appended count reaches the progressive
        // capacity; an eager (non-progressive) load is complete immediately.
        let fully_loaded = match state.pending_scene.as_ref().and_then(SceneUpdate::capacity) {
            Some(capacity) => state.resources.count() as usize >= capacity,
            None => true,
        };
        let mut step = None;
        if let Some(adaptive) = state.adaptive_lod.as_mut() {
            if resources_changed {
                adaptive.interrupt();
            } else {
                adaptive.observe(dt_ns as f32 / 1e6);
            }
            if fully_loaded {
                adaptive.set_loaded();
            }
            if let Some(frac) = adaptive.tick() {
                step = Some((frac, adaptive.params(state.resources.count())));
            }
        }
        if let Some((frac, params)) = step {
            state.resources.set_prefix_lod(params);
            let k = params.fixed_cap.unwrap_or(state.resources.count());
            boot_log(&format!("adaptive_lod: quality_frac={frac:.3} K={k}"));
        }
    }

    let view = frame
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    let (w, h) = (state.surface_config.width, state.surface_config.height);
    let camera = state.orbit.camera(w as f32 / h as f32);

    // Adaptive foveated culling: zero when looking at the full scene,
    // ramps to 1 as user zooms inside. Cheap per-frame state update on
    // the cached SplatsResources.
    state.foveated_strength = foveated_strength_for_zoom(state.orbit.radius, state.bbox_diag);
    state
        .resources
        .set_foveated_strength(state.foveated_strength);

    // Drain the previous async cull if it finished.
    let mut cull_fresh = false;
    if let Some(rx) = state.pending_cull.as_ref() {
        match rx.try_recv() {
            Ok(cull) => {
                state.last_cull = Some(cull);
                state.pending_cull = None;
                cull_fresh = true;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                state.pending_cull = None;
            }
        }
    }

    // Motion downscale disabled: benchmarks show the bottleneck is the
    // compute prepass (per-instance covariance projection), not the
    // fragment/blend stage. 0.75× saves no GPU time but degrades visual
    // quality during rotation.
    #[cfg(target_arch = "wasm32")]
    let motion_active = false;
    #[cfg(not(target_arch = "wasm32"))]
    let _motion_active = false;
    #[cfg(target_arch = "wasm32")]
    if motion_active {
        const MOTION_SCALE: f32 = 0.75;
        let mw = ((w as f32 * MOTION_SCALE) as u32).max(1);
        let mh = ((h as f32 * MOTION_SCALE) as u32).max(1);
        let needs_recreate = state
            .motion_render
            .as_ref()
            .is_none_or(|mr| mr.width != mw || mr.height != mh);
        if needs_recreate {
            let texture = state
                .renderer
                .device()
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("motion_render"),
                    size: wgpu::Extent3d {
                        width: mw,
                        height: mh,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: state.surface_config.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
            let tex_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let blit_bg = state.renderer.create_blit_bind_group(&tex_view);
            state.motion_render = Some(MotionRender {
                _texture: texture,
                view: tex_view,
                blit_bg,
                width: mw,
                height: mh,
            });
        }
    }

    let render_start = Instant::now();
    let (splat_cb, mut timings) = {
        #[cfg(target_arch = "wasm32")]
        let (rv, rw, rh) = if motion_active {
            let mr = state.motion_render.as_ref().unwrap();
            (&mr.view, mr.width, mr.height)
        } else {
            (&view, w, h)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (rv, rw, rh) = (&view, w, h);
        if let Some(cull) = state.last_cull.as_ref() {
            state.renderer.render_splats_encode_with_cull(
                rv,
                &state.resources,
                &camera,
                (rw, rh),
                cull,
                cull_fresh,
            )
        } else {
            state
                .renderer
                .render_splats_encode(rv, &state.resources, &camera, (rw, rh))
        }
    };
    state.last_visible = timings.visible_count;

    // Kick off the next async cull — skip when a cull is in-flight or
    // the view matrix hasn't changed since the last cull was dispatched.
    // During auto_spin, predict the next frame's camera so the cull result
    // arrives pre-sorted for the view we'll actually render.
    const IMPORTANCE_STATIC: f32 = 1.85;
    const IMPORTANCE_MOVING: f32 = 12.0;
    let view_changed = state.last_cull_view != Some(camera.view);
    let needs_refine = !view_changed && state.last_cull_importance > IMPORTANCE_STATIC;
    // The GPU-cull path culls + sorts on device every frame; the CPU cull's
    // `sort_idx` would only be overwritten by the GPU cull's copy into
    // `sort_buf`, so skip the whole async-cull machinery there.
    if !state.resources.uses_gpu_cull()
        && state.pending_cull.is_none()
        && (view_changed || needs_refine)
    {
        let importance = if view_changed {
            IMPORTANCE_MOVING
        } else {
            IMPORTANCE_STATIC
        };
        let cull_camera = if state.auto_spin && view_changed {
            let mut predicted = state.orbit;
            predicted.yaw += AUTO_SPIN_RAD_PER_S * dt_anim;
            predicted.camera(w as f32 / h as f32)
        } else {
            camera
        };
        let proj00 = cull_camera.proj.x_axis.x;
        let proj11 = cull_camera.proj.y_axis.y;
        let focal_x = w as f32 * 0.5 * proj00;
        let (depth_min, depth_inv_range) = state.resources.depth_key_range(cull_camera.view);
        let rx = gaussamer_render::start_async_cull(
            state.resources.positions_arc(),
            state.resources.cull_proxy_arc(),
            cull_camera.view,
            focal_x,
            importance,
            (proj00, proj11),
            depth_min,
            depth_inv_range,
        );
        state.pending_cull = Some(rx);
        state.last_cull_view = Some(camera.view);
        state.last_cull_importance = importance;
    }

    let raw_input = state.egui_state.take_egui_input(state.window.as_ref());
    let mut full_output = state.egui_ctx.clone().run_ui(raw_input, |ui| {
        build_ui(ui, state);
    });
    state
        .egui_state
        .handle_platform_output(state.window.as_ref(), full_output.platform_output);
    let primitives = state
        .egui_ctx
        .tessellate(full_output.shapes, full_output.pixels_per_point);
    // egui lays out in points against winit's (unscaled) physical size and
    // scale_factor, so cursor hit-testing stays aligned. The render target is
    // the scaled surface [w, h]; scaling pixels_per_point by render_scale maps
    // those points into the scaled buffer so the HUD fills it (and CSS-stretches
    // back to full size) rather than being clipped to a sub-rectangle.
    let screen_descriptor = ScreenDescriptor {
        size_in_pixels: [w, h],
        pixels_per_point: state.window.scale_factor() as f32 * state.render_scale,
    };
    for (id, image_deltas) in full_output.textures_delta.set.drain() {
        for image_delta in image_deltas {
            state.egui_renderer.update_texture(
                state.renderer.device(),
                state.renderer.queue(),
                id,
                &image_delta,
            );
        }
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
    // Blit the off-screen motion texture up to the swapchain.
    #[cfg(target_arch = "wasm32")]
    if motion_active {
        let mr = state.motion_render.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit"),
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
        pass.set_pipeline(state.renderer.blit_pipeline());
        pass.set_bind_group(0, &mr.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }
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
    for id in full_output.textures_delta.free.drain() {
        state.egui_renderer.free_texture(&id);
    }
    let submit_start = Instant::now();
    state.renderer.queue().submit([splat_cb, encoder.finish()]);
    timings.submit_ns = submit_start.elapsed().as_nanos() as u64;
    let render_total_ns = render_start.elapsed().as_nanos() as u64;
    timings.total_ns = render_total_ns;
    state.renderer.queue().present(frame);

    if !state.flame.is_paused() {
        state.flame.tick();
        let record = FrameRecord {
            encode_ms: timings.encode_ns as f64 / 1e6,
            sh_degree: state.gaussians.sh_degree.get(),
            sort_ms: timings.sort_ns as f64 / 1e6,
            submit_ms: timings.submit_ns as f64 / 1e6,
            visible: timings.visible_count,
        };
        if state.frame_history.len() >= FRAME_HISTORY_LEN {
            state.frame_history.pop_front();
        }
        state.frame_history.push_back(record);
    }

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

    log_on_glass(state);

    // Keep the redraw loop running during motion. After motion stops, a
    // 2s cooldown keeps the GPU clock warm (avoids DVFS ramp-up transient
    // when rotation resumes).
    let in_motion = state.auto_spin || state.drag || state.right_drag;
    if in_motion {
        state.last_motion_at = Some(frame_start);
        state.window.request_redraw();
    } else if state
        .last_motion_at
        .is_some_and(|t| frame_start.saturating_duration_since(t).as_secs() < 2)
    {
        state.window.request_redraw();
    }
}

/// Pick the world position of the front-most splat under the cursor by
/// projecting CPU-resident positions with the current camera. Returns
/// `None` if nothing projects within the pick radius. Used by Ctrl+click
/// to set the orbit pivot.
fn pick_target(state: &State) -> Option<Vec3> {
    let (cx, cy) = state.last_mouse?;
    let (cx, cy) = (cx as f32, cy as f32);
    let w = state.surface_config.width as f32;
    let h = state.surface_config.height as f32;
    let view_proj = state.orbit.camera(w / h).view_proj();
    const PICK_RADIUS_PX: f32 = 16.0;
    let mut best: Option<(f32, Vec3)> = None;
    for &p in &state.gaussians.positions {
        let clip = view_proj * p.extend(1.0);
        if clip.w <= 0.0 {
            continue; // behind the camera
        }
        let inv_w = 1.0 / clip.w;
        let sx = (clip.x * inv_w * 0.5 + 0.5) * w;
        let sy = (1.0 - (clip.y * inv_w * 0.5 + 0.5)) * h;
        let (dx, dy) = (sx - cx, sy - cy);
        if dx * dx + dy * dy <= PICK_RADIUS_PX * PICK_RADIUS_PX
            && best.is_none_or(|(best_depth, _)| clip.w < best_depth)
        {
            best = Some((clip.w, p));
        }
    }
    best.map(|(_, p)| p)
}

/// One-shot streaming first-frame markers, relative to page load
/// (`performance.now()`), scraped by the web streaming bench:
///
/// - `viewer.first_frame_ms` — first frame of any quality on glass.
/// - `viewer.full_sh_frame_ms` — first frame after a streaming swap
///   raised the SH degree (the view-dependent shading popping in).
#[cfg(target_arch = "wasm32")]
fn log_on_glass(state: &mut State) {
    let sh = state.gaussians.sh_degree.get();
    let marker = if !state.presented_first {
        state.presented_first = true;
        state.presented_sh_degree = sh;
        "viewer.first_frame_ms"
    } else if sh > state.presented_sh_degree {
        state.presented_sh_degree = sh;
        "viewer.full_sh_frame_ms"
    } else {
        return;
    };
    let now = web_sys::window().unwrap().performance().unwrap().now();
    boot_log(&format!("{marker}={now:.1}"));
}

#[cfg(not(target_arch = "wasm32"))]
const fn log_on_glass(_state: &mut State) {}

fn build_ui(ui: &mut egui::Ui, state: &mut State) {
    let fps = if state.frame_stats.count() > 0 {
        1e9 / state.frame_stats.mean_ns().max(1.0)
    } else {
        0.0
    };
    let frame_ms = state.frame_stats.mean_ns() / 1e6;

    egui::Panel::bottom("hud").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("{fps:5.1} FPS")).strong());
            ui.label(format!("frame {frame_ms:5.2} ms"));
            ui.label(format!(
                "splats ({:.2}M/{:.2}M)",
                state.last_visible as f64 / 1e6,
                state.resources.count() as f64 / 1e6,
            ));
            ui.label(format!("sh{}", state.gaussians.sh_degree.get()));
            // Adaptive-LOD readout: shown only once the controller has stepped
            // below full quality, so a strong device's HUD is unchanged.
            if let Some(frac) = state
                .adaptive_lod
                .as_ref()
                .map(AdaptiveLod::quality_frac)
                .filter(|f| *f < 1.0)
            {
                ui.label(format!("lod {:.0}%", frac * 100.0));
            }
            ui.label(format!(
                "yaw {:+.1}° pitch {:+.1}° r {:.2}",
                state.orbit.yaw.to_degrees(),
                state.orbit.pitch.to_degrees(),
                state.orbit.radius,
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    "TAB · WASD/QE move · IJKLUO rotate · R spin · ⌃⇧C frame · right-drag pan · 2×click reset",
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
            .show(ui, |ui| {
                ui.set_clip_rect(ui.max_rect());
                tabs_bar(ui, state);
                ui.separator();
                tab_content(ui, state);
            });
    }

    let view = state
        .orbit
        .camera(state.surface_config.width as f32 / state.surface_config.height as f32);
    axis_indicator::draw(ui, view.view, state.control_frame.label());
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
        ProfilerTab::Performance => perf_tab(ui, state),
        ProfilerTab::Camera => camera_tab(ui, state),
    }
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
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("reset stats").clicked() {
                    state.frame_stats.clear();
                    state.frame_history.clear();
                    state.flame.unpin();
                }
            });
        });
        vor::viz::show(ui, &mut state.flame, &state.frame_history, METRICS);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = state.renderer.gpu_pass_times() {
            ui.separator();
            gpu_timing_block(ui, t);
        }
        ui.separator();
        load_timings_block(ui, &state.io_timings);
        ui.separator();
        scene_block(ui, state);
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_timing_block(ui: &mut egui::Ui, times: gaussamer_render::gpu_timing::GpuPassTimes) {
    let gaussamer_render::gpu_timing::GpuPassTimes {
        cull_ms,
        sort_ms,
        render_ms,
        span_ms,
    } = times;
    ui.label(egui::RichText::new("GPU passes (ts)").strong());
    let row = |ui: &mut egui::Ui, k: &str, v: f32| {
        ui.horizontal(|ui| {
            ui.label(format!("{k:<24}"));
            ui.label(egui::RichText::new(format!("{v:.3} ms")).monospace());
        });
    };
    row(ui, "cull_ms", cull_ms);
    row(ui, "sort_ms", sort_ms);
    row(ui, "render_ms", render_ms);
    row(ui, "span_ms", span_ms);
}

fn load_timings_block(ui: &mut egui::Ui, io: &IoTimings) {
    ui.label(egui::RichText::new("Load timings").strong());
    let row = |ui: &mut egui::Ui, k: &str, v: String| {
        ui.horizontal(|ui| {
            ui.label(format!("{k:<24}"));
            ui.label(egui::RichText::new(v).monospace());
        });
    };
    match io.scene_file_bytes {
        Some(b) => row(
            ui,
            "scene_file_mb",
            format!("{:.2}", b as f64 / (1024.0 * 1024.0)),
        ),
        None => row(ui, "scene_file_mb", "—".into()),
    }
    match (io.fetch_ms, io.fetch_mb_per_s()) {
        (Some(ms), Some(mbps)) => row(ui, "fetch_ms", format!("{ms:.1} ({mbps:.1} MB/s)")),
        (Some(ms), None) => row(ui, "fetch_ms", format!("{ms:.1}")),
        (None, _) => row(ui, "fetch_ms", "— (native, no fetch)".into()),
    }
    match io.parse_ms {
        Some(ms) => row(ui, "parse_ms", format!("{ms:.1}")),
        None => row(ui, "parse_ms", "—".into()),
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
}

fn scene_block(ui: &mut egui::Ui, state: &State) {
    let n = state.gaussians.count();
    let gauss_mb = n as f64 * 64.0 / 1e6;
    let sh_rest_mb = n as f64 * 180.0 / 1e6;
    ui.label(egui::RichText::new("Scene").strong());
    ui.label(format!(
        "{:.2}M splats · SH {} · {}×{} · gauss {:.1} MB · sh_rest {:.1} MB · GPU ≈ {:.1} MB",
        n as f64 / 1e6,
        state.gaussians.sh_degree.get(),
        state.surface_config.width,
        state.surface_config.height,
        gauss_mb,
        sh_rest_mb,
        gauss_mb + sh_rest_mb,
    ));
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
