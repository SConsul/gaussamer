use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiState;
use glam::Vec3;
use gsplat_io::read_scene;
use gsplat_profiler::FrameStats;
use gsplat_render::{Bbox, Camera, Renderer, SplatsResources};
use gsplat_types::Gaussians;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

struct Orbit {
    far: f32,
    fov_y: f32,
    near: f32,
    pitch: f32,
    radius: f32,
    target: Vec3,
    yaw: f32,
}

impl Orbit {
    fn from_bbox(bbox: &Bbox) -> Self {
        let diag = bbox.diag();
        Self {
            far: diag * 100.0,
            fov_y: 60_f32.to_radians(),
            near: diag * 0.01,
            pitch: 0.0,
            radius: diag * 1.5,
            target: bbox.center(),
            yaw: 0.0,
        }
    }

    fn camera(&self, aspect: f32) -> Camera {
        let dir = Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        );
        let eye = self.target + dir * self.radius;
        let side = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        let up = dir.cross(side);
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

const MS_BUDGET: f64 = 33.333; // 30 FPS — anything above this is red.
const MS_GOOD: f64 = 16.667; // 60 FPS — anything below this is green.

fn health_color(ms: f64) -> egui::Color32 {
    if ms < MS_GOOD {
        egui::Color32::from_rgb(46, 204, 113) // green
    } else if ms < MS_BUDGET {
        egui::Color32::from_rgb(241, 196, 15) // yellow
    } else {
        egui::Color32::from_rgb(231, 76, 60) // red
    }
}

fn metric_row(ui: &mut egui::Ui, label: &str, ms: f64, color_coded: bool) {
    ui.horizontal(|ui| {
        ui.set_min_width(80.0);
        ui.label(label);
        let progress = (ms / MS_BUDGET).clamp(0.0, 1.0) as f32;
        let fill = if color_coded {
            health_color(ms)
        } else {
            egui::Color32::from_rgb(100, 149, 237)
        };
        ui.add_sized([220.0, 16.0], egui::ProgressBar::new(progress).fill(fill));
        ui.label(format!("{ms:7.3} ms"));
    });
}

struct State {
    drag: bool,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    egui_state: EguiState,
    expanded: bool,
    expansion_t: f32,
    frame_stats: FrameStats,
    gaussians: Gaussians,
    last_anim_at: Instant,
    last_frame_at: Instant,
    last_mouse: Option<(f64, f64)>,
    orbit: Orbit,
    renderer: Renderer,
    resources: SplatsResources,
    selected_tab: ProfilerTab,
    sort_stats: FrameStats,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
}

struct App {
    scene_path: PathBuf,
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    WindowAttributes::default()
                        .with_title("gsplat-viewer")
                        .with_inner_size(LogicalSize::new(1280, 720)),
                )
                .unwrap(),
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::empty(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        });
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .unwrap();
        let size = window.inner_size();
        let surface_caps = surface.get_capabilities(&adapter);
        let format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width,
            height: size.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let gaussians = read_scene(&self.scene_path);
        let renderer = Renderer::from_device(device, queue, format);
        let resources = renderer.build_splats_resources(&gaussians);
        let orbit = Orbit::from_bbox(&Bbox::from_positions(&gaussians.positions));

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
        self.state = Some(State {
            drag: false,
            egui_ctx,
            egui_renderer,
            egui_state,
            expanded: false,
            expansion_t: 0.0,
            frame_stats: FrameStats::new(),
            gaussians,
            last_anim_at: now,
            last_frame_at: now,
            last_mouse: None,
            orbit,
            renderer,
            resources,
            selected_tab: ProfilerTab::Performance,
            sort_stats: FrameStats::new(),
            surface,
            surface_config,
            window,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        // Intercept TAB + arrow keys before egui (egui-winit swallows TAB/arrows for
        // focus navigation and widget control).
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    state: ElementState::Pressed,
                    physical_key: PhysicalKey::Code(code),
                    repeat: false,
                    ..
                },
            ..
        } = &event
        {
            let mut handled = true;
            match code {
                KeyCode::Tab => state.expanded = !state.expanded,
                KeyCode::ArrowLeft if state.expanded => {
                    state.selected_tab = state.selected_tab.cycle(-1);
                }
                KeyCode::ArrowRight if state.expanded => {
                    state.selected_tab = state.selected_tab.cycle(1);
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
                state.drag = true;
                state.last_mouse = None;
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

    let sort_start = Instant::now();
    state.renderer.render_splats_to_view(
        &view,
        &state.resources,
        &state.gaussians.positions,
        &camera,
        (w, h),
    );
    let sort_ns = sort_start.elapsed().as_nanos() as u64;
    state.sort_stats.record_ns(sort_ns);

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
                ui.label("TAB · ←/→");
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
    let frame_mean = state.frame_stats.mean_ns() / 1e6;
    let frame_p50 = state.frame_stats.p50_ns() as f64 / 1e6;
    let frame_p95 = state.frame_stats.p95_ns() as f64 / 1e6;
    let frame_p99 = state.frame_stats.p99_ns() as f64 / 1e6;
    let render_mean = state.sort_stats.mean_ns() / 1e6;
    let render_p50 = state.sort_stats.p50_ns() as f64 / 1e6;
    let render_p95 = state.sort_stats.p95_ns() as f64 / 1e6;
    let render_p99 = state.sort_stats.p99_ns() as f64 / 1e6;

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
                }
            });
        });
        ui.add_space(4.0);
        ui.label(format!(
            "frame samples: {}   |   render samples: {}",
            state.frame_stats.count(),
            state.sort_stats.count(),
        ));
        ui.separator();

        ui.label(egui::RichText::new("Frame time (wall clock)").strong());
        metric_row(ui, "mean", frame_mean, true);
        metric_row(ui, "p50", frame_p50, true);
        metric_row(ui, "p95", frame_p95, true);
        metric_row(ui, "p99", frame_p99, true);
        ui.add_space(4.0);

        ui.label(egui::RichText::new("Render CPU (sort + upload + encode + submit)").strong());
        metric_row(ui, "mean", render_mean, false);
        metric_row(ui, "p50", render_p50, false);
        metric_row(ui, "p95", render_p95, false);
        metric_row(ui, "p99", render_p99, false);
        ui.add_space(4.0);

        ui.label(egui::RichText::new("Memory").strong());
        if let Some(rss) = gsplat_profiler::current_rss_bytes() {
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
    ui.label(format!("radius: {:.4}", state.orbit.radius));
    ui.label(format!(
        "target: ({:.3}, {:.3}, {:.3})",
        state.orbit.target.x, state.orbit.target.y, state.orbit.target.z,
    ));
    ui.label(format!("fov_y:  {:.1}°", state.orbit.fov_y.to_degrees()));
    ui.label(format!("near:   {:.4}", state.orbit.near));
    ui.label(format!("far:    {:.4}", state.orbit.far));
}

fn main() {
    let scene_path: PathBuf = env::args().nth(1).unwrap().into();
    let event_loop = EventLoop::new().unwrap();
    let mut app = App {
        scene_path,
        state: None,
    };
    event_loop.run_app(&mut app).unwrap();
}
