use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use glam::Vec3;
use gsplat_io::read_scene;
use gsplat_render::{Bbox, Camera, Renderer, SplatsResources};
use gsplat_types::Gaussians;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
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
        // Up = cross(dir, horizontal_side). At pitch=0 this gives +Y; rotates
        // consistently through the poles so we can flip past ±π/2.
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

struct State {
    drag: bool,
    gaussians: Gaussians,
    last_mouse: Option<(f64, f64)>,
    orbit: Orbit,
    renderer: Renderer,
    resources: SplatsResources,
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

        self.state = Some(State {
            drag: false,
            gaussians,
            last_mouse: None,
            orbit,
            renderer,
            resources,
            surface,
            surface_config,
            window,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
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
                if state.drag {
                    if let Some((px, py)) = state.last_mouse {
                        let dx = (x - px) as f32;
                        let dy = (y - py) as f32;
                        state.orbit.yaw -= dx * 0.005;
                        state.orbit.pitch += dy * 0.005;
                        state.window.request_redraw();
                    }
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
                let frame = match state.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => {
                        state.window.request_redraw();
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        state
                            .surface
                            .configure(state.renderer.device(), &state.surface_config);
                        state.window.request_redraw();
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Validation => panic!("surface validation"),
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let (w, h) = (state.surface_config.width, state.surface_config.height);
                let camera = state.orbit.camera(w as f32 / h as f32);
                state.renderer.render_splats_to_view(
                    &view,
                    &state.resources,
                    &state.gaussians.positions,
                    &camera,
                    (w, h),
                );
                frame.present();
            }
            _unhandled => {}
        }
    }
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
