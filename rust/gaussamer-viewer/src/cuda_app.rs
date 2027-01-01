//! Viewer window for the CUDA renderer.
//!
//! Frames reach the window through CPU memory, so no graphics API is involved.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;

use gaussamer_io::CameraPose;
use gaussamer_render::Bbox;
use gaussamer_render::cuda::{Renderer, SplatsResources};
use gaussamer_types::Gaussians;
use glam::Mat4;
use softbuffer::{Context, Surface};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::orbit::{AUTO_SPIN_RAD_PER_S, ControlFrame, Orbit, foveated_strength_for_zoom};
use crate::scene_update::{SceneOp, SceneUpdate};

struct App {
    auto_spin: bool,
    bbox_diag: f32,
    control_frame: ControlFrame,
    drag: Option<MouseButton>,
    last_frame: Instant,
    modifiers: ModifiersState,
    mouse: (f64, f64),
    orbit: Orbit,
    renderer: Renderer,
    resources: SplatsResources,
    scene_update: SceneUpdate,
    sh_rot_inv: Mat4,
    surface: Option<Surface<Arc<Window>, Arc<Window>>>,
}

/// Opens a window on `gaussians`, and applies what arrives through `scene_update`.
pub fn run(
    renderer: Renderer,
    gaussians: &Gaussians,
    sh_rot_inv: Mat4,
    camera: Option<CameraPose>,
    scene_update: SceneUpdate,
) {
    let bbox = Bbox::from_positions_robust(&gaussians.positions);
    let mut resources = renderer.build_splats_resources(gaussians);
    resources.set_sh_rot_inv(sh_rot_inv);
    let mut app = App {
        auto_spin: false,
        bbox_diag: bbox.diag(),
        control_frame: ControlFrame::Camera,
        drag: None,
        last_frame: Instant::now(),
        modifiers: ModifiersState::empty(),
        mouse: (0.0, 0.0),
        orbit: Orbit::from_bbox(&bbox, camera),
        renderer,
        resources,
        scene_update,
        sh_rot_inv,
        surface: None,
    };
    EventLoop::new().unwrap().run_app(&mut app).unwrap();
}

impl App {
    fn window(&self) -> &Window {
        self.surface.as_ref().unwrap().window()
    }

    fn apply(&mut self, op: SceneOp) {
        let gaussians = match op {
            SceneOp::Open(gaussians) => {
                let bbox = Bbox::from_positions_robust(&gaussians.positions);
                self.bbox_diag = bbox.diag();
                self.orbit = Orbit::from_bbox(&bbox, None);
                gaussians
            }
            SceneOp::Replace(gaussians) => gaussians,
            #[cfg(feature = "wgpu")]
            SceneOp::AppendCompact(_) | SceneOp::OpenCompact { .. } => {
                unimplemented!("progressive loading is for the browser")
            }
            SceneOp::AppendTier(_) | SceneOp::ReplaceWithCapacity { .. } => {
                unimplemented!("progressive loading is for the browser")
            }
        };
        self.resources = self.renderer.build_splats_resources(&gaussians);
        self.resources.set_sh_rot_inv(self.sh_rot_inv);
    }

    fn redraw(&mut self) {
        if let Some(op) = self.scene_update.take() {
            self.apply(op);
        }
        let frame_time = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = Instant::now();
        if self.auto_spin {
            self.orbit.yaw += AUTO_SPIN_RAD_PER_S * frame_time;
        }
        let size = self.window().inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return;
        };

        self.resources
            .set_foveated_strength(foveated_strength_for_zoom(
                self.orbit.radius,
                self.bbox_diag,
            ));
        let camera = self.orbit.camera(size.width as f32 / size.height as f32);
        let device = self.renderer.device_name();
        let start = Instant::now();
        let pixels = self
            .renderer
            .render(&self.resources, &camera, (size.width, size.height));
        let render_ms = start.elapsed().as_secs_f64() * 1e3;

        let surface = self.surface.as_mut().unwrap();
        surface.window().set_title(&format!(
            "gaussamer - {device} - {render_ms:.1} ms - {} controls",
            self.control_frame.label()
        ));
        surface.resize(width, height).unwrap();
        let mut frame = surface.buffer_mut().unwrap();
        for (out, rgba) in frame.iter_mut().zip(pixels.as_chunks::<4>().0) {
            let [red, green, blue, _alpha] = *rgba;
            *out = u32::from_be_bytes([0, red, green, blue]);
        }
        frame.present().unwrap();
        // Scene updates arrive from another thread without waking the event loop.
        self.window().request_redraw();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attributes = Window::default_attributes()
            .with_title("gaussamer")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attributes).unwrap());
        let context = Context::new(window.clone()).unwrap();
        self.surface = Some(Surface::new(&context, window).unwrap());
        self.window().request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: ElementState::Pressed,
                        repeat,
                        ..
                    },
                ..
            } => {
                let shortcut = self.modifiers.control_key() && self.modifiers.shift_key();
                if code == KeyCode::KeyR {
                    self.auto_spin ^= !repeat;
                } else if code == KeyCode::KeyC && shortcut && !repeat {
                    self.control_frame = self.control_frame.toggle();
                } else {
                    self.orbit.press_key(code, self.control_frame);
                }
            }
            WindowEvent::MouseInput { button, state, .. } => {
                self.drag = match state {
                    ElementState::Pressed => Some(button),
                    ElementState::Released => None,
                };
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (dx, dy) = (position.x - self.mouse.0, position.y - self.mouse.1);
                self.mouse = (position.x, position.y);
                match self.drag {
                    Some(MouseButton::Left) => self.orbit.drag(dx as f32, dy as f32),
                    Some(MouseButton::Right) => self.orbit.pan(-dx as f32, dy as f32),
                    Some(
                        MouseButton::Back
                        | MouseButton::Forward
                        | MouseButton::Middle
                        | MouseButton::Other(_),
                    )
                    | None => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 60.0, p.y as f32 / 60.0),
                };
                if self.modifiers.shift_key() {
                    self.orbit.pan(-x * 3.0, y * 3.0);
                } else {
                    self.orbit.scroll(y);
                }
            }
            _other => {}
        }
    }
}
