use gaussamer_render::{Bbox, Camera};
#[cfg(feature = "wgpu")]
use glam::Vec2;
use glam::Vec3;
use winit::keyboard::KeyCode;

/// Per-keypress rotation step ≈ 3°. Key repeat rate makes holding feel smooth.
const ROT_STEP_RAD: f32 = 0.05;

/// Auto-orbit angular rate (`R` toggle): ~0.5 rad/s → a full revolution in
/// ~12.6 s.
pub(crate) const AUTO_SPIN_RAD_PER_S: f32 = 0.5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ControlFrame {
    Camera,
    Standard,
}

impl ControlFrame {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera",
            Self::Standard => "Standard",
        }
    }

    pub(crate) const fn toggle(self) -> Self {
        match self {
            Self::Camera => Self::Standard,
            Self::Standard => Self::Camera,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Orbit {
    pub(crate) far: f32,
    pub(crate) fov_y: f32,
    pub(crate) near: f32,
    pub(crate) pitch: f32,
    pub(crate) radius: f32,
    /// Roll angle in radians, applied to the camera's up vector around the
    /// view axis. 0 = up aligned with world-Z-derived up (standard orbit).
    pub(crate) roll: f32,
    pub(crate) target: Vec3,
    pub(crate) yaw: f32,
}

impl Orbit {
    /// Moves or turns the camera one step for the keys that do so, and returns whether `code` is one.
    ///
    /// WASD, QE and the arrows fly: along the camera's axes, or along the world's (X/Y ground,
    /// Z up) in the standard frame. On the right hand, I/K pitch, J/L yaw and U/O roll, signed so
    /// that the scene appears to move towards the key.
    pub(crate) fn press_key(&mut self, code: KeyCode, frame: ControlFrame) -> bool {
        // (forward, right, up)
        let step = match code {
            KeyCode::KeyW | KeyCode::ArrowUp => Vec3::X,
            KeyCode::KeyS | KeyCode::ArrowDown => Vec3::NEG_X,
            KeyCode::KeyD | KeyCode::ArrowRight => Vec3::Y,
            KeyCode::KeyA | KeyCode::ArrowLeft => Vec3::NEG_Y,
            KeyCode::KeyE => Vec3::Z,
            KeyCode::KeyQ => Vec3::NEG_Z,
            KeyCode::KeyI => {
                self.pitch -= ROT_STEP_RAD;
                return true;
            }
            KeyCode::KeyK => {
                self.pitch += ROT_STEP_RAD;
                return true;
            }
            KeyCode::KeyJ => {
                self.yaw += ROT_STEP_RAD;
                return true;
            }
            KeyCode::KeyL => {
                self.yaw -= ROT_STEP_RAD;
                return true;
            }
            KeyCode::KeyU => {
                self.roll -= ROT_STEP_RAD;
                return true;
            }
            KeyCode::KeyO => {
                self.roll += ROT_STEP_RAD;
                return true;
            }
            _other => return false,
        };
        match frame {
            ControlFrame::Camera => self.fly(step.x, step.y, step.z),
            ControlFrame::Standard => self.fly_standard(step.y, step.x, step.z),
        }
        true
    }

    /// Turns the camera around its target by a drag in pixels.
    pub(crate) fn drag(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.005;
        self.pitch += dy * 0.005;
    }

    /// Zooms by a number of scroll-wheel lines.
    pub(crate) fn scroll(&mut self, lines: f32) {
        self.radius *= (-lines * 0.1).exp();
    }

    /// Build the load-time orbit. `camera` is the optional sidecar
    /// override: any of its `Option` fields supplied → that value
    /// wins. Anything left as `None` → bbox-derived default (radius =
    /// `diag · 1.5`, yaw/pitch/roll = 0, target = `bbox.center()`).
    /// Authors typically only fill `radius` to tighten the framing
    /// on scenes where `bbox_diag` is inflated by outlier splats.
    pub(crate) fn from_bbox(bbox: &Bbox, camera: Option<gaussamer_io::CameraPose>) -> Self {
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
            // The planes only cull, so this can be small: cameras inside a capture
            // have splats right in front of them.
            near: diag * 0.001,
            pitch,
            radius,
            roll,
            target,
            yaw,
        }
    }

    pub(crate) fn camera(&self, aspect: f32) -> Camera {
        let (forward, _right, up) = self.local_basis();
        let eye = self.target - forward * self.radius;
        let fov_y = 2.0 * self.half_fov_y_tan(aspect).atan();
        Camera::look_at(eye, self.target, up, fov_y, aspect, self.near, self.far)
    }

    /// Portrait viewports widen the vertical field of view to keep the
    /// horizontal one.
    fn half_fov_y_tan(&self, aspect: f32) -> f32 {
        (self.fov_y * 0.5).tan() / aspect.min(1.0)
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
    pub(crate) fn pan(&mut self, right_px: f32, up_px: f32) {
        let (_, r, u) = self.local_basis();
        let scale = self.radius * 0.002;
        self.target += (r * right_px + u * up_px) * scale;
    }

    /// Zooms and pans so that the point of the target plane at pixel `from`
    /// ends up at pixel `to`, with y pointing down.
    #[cfg(feature = "wgpu")]
    pub(crate) fn pinch(&mut self, from: Vec2, to: Vec2, zoom: f32, viewport: Vec2) {
        let (_, r, u) = self.local_basis();
        let center = viewport * 0.5;
        let half_height = self.radius * self.half_fov_y_tan(viewport.x / viewport.y);
        let world_per_px = 2.0 * half_height / viewport.y;
        let shift = ((from - center) - (to - center) / zoom) * world_per_px;
        self.radius /= zoom;
        self.target += r * shift.x - u * shift.y;
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests;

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
pub(crate) fn foveated_strength_for_zoom(radius: f32, bbox_diag: f32) -> f32 {
    if bbox_diag <= 0.0 {
        return 0.0;
    }
    let zoom_in = (bbox_diag / radius - 1.0).max(0.0);
    (zoom_in * 0.5).clamp(0.0, 1.0)
}
