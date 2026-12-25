// Prepended to occlusion.wgsl and occluders.wgsl.

struct Camera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    sh_rot_inv: mat4x4<f32>,
    eye: vec4<f32>,
    viewport: vec2<f32>,
    focal: vec2<f32>,
    screen_to_view: vec2<f32>,
    sh_degree: u32,
    foveated_strength: f32,
    depth_key_min: f32,
    depth_key_inv_range: f32,
};

const DEPTH_BINS: u32 = 4096u;
const OCCLUDER_SCALE: f32 = 4.0;
const SLICES: u32 = 8u;

struct Occluder {
    ndc: vec2<f32>,
    // Half-axes of the quad in pixels, as f16 pairs.
    major: u32,
    minor: u32,
    opacity: f32,
    bin: u32,
};

// Quad half-size in standard deviations.
fn quad_sigmas(opacity: f32) -> f32 {
    return min(3.0, sqrt(max(2.0 * log(255.0 * opacity), 0.0)));
}
