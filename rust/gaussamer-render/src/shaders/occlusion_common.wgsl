// Prepended to occlusion.wgsl and occluders.wgsl.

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
