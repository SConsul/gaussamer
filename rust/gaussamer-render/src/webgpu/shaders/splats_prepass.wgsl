// Thin VS + FS that reads per-instance data precomputed by prepass.wgsl.
// The VS is ~10 ops/vertex instead of ~100.

struct PrepassData {
    clip_center: vec4<f32>,
    conic: vec3<f32>,
    opacity: f32,
    color: vec3<f32>,
    radius_px: f32,
    radius_ndc: vec2<f32>,
    alpha_norm: vec2<f32>,
};

@group(0) @binding(0) var<storage, read> prepass: array<PrepassData>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) screen_offset: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) opacity: f32,
    @location(4) alpha_norm: vec2<f32>,
};

const QUAD_VERTS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let p = prepass[iid];
    let qv = QUAD_VERTS[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(
        p.clip_center.x + qv.x * p.radius_ndc.x * p.clip_center.w,
        p.clip_center.y + qv.y * p.radius_ndc.y * p.clip_center.w,
        p.clip_center.z,
        p.clip_center.w,
    );
    out.screen_offset = qv * p.radius_px;
    out.conic = p.conic;
    out.color = p.color;
    out.opacity = p.opacity;
    out.alpha_norm = p.alpha_norm;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let x = in.screen_offset;
    let power = -0.5 * (in.conic.x * x.x * x.x + in.conic.z * x.y * x.y)
                - in.conic.y * x.x * x.y;
    let alpha_unscaled = max(exp(power) - in.alpha_norm.x, 0.0) * in.alpha_norm.y;
    if alpha_unscaled <= 0.0 {
        discard;
    }
    let alpha = in.opacity * alpha_unscaled;
    return vec4<f32>(in.color * alpha, alpha);
}
