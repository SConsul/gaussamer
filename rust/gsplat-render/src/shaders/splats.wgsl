struct Camera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    viewport: vec2<f32>,
    _pad: vec2<f32>,
};

struct GaussianGpu {
    pos: vec4<f32>,
    sh_dc: vec4<f32>,
    scale_opacity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) opacity: f32,
};

const SH_C0: f32 = 0.2820948;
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
    let qv = QUAD_VERTS[vid];
    let g = gaussians[sort[iid]];
    let pos = g.pos.xyz;
    let log_scale = g.scale_opacity.xyz;
    let opacity_logit = g.scale_opacity.w;

    // Approximate splat radius in world units as 3 * max(scale).
    let world_radius = 3.0 * max(max(exp(log_scale.x), exp(log_scale.y)), exp(log_scale.z));

    let view_pos = camera.view * vec4<f32>(pos, 1.0);
    let clip_center = camera.view_proj * vec4<f32>(pos, 1.0);
    let inv_w = 1.0 / clip_center.w;

    // Project world_radius to NDC at the center's depth.
    let ndc_radius_x = world_radius * inv_w;
    let ndc_radius_y = world_radius * inv_w * camera.viewport.x / camera.viewport.y;
    let offset = vec4<f32>(qv.x * ndc_radius_x * clip_center.w,
                           qv.y * ndc_radius_y * clip_center.w,
                           0.0, 0.0);

    var out: VsOut;
    out.clip_pos = clip_center + offset;
    out.quad_uv = qv;
    out.color = clamp(g.sh_dc.xyz * SH_C0 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    out.opacity = 1.0 / (1.0 + exp(-opacity_logit));
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if r2 > 1.0 {
        discard;
    }
    // Spherical gauss falloff inside the quad; sigma is set so radius=1 ≈ 3 sigma.
    let gauss = exp(-r2 * 4.5);
    let a = in.opacity * gauss;
    return vec4<f32>(in.color * a, a);
}
