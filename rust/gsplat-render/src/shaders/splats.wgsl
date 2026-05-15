struct Camera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: vec2<f32>,
};

struct GaussianGpu {
    pos: vec4<f32>,
    rot: vec4<f32>,
    sh_dc: vec4<f32>,
    scale_opacity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) screen_offset: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) opacity: f32,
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

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let qn = normalize(q);
    let r = qn.x;
    let x = qn.y;
    let y = qn.z;
    let z = qn.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + r*z),       2.0 * (x*z - r*y)),
        vec3<f32>(2.0 * (x*y - r*z),       1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + r*x)),
        vec3<f32>(2.0 * (x*z + r*y),       2.0 * (y*z - r*x),       1.0 - 2.0 * (x*x + y*y)),
    );
}

fn degenerate() -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.screen_offset = vec2<f32>(0.0);
    out.conic = vec3<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.opacity = 0.0;
    return out;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let g = gaussians[sort[iid]];
    let world_pos = g.pos.xyz;
    let opacity_logit = g.scale_opacity.w;

    // Opacity skip: gaussian contributes less than ~1/255 even at peak.
    let opacity = 1.0 / (1.0 + exp(-opacity_logit));
    if opacity < 0.01 {
        return degenerate();
    }

    let view_pos4 = camera.view * vec4<f32>(world_pos, 1.0);
    let view_pos = view_pos4.xyz;
    // Behind-camera cull.
    if view_pos.z >= -0.01 {
        return degenerate();
    }

    // 3D covariance Σ = M * M^T, where M = R * diag(exp(log_scale)).
    let scale = exp(g.scale_opacity.xyz);
    let rotation = quat_to_mat3(g.rot);
    let m = mat3x3<f32>(rotation[0] * scale.x, rotation[1] * scale.y, rotation[2] * scale.z);
    let cov3d = m * transpose(m);

    // Jacobian of perspective projection at view_pos. View space uses -z forward (RH).
    let z = view_pos.z;
    let z2 = z * z;
    let j = mat3x3<f32>(
        vec3<f32>(camera.focal.x / z, 0.0, 0.0),
        vec3<f32>(0.0, camera.focal.y / z, 0.0),
        vec3<f32>(-camera.focal.x * view_pos.x / z2, -camera.focal.y * view_pos.y / z2, 0.0),
    );
    let view_rot = mat3x3<f32>(
        camera.view[0].xyz,
        camera.view[1].xyz,
        camera.view[2].xyz,
    );
    let t = j * view_rot;
    let cov2d_full = t * cov3d * transpose(t);
    // Low-pass filter (Inria) — biases small splats up so they cover >= 1 pixel.
    let a = cov2d_full[0][0] + 0.3;
    let b = cov2d_full[0][1];
    let c = cov2d_full[1][1] + 0.3;
    let det = a * c - b * b;
    if det <= 0.0 {
        return degenerate();
    }
    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

    // Quad radius in pixels = 3 * sqrt(max eigenvalue of Σ2D).
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let lambda_max = mid + disc;
    let radius_px = 3.0 * sqrt(max(lambda_max, 0.0));

    let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
    let ndc_xy = clip_center.xy / clip_center.w;
    let radius_ndc = vec2<f32>(
        radius_px * 2.0 / camera.viewport.x,
        radius_px * 2.0 / camera.viewport.y,
    );
    // Frustum cull: the splat's NDC AABB is entirely outside [-1,1] on x or y.
    if ndc_xy.x + radius_ndc.x < -1.0 || ndc_xy.x - radius_ndc.x > 1.0
        || ndc_xy.y + radius_ndc.y < -1.0 || ndc_xy.y - radius_ndc.y > 1.0 {
        return degenerate();
    }

    let qv = QUAD_VERTS[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(
        clip_center.x + qv.x * radius_ndc.x * clip_center.w,
        clip_center.y + qv.y * radius_ndc.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    out.screen_offset = qv * radius_px;
    out.conic = conic;
    out.color = clamp(g.sh_dc.xyz * SH_C0 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    out.opacity = opacity;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let x = in.screen_offset;
    let power = -0.5 * (in.conic.x * x.x * x.x + in.conic.z * x.y * x.y)
                - in.conic.y * x.x * x.y;
    if power > 0.0 {
        discard;
    }
    let alpha = in.opacity * exp(power);
    if alpha < 1.0 / 255.0 {
        discard;
    }
    return vec4<f32>(in.color * alpha, alpha);
}
