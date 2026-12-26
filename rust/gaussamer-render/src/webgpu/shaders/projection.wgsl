// Prepended to shaders that bind `camera` and need the rejects of the vertex shader
// in splats.wgsl ahead of the draw. Keep `project` in sync with it.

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

// 24 B/splat: f16 pairs unpacked via unpack2x16float. Positions are split into
// their own 12 B/splat buffer (`positions`, flat f32×3) so the cull pass reads
// only positions; the VS reads both.
struct GaussianGpu {
    rot_wx: u32,     // (quat.w, quat.x)
    rot_yz: u32,     // (quat.y, quat.z)
    scale_xy: u32,   // (scale.x, scale.y), already exp'd
    scale_z_op: u32, // (scale.z, opacity), opacity already sigmoid'd
    sh_dc_rg: u32,   // (sh_dc.r, sh_dc.g)
    sh_dc_b: u32,    // (sh_dc.b, _)
};

fn g_quat(g: GaussianGpu) -> vec4<f32> {
    let wx = unpack2x16float(g.rot_wx);
    let yz = unpack2x16float(g.rot_yz);
    return vec4<f32>(wx.x, wx.y, yz.x, yz.y); // [w, x, y, z] for quat_to_mat3
}
fn g_scale(g: GaussianGpu) -> vec3<f32> {
    let xy = unpack2x16float(g.scale_xy);
    return vec3<f32>(xy.x, xy.y, unpack2x16float(g.scale_z_op).x);
}
fn g_opacity(g: GaussianGpu) -> f32 { return unpack2x16float(g.scale_z_op).y; }

// Quad half-size in standard deviations.
fn quad_sigmas(opacity: f32) -> f32 {
    return min(3.0, sqrt(max(2.0 * log(255.0 * opacity), 0.0)));
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + r*z),       2.0 * (x*z - r*y)),
        vec3<f32>(2.0 * (x*y - r*z),       1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + r*x)),
        vec3<f32>(2.0 * (x*z + r*y),       2.0 * (y*z - r*x),       1.0 - 2.0 * (x*x + y*y)),
    );
}

struct Projected {
    visible: bool,
    ndc: vec2<f32>,
    // Major and minor half-axes of the quad, in pixels.
    major: vec2<f32>,
    minor: vec2<f32>,
    opacity: f32,
};

fn project(g: GaussianGpu, world_pos: vec3<f32>) -> Projected {
    var out: Projected;
    out.visible = false;
    let clip = camera.view_proj * vec4<f32>(world_pos, 1.0);
    let opacity = g_opacity(g);
    // The quad is flat at the center's depth, so the near and far planes clip it whole.
    if clip.z < 0.0 || clip.z > clip.w || opacity < 0.01 || any(abs(clip.xy) > vec2<f32>(1.5 * clip.w)) {
        return out;
    }
    let view_pos = vec3<f32>(clip.xy * camera.screen_to_view, -clip.w);
    let scale = g_scale(g);
    let rotation = quat_to_mat3(g_quat(g));
    let m = mat3x3<f32>(rotation[0] * scale.x, rotation[1] * scale.y, rotation[2] * scale.z);
    let inv_z = 1.0 / view_pos.z;
    let j = mat3x3<f32>(
        vec3<f32>(camera.focal.x * inv_z, 0.0, 0.0),
        vec3<f32>(0.0, camera.focal.y * inv_z, 0.0),
        vec3<f32>(-camera.focal * view_pos.xy * inv_z * inv_z, 0.0),
    );
    let t = j * mat3x3<f32>(camera.view[0].xyz, camera.view[1].xyz, camera.view[2].xyz) * m;
    let cov = t * transpose(t);
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let c = cov[1][1] + 0.3;
    let det = a * c - b * b;
    if det <= 0.0 {
        return out;
    }
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let k = quad_sigmas(opacity);
    let r1 = k * sqrt(mid + disc);
    let r2 = k * sqrt(max(mid - disc, 0.0));
    let ndc = clip.xy / clip.w;
    // Same importance floor as splats.wgsl.
    if r1 * opacity < 2.0 * (camera.viewport.y / 720.0) * (1.0 + camera.foveated_strength * dot(ndc, ndc)) {
        return out;
    }
    var e1 = vec2<f32>(b, mid + disc - a);
    if dot(e1, e1) < 1e-12 {
        e1 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a >= c);
    }
    e1 = normalize(e1);
    out.ndc = ndc;
    out.major = r1 * e1;
    out.minor = r2 * vec2<f32>(-e1.y, e1.x);
    if any(abs(ndc) - extent(out) * 2.0 / camera.viewport > vec2<f32>(1.0)) {
        return out;
    }
    out.opacity = opacity;
    out.visible = true;
    return out;
}

// Half-size of the axis-aligned box around the splat, in pixels.
fn extent(p: Projected) -> vec2<f32> {
    return sqrt(p.major * p.major + p.minor * p.minor);
}
