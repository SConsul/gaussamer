// Compute pre-pass: one thread per sorted visible instance. Moves covariance
// projection + SH evaluation from the vertex shader (6× per quad) to here (1×).
// Writes per-instance data to a storage buffer consumed by splats_prepass VS.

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
    // 1 when `sh_rest` holds 12 words of 8-bit coefficients per splat, else 23 words of f16 pairs.
    sh_rest_8bit: u32,
};

// 24 B/splat: f16 pairs. Positions split into their own 12 B/splat
// `positions` buffer (flat f32×3).
struct GaussianGpu {
    rot_wx: u32,
    rot_yz: u32,
    scale_xy: u32,
    scale_z_op: u32,
    sh_dc_rg: u32,
    sh_dc_b: u32,
};

// 64 B/instance — vec3 + f32 pairs pack into 16-byte slots naturally.
struct PrepassData {
    clip_center: vec4<f32>,
    conic: vec3<f32>,
    opacity: f32,
    color: vec3<f32>,
    radius_px: f32,
    radius_ndc: vec2<f32>,
    alpha_norm: vec2<f32>,
};

// 16 B: `visible` is the first word. On the GPU-cull path this binding is the
// radix sorter's uniforms buffer (num_keys = visible, written on the GPU by the
// cull's finalize); on the CPU-fallback path it's a small buffer the host
// writes the visible count into each frame. Storage (not uniform) so the
// GPU-written variant works without a host round-trip.
struct Params {
    visible: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;
@group(0) @binding(3) var<storage, read> sh_rest: array<u32>;
@group(0) @binding(4) var<storage, read_write> prepass: array<PrepassData>;
@group(0) @binding(5) var<storage, read> params: Params;
@group(0) @binding(6) var<storage, read> positions: array<f32>;

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}
fn g_quat(g: GaussianGpu) -> vec4<f32> {
    let wx = unpack2x16float(g.rot_wx);
    let yz = unpack2x16float(g.rot_yz);
    return vec4<f32>(wx.x, wx.y, yz.x, yz.y);
}
fn g_scale(g: GaussianGpu) -> vec3<f32> {
    let xy = unpack2x16float(g.scale_xy);
    return vec3<f32>(xy.x, xy.y, unpack2x16float(g.scale_z_op).x);
}
fn g_opacity(g: GaussianGpu) -> f32 { return unpack2x16float(g.scale_z_op).y; }
fn g_sh_dc(g: GaussianGpu) -> vec3<f32> {
    let rg = unpack2x16float(g.sh_dc_rg);
    return vec3<f32>(rg.x, rg.y, unpack2x16float(g.sh_dc_b).x);
}

fn shc(splat: u32, k: u32) -> f32 {
    let pair = unpack2x16float(sh_rest[splat * 23u + (k >> 1u)]);
    return select(pair.x, pair.y, (k & 1u) == 1u);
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

const SH_C0: f32 = 0.2820948;
const SH_C1: f32 = 0.4886025;
const SH_C2_0: f32 =  1.0925484;
const SH_C2_1: f32 = -1.0925484;
const SH_C2_2: f32 =  0.31539157;
const SH_C2_3: f32 = -1.0925484;
const SH_C2_4: f32 =  0.54627418;
const SH_C3_0: f32 = -0.5900436;
const SH_C3_1: f32 =  2.8906114;
const SH_C3_2: f32 = -0.4570458;
const SH_C3_3: f32 =  0.3731763;
const SH_C3_4: f32 = -0.4570458;
const SH_C3_5: f32 =  1.4453057;
const SH_C3_6: f32 = -0.5900436;

// Sum of `weights[i]` times the RGB coefficient `i` of four consecutive ones, stored as 12 bytes.
fn sh_rest_group(first_word: u32, weights: vec4<f32>) -> vec3<f32> {
    let a = unpack4x8unorm(sh_rest[first_word]) * 255.0 - 128.0;
    let b = unpack4x8unorm(sh_rest[first_word + 1u]) * 255.0 - 128.0;
    let c = unpack4x8unorm(sh_rest[first_word + 2u]) * 255.0 - 128.0;
    let sum = weights.x * a.xyz
        + weights.y * vec3<f32>(a.w, b.xy)
        + weights.z * vec3<f32>(b.zw, c.x)
        + weights.w * c.yzw;
    return sum / 128.0;
}

// `eval_sh` for 8-bit coefficients. Degree 1 needs one group of words, degree 2 two, degree 3 four.
fn eval_sh_8bit(dir: vec3<f32>, dc: vec3<f32>, splat: u32, degree: u32) -> vec3<f32> {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let base = splat * 12u;
    var color = SH_C0 * dc;
    if degree >= 1u {
        let weight3 = select(0.0, SH_C2_0 * x * y, degree >= 2u);
        color += sh_rest_group(base, vec4<f32>(vec3<f32>(-y, z, -x) * SH_C1, weight3));
    }
    if degree >= 2u {
        color += sh_rest_group(base + 3u, vec4<f32>(
            SH_C2_1 * y * z,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * x * z,
            SH_C2_4 * (xx - yy),
        ));
    }
    if degree >= 3u {
        color += sh_rest_group(base + 6u, vec4<f32>(
            SH_C3_0 * y * (3.0 * xx - yy),
            SH_C3_1 * x * y * z,
            SH_C3_2 * y * (4.0 * zz - xx - yy),
            SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        ));
        color += sh_rest_group(base + 9u, vec4<f32>(
            SH_C3_4 * x * (4.0 * zz - xx - yy),
            SH_C3_5 * z * (xx - yy),
            SH_C3_6 * x * (xx - 3.0 * yy),
            0.0,
        ));
    }
    return max(color + vec3<f32>(0.5), vec3<f32>(0.0));
}

fn eval_sh(dir: vec3<f32>, dc: vec3<f32>, splat: u32, degree: u32) -> vec3<f32> {
    if camera.sh_rest_8bit != 0u {
        return eval_sh_8bit(dir, dc, splat, degree);
    }
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var color = SH_C0 * dc;

    if degree >= 1u {
        let r1 = vec3<f32>(shc(splat, 0u), shc(splat, 1u), shc(splat, 2u));
        let g1 = vec3<f32>(shc(splat, 15u), shc(splat, 16u), shc(splat, 17u));
        let b1 = vec3<f32>(shc(splat, 30u), shc(splat, 31u), shc(splat, 32u));
        let basis = vec3<f32>(-y, z, -x) * SH_C1;
        color.r += dot(basis, r1);
        color.g += dot(basis, g1);
        color.b += dot(basis, b1);
    }
    if degree >= 2u {
        let xx = x*x;
        let yy = y*y;
        let zz = z*z;
        let xy = x*y;
        let yz = y*z;
        let xz = x*z;
        let basis2 = array<f32, 5>(
            SH_C2_0 * xy,
            SH_C2_1 * yz,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * xz,
            SH_C2_4 * (xx - yy),
        );
        for (var i = 0u; i < 5u; i = i + 1u) {
            color.r += basis2[i] * shc(splat, 3u + i);
            color.g += basis2[i] * shc(splat, 18u + i);
            color.b += basis2[i] * shc(splat, 33u + i);
        }
    }
    if degree >= 3u {
        let xx = x*x;
        let yy = y*y;
        let zz = z*z;
        let basis3 = array<f32, 7>(
            SH_C3_0 * y * (3.0 * xx - yy),
            SH_C3_1 * x * y * z,
            SH_C3_2 * y * (4.0 * zz - xx - yy),
            SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            SH_C3_4 * x * (4.0 * zz - xx - yy),
            SH_C3_5 * z * (xx - yy),
            SH_C3_6 * x * (xx - 3.0 * yy),
        );
        for (var i = 0u; i < 7u; i = i + 1u) {
            color.r += basis3[i] * shc(splat, 8u + i);
            color.g += basis3[i] * shc(splat, 23u + i);
            color.b += basis3[i] * shc(splat, 38u + i);
        }
    }
    return max(color + vec3<f32>(0.5), vec3<f32>(0.0));
}

fn write_degenerate(iid: u32) {
    var d: PrepassData;
    d.clip_center = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    d.conic = vec3<f32>(0.0);
    d.opacity = 0.0;
    d.color = vec3<f32>(0.0);
    d.radius_px = 0.0;
    d.radius_ndc = vec2<f32>(0.0);
    d.alpha_norm = vec2<f32>(0.0, 1.0);
    prepass[iid] = d;
}

const BLOCK_SIZE: u32 = 256u;

@compute @workgroup_size(BLOCK_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iid = gid.x;
    if iid >= params.visible { return; }

    let g_idx = sort[iid];
    let g = gaussians[g_idx];
    let world_pos = pos_at(g_idx);

    let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
    if clip_center.w <= 0.01 {
        write_degenerate(iid);
        return;
    }
    let slack = 1.5 * clip_center.w;
    if clip_center.x < -slack || clip_center.x > slack
        || clip_center.y < -slack || clip_center.y > slack {
        write_degenerate(iid);
        return;
    }

    let opacity = g_opacity(g);
    if opacity < 0.01 {
        write_degenerate(iid);
        return;
    }

    let view_pos = vec3<f32>(
        clip_center.x * camera.screen_to_view.x,
        clip_center.y * camera.screen_to_view.y,
        -clip_center.w,
    );

    let scale = g_scale(g);
    let rotation = quat_to_mat3(g_quat(g));
    let m = mat3x3<f32>(rotation[0] * scale.x, rotation[1] * scale.y, rotation[2] * scale.z);
    let cov3d = m * transpose(m);

    let z = view_pos.z;
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    let j = mat3x3<f32>(
        vec3<f32>(camera.focal.x * inv_z, 0.0, 0.0),
        vec3<f32>(0.0, camera.focal.y * inv_z, 0.0),
        vec3<f32>(-camera.focal.x * view_pos.x * inv_z2, -camera.focal.y * view_pos.y * inv_z2, 0.0),
    );
    let view_rot = mat3x3<f32>(
        camera.view[0].xyz,
        camera.view[1].xyz,
        camera.view[2].xyz,
    );
    let t = j * view_rot;
    let cov2d_full = t * cov3d * transpose(t);
    let a = cov2d_full[0][0] + 0.3;
    let b = cov2d_full[0][1];
    let c = cov2d_full[1][1] + 0.3;
    let det = a * c - b * b;
    if det <= 0.0 {
        write_degenerate(iid);
        return;
    }
    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let k = min(3.0, sqrt(max(2.0 * log(255.0 * opacity), 0.0)));
    let radius_px = k * sqrt(max(mid + disc, 0.0));

    let ndc_xy = clip_center.xy / clip_center.w;
    let ndc_r2 = dot(ndc_xy, ndc_xy);
    let importance_threshold = 1.85 * (1.0 + camera.foveated_strength * ndc_r2);
    if radius_px * opacity < importance_threshold {
        write_degenerate(iid);
        return;
    }
    let radius_ndc = vec2<f32>(
        radius_px * 2.0 / camera.viewport.x,
        radius_px * 2.0 / camera.viewport.y,
    );
    if ndc_xy.x + radius_ndc.x < -1.0 || ndc_xy.x - radius_ndc.x > 1.0
        || ndc_xy.y + radius_ndc.y < -1.0 || ndc_xy.y - radius_ndc.y > 1.0 {
        write_degenerate(iid);
        return;
    }

    let far = clip_center.w > 30.0;
    let sh_cap_med = select(camera.sh_degree, min(camera.sh_degree, 2u), radius_px < 12.0);
    let sh_cap_small = select(sh_cap_med, min(sh_cap_med, 1u), radius_px < 6.0 || far);
    let sh_degree_lod = select(sh_cap_small, 0u, radius_px < 0.5);
    var view_dir = vec3<f32>(0.0);
    if sh_degree_lod >= 1u {
        let dir_post = normalize(world_pos - camera.eye.xyz);
        view_dir = (camera.sh_rot_inv * vec4<f32>(dir_post, 0.0)).xyz;
    }

    let alpha_floor = exp(-0.5 * k * k);
    var out: PrepassData;
    out.clip_center = clip_center;
    out.conic = conic;
    out.opacity = opacity;
    out.color = eval_sh(view_dir, g_sh_dc(g), g_idx, sh_degree_lod);
    out.radius_px = radius_px;
    out.radius_ndc = radius_ndc;
    out.alpha_norm = vec2<f32>(alpha_floor, 1.0 / max(1.0 - alpha_floor, 1e-6));
    prepass[iid] = out;
}
