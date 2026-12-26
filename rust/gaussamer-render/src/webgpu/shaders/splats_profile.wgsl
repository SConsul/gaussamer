// Profile-only variant of splats.wgsl. Identical math; adds atomicAdd calls
// at each cull / LOD branch into a counters buffer the host reads back. Used
// to diagnose which stages cull how many splats and what SH-LOD bucket they
// fall into. The atomic ops cost real time, so this pipeline is NOT used for
// timed bench frames — only a one-shot profile sample.
//
// counter layout (16 u32 atomics):
//   0  vs_dispatches              (instance_index < visible_count)
//   1  cull_behind_camera          (clip.w <= 0.01)
//   2  cull_coarse_ndc             (clip.xy outside ±1.5·w)
//   3  cull_opacity                (opacity_logit < -4.595)
//   4  cull_degenerate_cov         (det <= 0)
//   5  cull_importance             (radius_px * opacity < threshold)
//   6  cull_aabb_off_screen        (NDC AABB outside [-1, 1])
//   7  drawn                       (survived all culls)
//   8  bucket_sh0                  (radius_px < 2.5)
//   9  bucket_sh1                  (radius_px < 6.0 or far)
//  10  bucket_sh2                  (radius_px < 12.0)
//  11  bucket_sh3                  (otherwise)
//  12  drawn_far                   (clip.w > 30)
//  13..15  reserved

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
};

// 24 B/splat: f16 pairs unpacked via unpack2x16float. Positions split into
// their own 12 B/splat `positions` buffer (flat f32×3).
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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;
// SH-rest coefficients, packed as f16 pairs (two per u32) to halve the
// per-frame bandwidth. `base` is in u32-pair units (23 words/splat); `shc`
// unpacks coefficient `k` of a splat.
@group(0) @binding(3) var<storage, read> sh_rest: array<u32>;

fn shc(base: u32, k: u32) -> f32 {
    let pair = unpack2x16float(sh_rest[base + (k >> 1u)]);
    return select(pair.x, pair.y, (k & 1u) == 1u);
}
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 16>;
@group(0) @binding(5) var<storage, read> positions: array<f32>;

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) screen_offset: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) opacity: f32,
};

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

const QUAD_VERTS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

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

fn eval_sh(dir: vec3<f32>, dc: vec3<f32>, base: u32, degree: u32) -> vec3<f32> {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var color = SH_C0 * dc;

    if degree >= 1u {
        let r1 = vec3<f32>(shc(base, 0u), shc(base, 1u), shc(base, 2u));
        let g1 = vec3<f32>(shc(base, 15u), shc(base, 16u), shc(base, 17u));
        let b1 = vec3<f32>(shc(base, 30u), shc(base, 31u), shc(base, 32u));
        let basis = vec3<f32>(-y, z, -x) * SH_C1;
        color.r += dot(basis, r1);
        color.g += dot(basis, g1);
        color.b += dot(basis, b1);
    }
    if degree >= 2u {
        let xx = x*x; let yy = y*y; let zz = z*z;
        let xy = x*y; let yz = y*z; let xz = x*z;
        let basis2 = array<f32, 5>(
            SH_C2_0 * xy, SH_C2_1 * yz, SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * xz, SH_C2_4 * (xx - yy),
        );
        for (var i = 0u; i < 5u; i = i + 1u) {
            color.r += basis2[i] * shc(base, 3u + i);
            color.g += basis2[i] * shc(base, 18u + i);
            color.b += basis2[i] * shc(base, 33u + i);
        }
    }
    if degree >= 3u {
        let xx = x*x; let yy = y*y; let zz = z*z;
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
            color.r += basis3[i] * shc(base, 8u + i);
            color.g += basis3[i] * shc(base, 23u + i);
            color.b += basis3[i] * shc(base, 38u + i);
        }
    }
    return max(color + vec3<f32>(0.5), vec3<f32>(0.0));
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
    // Only the first vertex of each instance increments counters, otherwise we'd
    // overcount by 6×.
    let track = vid == 0u;
    if track { atomicAdd(&counters[0], 1u); }

    let g_idx = sort[iid];
    let g = gaussians[g_idx];
    let world_pos = pos_at(g_idx);

    let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
    if clip_center.w <= 0.01 {
        if track { atomicAdd(&counters[1], 1u); }
        return degenerate();
    }
    let slack = 1.5 * clip_center.w;
    if clip_center.x < -slack || clip_center.x > slack
        || clip_center.y < -slack || clip_center.y > slack {
        if track { atomicAdd(&counters[2], 1u); }
        return degenerate();
    }

    // scale_opacity.w pre-sigmoid'd at load. 1% threshold matches the old
    // `opacity_logit < -4.595` check.
    let opacity = g_opacity(g);
    if opacity < 0.01 {
        if track { atomicAdd(&counters[3], 1u); }
        return degenerate();
    }

    let view_pos = vec3<f32>(
        clip_center.x * camera.screen_to_view.x,
        clip_center.y * camera.screen_to_view.y,
        -clip_center.w,
    );

    // scale_opacity.xyz pre-exp'd at load.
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
        if track { atomicAdd(&counters[4], 1u); }
        return degenerate();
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
        if track { atomicAdd(&counters[5], 1u); }
        return degenerate();
    }

    let radius_ndc = vec2<f32>(
        radius_px * 2.0 / camera.viewport.x,
        radius_px * 2.0 / camera.viewport.y,
    );
    if ndc_xy.x + radius_ndc.x < -1.0 || ndc_xy.x - radius_ndc.x > 1.0
        || ndc_xy.y + radius_ndc.y < -1.0 || ndc_xy.y - radius_ndc.y > 1.0 {
        if track { atomicAdd(&counters[6], 1u); }
        return degenerate();
    }

    if track {
        atomicAdd(&counters[7], 1u);
        if clip_center.w > 30.0 { atomicAdd(&counters[12], 1u); }
    }

    let sh_base = g_idx * 23u;
    let far = clip_center.w > 30.0;
    let sh_cap_med = select(camera.sh_degree, min(camera.sh_degree, 2u), radius_px < 12.0);
    let sh_cap_small = select(sh_cap_med, min(sh_cap_med, 1u), radius_px < 6.0 || far);
    let sh_degree_lod = select(sh_cap_small, 0u, radius_px < 2.5);
    if track {
        if radius_px < 2.5 { atomicAdd(&counters[8], 1u); }
        else if radius_px < 6.0 || far { atomicAdd(&counters[9], 1u); }
        else if radius_px < 12.0 { atomicAdd(&counters[10], 1u); }
        else { atomicAdd(&counters[11], 1u); }
    }
    var view_dir = vec3<f32>(0.0);
    if sh_degree_lod >= 1u {
        let dir_post = normalize(world_pos - camera.eye.xyz);
        view_dir = (camera.sh_rot_inv * vec4<f32>(dir_post, 0.0)).xyz;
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
    out.color = eval_sh(view_dir, g_sh_dc(g), sh_base, sh_degree_lod);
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
