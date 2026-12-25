// Drops candidate splats before the sort: first by the rejects of the vertex
// shader in splats.wgsl, then those lying wholly behind opaque pixels.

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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read> candidate_keys: array<u32>;
@group(0) @binding(4) var<storage, read> candidate_values: array<u32>;
@group(0) @binding(5) var<storage, read> candidate_args: array<u32, 4>;
// Counts per depth bin until `slice_bins` replaces them with slice indices.
@group(0) @binding(6) var<storage, read_write> bins: array<atomic<u32>>;
// First opaque slice per tile: all fine tiles, then all coarse tiles.
@group(0) @binding(7) var<storage, read_write> opaque_slice: array<u32>;
@group(0) @binding(8) var<storage, read_write> keys: array<u32>;
@group(0) @binding(9) var<storage, read_write> values: array<u32>;
@group(0) @binding(10) var<storage, read_write> draw_args: array<atomic<u32>, 4>;
@group(0) @binding(11) var<storage, read_write> survivors: array<Survivor>;
@group(0) @binding(12) var<storage, read_write> occluders: array<Occluder>;
// Draw arguments of `occluders`, then the length of `survivors`.
@group(0) @binding(13) var<storage, read_write> counters: array<atomic<u32>, 5>;
@group(1) @binding(0) var transmittance_near: texture_2d<f32>;
@group(1) @binding(1) var transmittance_far: texture_2d<f32>;

struct Survivor {
    key: u32,
    idx: u32,
    // Fine-tile bounds, as (x | y << 16).
    lo: u32,
    hi: u32,
};

override TEST_OCCLUSION: bool = true;

// Smaller or fainter splats rarely make a tile opaque, but still cost a draw.
const MIN_OCCLUDER_PX: f32 = 16.0;
const MIN_OCCLUDER_OPACITY: f32 = 0.2;

const COARSE: u32 = 8u;
const FINE_PX: f32 = 8.0;
const OPAQUE: f32 = 1.0 / 255.0;

fn depth_bin(key: u32) -> u32 { return key >> 20u; }

fn fine_dim() -> vec2<u32> { return vec2<u32>(ceil(camera.viewport / FINE_PX)); }
fn coarse_dim() -> vec2<u32> { return (fine_dim() + COARSE - 1u) / COARSE; }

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

fn project(idx: u32) -> Projected {
    var out: Projected;
    out.visible = false;
    let g = gaussians[idx];
    let world_pos = vec3<f32>(positions[3u * idx], positions[3u * idx + 1u], positions[3u * idx + 2u]);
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

@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x == 0u {
        atomicStore(&counters[0], 6u);
        for (var i = 1u; i < 5u; i++) {
            atomicStore(&counters[i], 0u);
        }
    }
    atomicStore(&bins[gid.x], 0u);
}

fn emit(key: u32, idx: u32) {
    let slot = atomicAdd(&draw_args[1], 1u);
    keys[slot] = key;
    values[slot] = idx;
}

@compute @workgroup_size(256)
fn reject(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= candidate_args[1] {
        return;
    }
    let key = candidate_keys[gid.x];
    let idx = candidate_values[gid.x];
    let p = project(idx);
    if !p.visible {
        return;
    }
    if !TEST_OCCLUSION {
        emit(key, idx);
        return;
    }
    let bin = depth_bin(key);
    atomicAdd(&bins[bin], 1u);
    let center = vec2<f32>(1.0 + p.ndc.x, 1.0 - p.ndc.y) * 0.5 * camera.viewport;
    let half = extent(p);
    let last = fine_dim() - 1u;
    let lo = min(vec2<u32>(max(center - half, vec2<f32>(0.0)) / FINE_PX), last);
    let hi = min(vec2<u32>(max(center + half, vec2<f32>(0.0)) / FINE_PX), last);
    survivors[atomicAdd(&counters[4], 1u)] = Survivor(key, idx, lo.x | (lo.y << 16u), hi.x | (hi.y << 16u));
    if p.opacity >= MIN_OCCLUDER_OPACITY && length(p.major) >= MIN_OCCLUDER_PX {
        occluders[atomicAdd(&counters[1], 1u)] =
            Occluder(p.ndc, pack2x16float(p.major), pack2x16float(p.minor), p.opacity, bin);
    }
}

@compute @workgroup_size(1)
fn slice_bins() {
    let total = max(atomicLoad(&counters[4]), 1u);
    var nearer = 0u;
    // Larger keys are nearer.
    for (var i = DEPTH_BINS; i > 0u; i--) {
        let count = atomicLoad(&bins[i - 1u]);
        atomicStore(&bins[i - 1u], min(nearer * SLICES / total, SLICES - 1u));
        nearer += count;
    }
}

fn first_opaque(texel: vec2<u32>) -> u32 {
    if any(texel >= textureDimensions(transmittance_near)) {
        return 0u;
    }
    let near = textureLoad(transmittance_near, texel, 0);
    let far = textureLoad(transmittance_far, texel, 0);
    var transmittance = 1.0;
    for (var i = 0u; i < SLICES; i++) {
        if i < 4u { transmittance *= near[i]; } else { transmittance *= far[i - 4u]; }
        if transmittance < OPAQUE {
            return i;
        }
    }
    return SLICES;
}

@compute @workgroup_size(8, 8)
fn fine_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = fine_dim();
    if any(gid.xy >= dim) {
        return;
    }
    let t = gid.xy * 2u;
    opaque_slice[gid.y * dim.x + gid.x] = max(
        max(first_opaque(t), first_opaque(t + vec2<u32>(1u, 0u))),
        max(first_opaque(t + vec2<u32>(0u, 1u)), first_opaque(t + vec2<u32>(1u, 1u))),
    );
}

@compute @workgroup_size(8, 8)
fn coarse_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = fine_dim();
    if any(gid.xy >= coarse_dim()) {
        return;
    }
    var slice = 0u;
    let hi = min((gid.xy + 1u) * COARSE, dim);
    for (var y = gid.y * COARSE; y < hi.y; y++) {
        for (var x = gid.x * COARSE; x < hi.x; x++) {
            slice = max(slice, opaque_slice[y * dim.x + x]);
        }
    }
    opaque_slice[dim.x * dim.y + gid.y * coarse_dim().x + gid.x] = slice;
}

fn occluded(s: Survivor, slice: u32) -> bool {
    var dim = fine_dim();
    var lo = vec2<u32>(s.lo & 0xFFFFu, s.lo >> 16u);
    var hi = vec2<u32>(s.hi & 0xFFFFu, s.hi >> 16u);
    var base = 0u;
    if any(hi - lo >= vec2<u32>(COARSE)) {
        base = dim.x * dim.y;
        dim = coarse_dim();
        lo /= COARSE;
        hi /= COARSE;
    }
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            if opaque_slice[base + y * dim.x + x] >= slice {
                return false;
            }
        }
    }
    return true;
}

@compute @workgroup_size(256)
fn occlude(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= atomicLoad(&counters[4]) {
        return;
    }
    let s = survivors[gid.x];
    if !occluded(s, atomicLoad(&bins[depth_bin(s.key)])) {
        emit(s.key, s.idx);
    }
}
