// Drops candidate splats before the sort: first by the rejects of the vertex
// shader in splats.wgsl, then those lying wholly behind opaque pixels.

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

// Smaller or fainter splats rarely make a tile opaque, but still cost a draw.
const MIN_OCCLUDER_PX: f32 = 16.0;
const MIN_OCCLUDER_OPACITY: f32 = 0.2;

const COARSE: u32 = 8u;
const FINE_PX: f32 = 8.0;
const OPAQUE: f32 = 1.0 / 255.0;

fn depth_bin(key: u32) -> u32 { return key >> 20u; }

fn fine_dim() -> vec2<u32> { return vec2<u32>(ceil(camera.viewport / FINE_PX)); }
fn coarse_dim() -> vec2<u32> { return (fine_dim() + COARSE - 1u) / COARSE; }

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
    let world_pos = vec3<f32>(positions[3u * idx], positions[3u * idx + 1u], positions[3u * idx + 2u]);
    let p = project(gaussians[idx], world_pos);
    if !p.visible {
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
