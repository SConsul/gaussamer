// GPU-side cull pass. Replaces the CPU pre-cull + keys/values upload by
// writing depth keys and splat indices straight into the radix sorter's
// input buffers. Mirrors `cull_split_opt` in `lib.rs`.
//
// Three entry points share one bind group:
//   * `init`     — once per frame, fills `keys` with 0xFFFFFFFF (sentinel so
//                   unused tail slots sort to the high end and don't draw),
//                   resets `indirect_args` to [6, 0, 0, 0].
//   * `cull`     — one thread per splat. Visible splats `atomicAdd` into
//                   `indirect_args.instance_count` (= slot allocator) and write
//                   their `(depth_key, splat_idx)` pair at that slot.
//   * `finalize` — single thread. Reads the visible count from indirect_args
//                   and writes:
//                     (a) the radix-sorter's uniforms (num_keys, num_blocks)
//                         so the sort runs over exactly the visible range,
//                     (b) `sort_dispatch_args = [num_blocks, 1, 1]` consumed
//                         by `record_sort_indirect`'s histogram+scatter.
//                   Without this the sort would have to run over the full
//                   buffer capacity (~30× more work on garden).

// Positions live in their own 12 B/splat buffer (flat f32×3), split out of the
// packed attribute gbuf so this pass strides through only the data it reads.
fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

// IndirectArgs layout matches wgpu::DrawIndirectArgs:
//   [vertex_count, instance_count, first_vertex, first_instance].
// We atomic-add into [1] for slot allocation; the renderer reads the
// whole struct as a DRAW_INDIRECT buffer.
struct IndirectArgs {
    vertex_count: atomic<u32>,
    instance_count: atomic<u32>,
    first_vertex: atomic<u32>,
    first_instance: atomic<u32>,
};

// Sort uniforms layout — mirrors `gaussamer_gpu_sort::UniformsLayout`. Finalize
// writes this so the radix sorter reads the per-frame visible count instead
// of a CPU-known constant.
struct SortUniforms {
    num_keys: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> cull_proxy: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> values: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect_args: IndirectArgs;
@group(0) @binding(6) var<uniform> params: Params;
@group(0) @binding(7) var<storage, read_write> sort_uniforms: SortUniforms;
@group(0) @binding(8) var<storage, read_write> sort_dispatch_args: array<u32, 3>;
@group(0) @binding(9) var<storage, read> gaussians: array<GaussianGpu>;

// Splats the vertex shader would discard still cost a sort slot and six vertex runs.
override EXACT_REJECT: bool = true;

struct Params {
    num_splats: u32,
    capacity: u32,
    _pad0: u32,
    _pad1: u32,
};

// Keep in sync with `gaussamer_gpu_sort::BLOCK_KEYS`.
const SORT_BLOCK_KEYS: u32 = 2048u;

// Keep in sync with lib.rs.
const DEPTH_KEY_TAIL: f32 = 0.125;

// Matches `normalized_depth_key` in lib.rs: quantizes view-space z to a 16-bit
// back-to-front sort key over the per-frame robust depth range, packed into the
// high 16 bits with the splat index in the low 16 bits. The index breaks
// equal-depth ties deterministically — this pass writes slots in a per-frame
// `atomicAdd` race, so without it the stable sort would reshuffle tied splats
// every frame. The 4-pass radix sort orders the full 32-bit key.
fn normalized_depth_key(view_z: f32, idx: u32) -> u32 {
    let t = (view_z - camera.depth_key_min) * camera.depth_key_inv_range;
    let farther = DEPTH_KEY_TAIL / (1.0 - min(t, 0.0));
    let nearer = 1.0 - DEPTH_KEY_TAIL / max(t, 1.0);
    let within = mix(DEPTH_KEY_TAIL, 1.0 - DEPTH_KEY_TAIL, t);
    let depth16 = u32(select(select(within, nearer, t > 1.0), farther, t < 0.0) * 65535.0);
    return (depth16 << 16u) | (idx & 0xFFFFu);
}

// Importance-cull floor, expressed at a 720p reference height. The test is
// `screen_radius_px · opacity`, which grows with resolution (a splat's pixel
// radius ∝ focal ∝ viewport height), so a fixed value culls fewer splats at
// higher resolution — leaving full-res views overdraw-bound. Scaling the
// threshold by `viewport.y / REF_HEIGHT` makes the cull resolution-independent
// (same angular splats dropped at any resolution): 720p unchanged, 1080p culls
// ~1.5× harder. Keep in sync with the same consts in splats.wgsl and lib.rs.
const GPU_IMPORTANCE_CULL: f32 = 2.0;
const IMPORTANCE_CULL_REF_HEIGHT: f32 = 720.0;
const GPU_RADIUS_FLOOR_PX: f32 = 1.643167; // 3 * sqrt(0.3)
const OFF_AXIS_SAFETY: f32 = 1.75;
const BLOCK_SIZE: u32 = 256u;

@compute @workgroup_size(BLOCK_SIZE)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    // Thread 0 also writes the indirect-draw header. Doing it inside the
    // same dispatch (instead of `queue.write_buffer`) keeps everything on
    // the GPU timeline — no host→device hop per frame.
    if i == 0u {
        atomicStore(&indirect_args.vertex_count, 6u);
        atomicStore(&indirect_args.instance_count, 0u);
        atomicStore(&indirect_args.first_vertex, 0u);
        atomicStore(&indirect_args.first_instance, 0u);
    }
    if i >= params.capacity {
        return;
    }
    // 0xFFFFFFFF is the largest possible sortable depth key (= the most
    // positive f32 in our mapping), so unused tail slots sink to the high
    // end of the sorted output and the draw_indirect instance_count keeps
    // them outside the visible range.
    keys[i] = 0xFFFFFFFFu;
}

@compute @workgroup_size(BLOCK_SIZE)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.num_splats {
        return;
    }

    let world_pos = pos_at(idx);
    let view_pos = camera.view * vec4<f32>(world_pos, 1.0);
    let z = view_pos.z;
    if z >= -0.01 {
        return;
    }

    let proxy = cull_proxy[idx];
    let world_radius_max = proxy.x;
    let opacity = proxy.y;

    // Lateral frustum reject, mirroring `cull_split_opt` in lib.rs. Without it
    // splats in front of the near plane but outside the left/right/top/bottom
    // planes are kept, sorted, and rastered — a 30x visible-set blowup on tall
    // scenes whose framing puts most splats off-axis (e.g. sutro_tower).
    let neg_vz = -z;
    let proj00 = camera.focal.x * 2.0 / camera.viewport.x;
    let proj11 = camera.focal.y * 2.0 / camera.viewport.y;
    if (view_pos.x - world_radius_max) * proj00 > neg_vz
        || (view_pos.x + world_radius_max) * proj00 < -neg_vz
        || (view_pos.y - world_radius_max) * proj11 > neg_vz
        || (view_pos.y + world_radius_max) * proj11 < -neg_vz {
        return;
    }

    let proxy_screen_radius = world_radius_max * camera.focal.x * (1.0 / -z) * OFF_AXIS_SAFETY;
    let upper_importance = max(proxy_screen_radius, GPU_RADIUS_FLOOR_PX) * opacity;
    let importance_threshold = GPU_IMPORTANCE_CULL * (camera.viewport.y / IMPORTANCE_CULL_REF_HEIGHT);
    if upper_importance < importance_threshold {
        return;
    }

    if EXACT_REJECT && !project(gaussians[idx], world_pos).visible {
        return;
    }

    let slot = atomicAdd(&indirect_args.instance_count, 1u);
    keys[slot] = normalized_depth_key(z, idx);
    values[slot] = idx;
}

// Single-thread dispatch after `cull` completes. Reads the visible count
// the cull-pass atomic settled on, and primes the sort's uniforms +
// indirect-dispatch buffer so `record_sort_indirect` only processes the
// visible prefix instead of the whole capacity.
@compute @workgroup_size(1)
fn finalize() {
    let visible = atomicLoad(&indirect_args.instance_count);
    let num_blocks = (visible + SORT_BLOCK_KEYS - 1u) / SORT_BLOCK_KEYS;
    sort_uniforms.num_keys = visible;
    sort_uniforms.num_blocks = num_blocks;
    sort_uniforms._pad0 = 0u;
    sort_uniforms._pad1 = 0u;
    sort_dispatch_args[0] = num_blocks;
    sort_dispatch_args[1] = 1u;
    sort_dispatch_args[2] = 1u;
}
