// LOD-aware GPU cull. Composes on top of the regular gpu_cull pipeline:
// the `init` and `finalize` entry points are unchanged; `cull_lod`
// replaces `cull`.
//
// One workgroup per cluster, K threads. Thread 0:
//   * loads the cluster summary, projects to screen
//   * computes the summary's screen radius
//   * if radius < threshold → emits a single (depth, summary_idx | LOD_BIT)
//     entry and signals "skip members" to the rest of the workgroup
//   * else → signals "render members"
// The other K-1 threads (and thread 0 too) then each consume one
// `cluster_member_table[c][t]` slot. If the slot is `u32::MAX` or the
// member fails the regular per-splat cull, nothing is emitted.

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

// Cluster summaries keep their position embedded (36 B/splat) — they're few.
// Main-gbuf member positions come from the split `positions` buffer.
struct Summary {
    px: f32, py: f32, pz: f32,
    rot_wx: u32,
    rot_yz: u32,
    scale_xy: u32,
    scale_z_op: u32,
    sh_dc_rg: u32,
    sh_dc_b: u32,
};

fn s_pos(s: Summary) -> vec3<f32> { return vec3<f32>(s.px, s.py, s.pz); }
fn s_scale(s: Summary) -> vec3<f32> {
    let xy = unpack2x16float(s.scale_xy);
    return vec3<f32>(xy.x, xy.y, unpack2x16float(s.scale_z_op).x);
}
fn s_opacity(s: Summary) -> f32 { return unpack2x16float(s.scale_z_op).y; }

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

struct IndirectArgs {
    vertex_count: atomic<u32>,
    instance_count: atomic<u32>,
    first_vertex: atomic<u32>,
    first_instance: atomic<u32>,
};

struct SortUniforms {
    num_keys: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LodParams {
    num_clusters: u32,
    cluster_k: u32,
    threshold_px: f32,
    num_splats: u32,
    capacity: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> cull_proxy: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> values: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect_args: IndirectArgs;
@group(0) @binding(6) var<uniform> params: LodParams;
@group(0) @binding(7) var<storage, read_write> sort_uniforms: SortUniforms;
@group(0) @binding(8) var<storage, read_write> sort_dispatch_args: array<u32, 3>;
@group(0) @binding(9) var<storage, read> summaries: array<Summary>;
@group(0) @binding(10) var<storage, read> member_table: array<u32>;

const SORT_BLOCK_KEYS: u32 = 2048u;
const GPU_IMPORTANCE_CULL: f32 = 1.85;
const GPU_RADIUS_FLOOR_PX: f32 = 1.643167;
const OFF_AXIS_SAFETY: f32 = 1.75;
const LOD_SUMMARY_BIT: u32 = 0x80000000u;
const MAX_K: u32 = 256u;

// Keep in sync with lib.rs.
const DEPTH_KEY_TAIL: f32 = 0.125;

// Matches `normalized_depth_key` in lib.rs (and gpu_cull.wgsl): quantizes
// view-space z to a 16-bit back-to-front sort key over the robust depth range,
// packed into the high 16 bits with an entry index in the low 16 bits (splat
// index for members, cluster index for summaries). The index breaks
// equal-depth ties deterministically across the per-frame slot-allocation race.
fn normalized_depth_key(view_z: f32, idx: u32) -> u32 {
    let t = (view_z - camera.depth_key_min) * camera.depth_key_inv_range;
    let farther = DEPTH_KEY_TAIL / (1.0 - min(t, 0.0));
    let nearer = 1.0 - DEPTH_KEY_TAIL / max(t, 1.0);
    let within = mix(DEPTH_KEY_TAIL, 1.0 - DEPTH_KEY_TAIL, t);
    let depth16 = u32(select(select(within, nearer, t > 1.0), farther, t < 0.0) * 65535.0);
    return (depth16 << 16u) | (idx & 0xFFFFu);
}

// Workgroup-shared decision flag. 1u = use summary, 0u = expand members.
var<workgroup> use_summary: u32;
// Workgroup-shared depth sort key for the summary (only valid when use_summary == 1).
var<workgroup> summary_depth_key: u32;

@compute @workgroup_size(32)
fn cull_lod(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // 2D dispatch reconstruction (see lib.rs comment). On scenes with
    // num_clusters <= 65535 the y dim is 1 and this collapses to wg.x.
    let c = wg.y * 65535u + wg.x;
    if c >= params.num_clusters {
        return;
    }
    let t = lid.x;
    let k = params.cluster_k;

    // Thread 0 makes the summary-vs-members decision.
    if t == 0u {
        let s = summaries[c];
        let world_pos = s_pos(s);
        let view_pos = camera.view * vec4<f32>(world_pos, 1.0);
        let z = view_pos.z;
        if z >= -0.01 {
            // Behind camera — also skip the members. The per-member cull would
            // reject them too, but skipping the whole workgroup avoids K
            // wasted atomicAdds + buffer reads.
            use_summary = 2u;
        } else {
            // Reproduce the per-splat proxy: world_radius = 3 * max(scale).
            // Scale is pre-exp'd / opacity pre-sigmoid'd at scene load.
            // Summary scale is isotropic; scale.x is the radius.
            let world_radius = 3.0 * s_scale(s).x;
            let screen_radius = world_radius * camera.focal.x * (1.0 / -z) * OFF_AXIS_SAFETY;
            let opacity = s_opacity(s);
            // Importance test: if the summary itself is below the importance
            // floor, neither summary nor members would render. Skip the
            // workgroup.
            let upper_importance = max(screen_radius, GPU_RADIUS_FLOOR_PX) * opacity;
            if upper_importance < GPU_IMPORTANCE_CULL {
                use_summary = 2u;
            } else if screen_radius < params.threshold_px {
                use_summary = 1u;
                summary_depth_key = normalized_depth_key(z, c);
            } else {
                use_summary = 0u;
            }
        }
    }
    workgroupBarrier();

    if use_summary == 2u {
        return;
    }

    if use_summary == 1u {
        if t == 0u {
            let slot = atomicAdd(&indirect_args.instance_count, 1u);
            keys[slot] = summary_depth_key;
            values[slot] = c | LOD_SUMMARY_BIT;
        }
        return;
    }

    // Expand. Each thread strides over k member slots. With the default K=32
    // and workgroup_size=32 this is exactly one slot per thread. For larger
    // K the inner loop picks up the slack.
    var slot_t = t;
    loop {
        if slot_t >= k {
            break;
        }
        let table_idx = c * k + slot_t;
        let splat_idx = member_table[table_idx];
        if splat_idx != 0xFFFFFFFFu {
            // Replicate the per-splat cull from gpu_cull.wgsl::cull.
            let world_pos = pos_at(splat_idx);
            let view_pos = camera.view * vec4<f32>(world_pos, 1.0);
            let z = view_pos.z;
            if z < -0.01 {
                let proxy = cull_proxy[splat_idx];
                let world_radius_max = proxy.x;
                let opacity = proxy.y;
                let proxy_screen_radius = world_radius_max * camera.focal.x * (1.0 / -z) * OFF_AXIS_SAFETY;
                let upper_importance = max(proxy_screen_radius, GPU_RADIUS_FLOOR_PX) * opacity;
                if upper_importance >= GPU_IMPORTANCE_CULL {
                    let slot = atomicAdd(&indirect_args.instance_count, 1u);
                    keys[slot] = normalized_depth_key(z, splat_idx);
                    values[slot] = splat_idx;
                }
            }
        }
        slot_t += 32u;
    }
}

// Mirror gpu_cull.wgsl's `init` and `finalize` so we can use a single
// pipeline layout for the LOD path. The fields we touch are the same.
@compute @workgroup_size(256)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i == 0u {
        atomicStore(&indirect_args.vertex_count, 6u);
        atomicStore(&indirect_args.instance_count, 0u);
        atomicStore(&indirect_args.first_vertex, 0u);
        atomicStore(&indirect_args.first_instance, 0u);
    }
    if i >= params.capacity {
        return;
    }
    keys[i] = 0xFFFFFFFFu;
}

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
