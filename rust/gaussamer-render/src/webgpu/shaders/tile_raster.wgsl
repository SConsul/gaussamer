// Tile-based gaussian-splat rasterizer (3DGS paper section 3 algorithm 2).
//
// Replaces the per-splat VS/FS path with a compute pipeline:
//   1. tile_assign  — per (visible splat), compute screen-space bbox, write
//                     `(packed_key=(tile<<20)|depth20, splat_idx)` for every
//                     tile in the bbox into a tile-entry buffer.
//   2. (external radix sort over the tile-entry buffer.)
//   3. range_extract — per sorted entry, write tile_ranges[tile_id] start/end.
//   4. tile_render  — per workgroup-per-tile, walk the sorted range and
//                     alpha-composite per pixel; write to a storage texture.
//
// Composes on top of GPU_SORT + GPU_CULL. The cull's output (sort_indices in
// values_a, count in indirect_args.instance_count) is the input here.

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

// `cull` output: visible-count + sort dispatch args. Re-read here to drive
// tile_assign and the tile-sort finalize.
struct GpuCullIndirect {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct SortUniforms {
    num_keys: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

struct TileParams {
    // Total tile count = tiles_x * tiles_y. Set on resize.
    tiles_x: u32,
    tiles_y: u32,
    // Capacity of the tile-entry buffer in (key,value) pairs. Drops splats
    // whose write would exceed this — surface a debug-time overflow via the
    // atomic counter (read back optionally).
    entries_capacity: u32,
    _pad: u32,
};

const TILE_SIZE: u32 = 16u;
const SH_C0: f32 = 0.2820948;
// Sort BLOCK_KEYS for gaussamer-gpu-sort. Keep in sync.
const SORT_BLOCK_KEYS: u32 = 2048u;
// Per-splat tile-coverage cap. Splats touching more than this many tiles
// are treated as off-screen — almost always a giant near-camera background
// blob; the 3DGS paper allows screen-clip but we get most of the value by
// just dropping. 64 = full-screen at 16×16 tiles is 80×45 = 3600 tiles,
// dropping at 64 lets a single splat cover up to an 8×8 tile patch (128 px
// square) which is still well above what a normal splat needs.
// 2048 = up to a viewport-sized splat (80×45 tile patch). Sutro has
// elongated splats whose bbox spans hundreds of tiles even after the
// scene-rotation transform; 2048 is empirically the smallest cap that
// keeps sutro PSNR above the 28-dB target. Anything larger should be
// screen-clipped via the 3DGS-paper tile-rect-intersection algorithm,
// not naïvely expanded — but that costs shader complexity we don't
// need to pay until a scene hits the cap.
const MAX_TILES_PER_SPLAT: u32 = 2048u;
// FS alpha discard threshold from splats.wgsl.
const ALPHA_DISCARD: f32 = 1.0 / 255.0;
// Transmittance under which the per-pixel composite early-outs.
const T_MIN: f32 = 1e-4;

// Pack a sortable depth u32 into 20 bits by taking the high bits. Loses
// fine-grained precision but tile-local ordering of overlapping splats only
// needs to be correct at the alpha-composite level; 20 bits gives 1M
// discriminable depth steps across the full near→far range.
//
// `depth_sortable` from `depth_bits_to_sortable_u32` maps further splats to
// SMALLER u32s. The radix sort is ascending, which would put far splats
// first inside each tile. The 3DGS algorithm needs FRONT-to-back order for
// the per-pixel transmittance composite, so we invert here: closer splats
// get larger raw depth values, but we negate so ascending → closer first.
//
// Concretely: front-most splat has the SMALLEST inverted-depth, sort puts
// it at the start of each tile run, the per-pixel composite walks
// start→end and accumulates color front-to-back.
fn pack_key(tile_id: u32, depth_sortable: u32) -> u32 {
    let depth_top20 = (~depth_sortable) >> 12u;
    return (tile_id << 20u) | depth_top20;
}

fn depth_bits_to_sortable_u32(bits: u32) -> u32 {
    if (bits & 0x80000000u) != 0u {
        return ~bits;
    }
    return bits ^ 0x80000000u;
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let r = q.x; let x = q.y; let y = q.z; let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + r*z),       2.0 * (x*z - r*y)),
        vec3<f32>(2.0 * (x*y - r*z),       1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + r*x)),
        vec3<f32>(2.0 * (x*z + r*y),       2.0 * (y*z - r*x),       1.0 - 2.0 * (x*x + y*y)),
    );
}

// -----------------------------------------------------------------------------
// Bind group A: tile_assign / range_extract  (shared because the renderer
// loads + the tile_assign atomic state must persist between dispatches).
// -----------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
// SH-rest coefficients, packed as f16 pairs (two per u32) to halve the
// per-frame bandwidth. `base` is in u32-pair units (23 words/splat); `shc`
// unpacks coefficient `k` of a splat.
@group(0) @binding(2) var<storage, read> sh_rest: array<u32>;

fn shc(base: u32, k: u32) -> f32 {
    let pair = unpack2x16float(sh_rest[base + (k >> 1u)]);
    return select(pair.x, pair.y, (k & 1u) == 1u);
}
// Sort-stage output of the *visible-splat* sort. After the cull+sort, these
// hold the visible splat indices in front-to-back order. tile_assign reads
// `sorted_splat_indices[0..visible]` to find which splats to process.
@group(0) @binding(3) var<storage, read> sorted_splat_indices: array<u32>;
@group(0) @binding(4) var<storage, read> cull_indirect: GpuCullIndirect;
// Tile-entry buffer split into keys + values (matches gaussamer-gpu-sort layout).
@group(0) @binding(5) var<storage, read_write> tile_entry_keys: array<u32>;
@group(0) @binding(6) var<storage, read_write> tile_entry_values: array<u32>;
// Atomic counter for tile-entry allocation. Single u32.
@group(0) @binding(7) var<storage, read_write> tile_entry_count: atomic<u32>;
@group(0) @binding(8) var<uniform> params: TileParams;
// Sort uniforms for the tile sort (post-tile_assign). Written by
// `tile_assign_finalize` so the sort runs over the actual entry count.
@group(0) @binding(9) var<storage, read_write> tile_sort_uniforms: SortUniforms;
@group(0) @binding(10) var<storage, read_write> tile_sort_dispatch_args: array<u32, 3>;
// tile_ranges[tile_id] = (start_index_in_sorted_buffer, end_index_exclusive)
@group(0) @binding(11) var<storage, read_write> tile_ranges: array<vec2<u32>>;

// -----------------------------------------------------------------------------
// init: dispatch (entries_capacity / 256, 1, 1) — zeroes tile_entry_count +
// fills tile_entry_keys with the 0xFFFFFFFF sentinel so tail slots sort to
// the high end. Also fills tile_ranges with (0, 0).
// -----------------------------------------------------------------------------

// Thread idx, packed across 2D workgroup grid (dispatch_y > 1 when the
// linear count exceeds the per-dim 65535 cap). 256 = workgroup_size, 65535 =
// max workgroups_x.
fn flat_thread_idx(gid: vec3<u32>) -> u32 {
    return gid.y * (65535u * 256u) + gid.x;
}

// Init: zero tile_entry_count + tile_ranges only. Don't sentinel the
// tile-entry keys — the indirect-dispatched sort + range_extract both
// clamp to `tile_entry_count`, so unwritten slots are never read.
// Dispatch grid is sized for num_tiles (small — at most a few thousand),
// not for entries_capacity (millions). Saves >100 MB/frame of writes on
// big scenes.
@compute @workgroup_size(256)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = flat_thread_idx(gid);
    if i == 0u {
        atomicStore(&tile_entry_count, 0u);
    }
    let num_tiles = params.tiles_x * params.tiles_y;
    if i < num_tiles {
        tile_ranges[i] = vec2<u32>(0u, 0u);
    }
}

// Per-splat tile-assign: read the (already-sorted) visible splat at position
// `gid.x`, reproduce the projection math from splats.wgsl, compute the screen
// bbox, allocate one tile-entry slot per touched tile.
@compute @workgroup_size(256)
fn tile_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = flat_thread_idx(gid);
    let visible = cull_indirect.instance_count;
    if i >= visible {
        return;
    }
    let g_idx = sorted_splat_indices[i];
    let g = gaussians[g_idx];
    let world_pos = pos_at(g_idx);

    // Clip-space center.
    let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
    if clip_center.w <= 0.01 {
        return;
    }

    // View-space pos for cov2D math (matches splats.wgsl).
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
        return;
    }
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let lambda_max = mid + disc;
    // Fixed 3.5-sigma bbox. The alpha-cutoff radius for opacity=1 sits at
    // ~3.33σ; 3.5σ comfortably covers the (1/255)-alpha contour without
    // overdrawing too many tiles. Lower-opacity splats are conservatively
    // overcovered, but the per-pixel alpha discard inside tile_render
    // skips them at distance.
    let radius_px = 3.5 * sqrt(max(lambda_max, 0.0));

    // Screen-space center from clip_center.
    let ndc_xy = clip_center.xy / clip_center.w;
    let center_px = vec2<f32>(
        (ndc_xy.x * 0.5 + 0.5) * camera.viewport.x,
        // Y flip — wgpu's clip-Y points down in framebuffer space; tile_ids
        // and pixel ids both index from the top.
        (1.0 - (ndc_xy.y * 0.5 + 0.5)) * camera.viewport.y,
    );
    let bbox_min = center_px - vec2<f32>(radius_px);
    let bbox_max = center_px + vec2<f32>(radius_px);

    // Convert pixel-space bbox to tile-space inclusive range.
    let tile_min_x = max(i32(0), i32(floor(bbox_min.x / f32(TILE_SIZE))));
    let tile_min_y = max(i32(0), i32(floor(bbox_min.y / f32(TILE_SIZE))));
    let tile_max_x = min(i32(params.tiles_x) - 1, i32(floor(bbox_max.x / f32(TILE_SIZE))));
    let tile_max_y = min(i32(params.tiles_y) - 1, i32(floor(bbox_max.y / f32(TILE_SIZE))));
    if tile_max_x < tile_min_x || tile_max_y < tile_min_y {
        return;
    }
    let span_x = u32(tile_max_x - tile_min_x + 1);
    let span_y = u32(tile_max_y - tile_min_y + 1);
    let touched = span_x * span_y;
    // Drop giant blobs (big near-camera splats covering more than 64 tiles =
    // 128×128 px equivalent). The 3DGS paper handles them; we don't.
    if touched > MAX_TILES_PER_SPLAT {
        return;
    }

    let depth_sortable = depth_bits_to_sortable_u32(bitcast<u32>(z));

    // Allocate `touched` contiguous slots and write the entries.
    let base_slot = atomicAdd(&tile_entry_count, touched);
    if base_slot + touched > params.entries_capacity {
        // Overflow — silently drop the rest. Counter still includes them, but
        // no out-of-bounds writes happen. Lower the per-splat cap or grow
        // entries_capacity to fix.
        return;
    }

    var slot = base_slot;
    for (var ty = tile_min_y; ty <= tile_max_y; ty = ty + 1) {
        for (var tx = tile_min_x; tx <= tile_max_x; tx = tx + 1) {
            let tile_id = u32(ty) * params.tiles_x + u32(tx);
            tile_entry_keys[slot] = pack_key(tile_id, depth_sortable);
            tile_entry_values[slot] = g_idx;
            slot = slot + 1u;
        }
    }
}

// Single-thread finalize: read tile_entry_count and write the sort uniforms +
// indirect-dispatch args so `record_sort_indirect` only processes the actual
// entry count instead of the full capacity.
@compute @workgroup_size(1)
fn tile_assign_finalize() {
    let n = atomicLoad(&tile_entry_count);
    let clamped = min(n, params.entries_capacity);
    let num_blocks = (clamped + SORT_BLOCK_KEYS - 1u) / SORT_BLOCK_KEYS;
    tile_sort_uniforms.num_keys = clamped;
    tile_sort_uniforms.num_blocks = num_blocks;
    tile_sort_uniforms._pad0 = 0u;
    tile_sort_uniforms._pad1 = 0u;
    tile_sort_dispatch_args[0] = num_blocks;
    tile_sort_dispatch_args[1] = 1u;
    tile_sort_dispatch_args[2] = 1u;
}

// range_extract: 1 thread per sorted tile-entry. The thread whose neighbor
// to the *left* has a different tile_id is the "start" of a run; it walks
// forward to find the run's end (sequentially, but with the radix sort
// having already grouped same-tile entries, the runs are short on average).
//
// Single-thread-per-run pattern keeps the (.x, .y) write of `tile_ranges`
// atomic to the lane that owns the run — no risk of partial-vec2 stomping
// from sibling threads.
@compute @workgroup_size(256)
fn range_extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = flat_thread_idx(gid);
    let n = atomicLoad(&tile_entry_count);
    let count = min(n, params.entries_capacity);
    if i >= count {
        return;
    }
    let key = tile_entry_keys[i];
    let tile = key >> 20u;
    let num_tiles = params.tiles_x * params.tiles_y;
    if tile >= num_tiles {
        return;
    }
    let prev_tile = select(0xFFFFFFFFu, tile_entry_keys[i - 1u] >> 20u, i > 0u);
    if tile == prev_tile {
        return;
    }
    // This is the start of a new run; walk forward to find end.
    var end = i + 1u;
    loop {
        if end >= count {
            break;
        }
        let next_tile = tile_entry_keys[end] >> 20u;
        if next_tile != tile {
            break;
        }
        end = end + 1u;
    }
    tile_ranges[tile] = vec2<u32>(i, end);
}

// -----------------------------------------------------------------------------
// tile_render: 1 workgroup per tile, 16×16 threads = 256 = 1 thread per pixel.
// -----------------------------------------------------------------------------

@group(0) @binding(12) var render_target: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(13) var<storage, read> positions: array<f32>;

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

// Cooperative-load batch buffer for tile_render. Each workgroup thread
// loads ONE splat into shared memory (projecting cov2D / SH once), then
// all 256 threads evaluate every loaded splat against their own pixel.
// Cuts per-pixel work from O(N × cov2d) to O(N × alpha_eval) — alpha
// eval is ~10 FLOPs vs cov2d's ~150.
const BATCH: u32 = 256u;
var<workgroup> batch_center_px: array<vec2<f32>, BATCH>;
var<workgroup> batch_conic: array<vec3<f32>, BATCH>;
var<workgroup> batch_color: array<vec3<f32>, BATCH>;
var<workgroup> batch_opacity: array<f32, BATCH>;

@compute @workgroup_size(16, 16)
fn tile_render(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tile_x = wg.x;
    let tile_y = wg.y;
    let tile_id = tile_y * params.tiles_x + tile_x;
    let px = tile_x * TILE_SIZE + lid.x;
    let py = tile_y * TILE_SIZE + lid.y;
    let inside = px < u32(camera.viewport.x) && py < u32(camera.viewport.y);

    let r = tile_ranges[tile_id];
    let start = r.x;
    let end = r.y;

    let pixel_center = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    var color = vec3<f32>(0.0);
    var trans = 1.0;
    var done = !inside;

    var batch_start = start;
    while batch_start < end {
        let batch_end = min(batch_start + BATCH, end);
        let batch_size = batch_end - batch_start;
        // Cooperative load: thread `lidx` loads splat at offset `batch_start
        // + lidx`. We project cov2D + SH once per splat here, then the
        // per-pixel composite below reuses these.
        if lidx < batch_size {
            let s = batch_start + lidx;
            let g_idx = tile_entry_values[s];
            let g = gaussians[g_idx];
            let world_pos = pos_at(g_idx);
            let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
            // clip.w > 0.01 is guaranteed by tile_assign (which discarded
            // any splat that didn't pass that check).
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
            // det <= 0 splat: tile_assign already filtered, but guard for
            // numerical edge cases by writing a zero-opacity entry.
            let safe_det = max(det, 1e-12);
            let inv_det = 1.0 / safe_det;
            let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);
            let ndc_xy = clip_center.xy / clip_center.w;
            let splat_center_px = vec2<f32>(
                (ndc_xy.x * 0.5 + 0.5) * camera.viewport.x,
                (1.0 - (ndc_xy.y * 0.5 + 0.5)) * camera.viewport.y,
            );
            let opacity = g_opacity(g);
            // Per-splat SH LOD (same 4-tier as splats.wgsl) so the tile path
            // matches the locked goldens.
            let mid = 0.5 * (a + c);
            let disc2 = sqrt(max(mid * mid - det, 0.0));
            let lambda_max = mid + disc2;
            let k_lod = min(3.5, sqrt(max(2.0 * log(255.0 * opacity), 0.0)));
            let radius_px_lod = k_lod * sqrt(max(lambda_max, 0.0));
            let far = clip_center.w > 30.0;
            let sh_cap_med = select(camera.sh_degree, min(camera.sh_degree, 2u), radius_px_lod < 12.0);
            let sh_cap_small = select(sh_cap_med, min(sh_cap_med, 1u), radius_px_lod < 6.0 || far);
            let sh_degree_lod = select(sh_cap_small, 0u, radius_px_lod < 2.5);
            var sh_dir = vec3<f32>(0.0);
            if sh_degree_lod >= 1u {
                let view_dir = normalize(world_pos - camera.eye.xyz);
                sh_dir = (camera.sh_rot_inv * vec4<f32>(view_dir, 0.0)).xyz;
            }
            let sh_base = g_idx * 23u;
            let col = eval_sh(sh_dir, g_sh_dc(g), sh_base, sh_degree_lod);
            let bad = det <= 0.0;
            batch_center_px[lidx] = splat_center_px;
            batch_conic[lidx] = conic;
            batch_color[lidx] = col;
            batch_opacity[lidx] = select(opacity, 0.0, bad);
        }
        workgroupBarrier();

        // Per-pixel composite over the loaded batch.
        if !done {
            for (var k = 0u; k < batch_size; k = k + 1u) {
                let d = pixel_center - batch_center_px[k];
                let dx = d.x;
                let dy = -d.y;
                let cn = batch_conic[k];
                let power = -0.5 * (cn.x * dx * dx + cn.z * dy * dy) - cn.y * dx * dy;
                if power > 0.0 {
                    continue;
                }
                let alpha = batch_opacity[k] * exp(power);
                if alpha < ALPHA_DISCARD {
                    continue;
                }
                let weight = alpha * trans;
                color = color + batch_color[k] * weight;
                trans = trans * (1.0 - alpha);
                if trans < T_MIN {
                    done = true;
                    break;
                }
            }
        }
        workgroupBarrier();

        batch_start = batch_end;
    }

    if inside {
        let final_alpha = 1.0 - trans;
        textureStore(
            render_target,
            vec2<i32>(i32(px), i32(py)),
            vec4<f32>(color, final_alpha),
        );
    }
}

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

fn eval_sh(dir: vec3<f32>, dc: vec3<f32>, base: u32, degree: u32) -> vec3<f32> {
    let x = dir.x; let y = dir.y; let z = dir.z;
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
            SH_C2_0 * xy,
            SH_C2_1 * yz,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * xz,
            SH_C2_4 * (xx - yy),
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
