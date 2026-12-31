// gaussamer-gpu-sort — 4-pass 8-bit LSD radix sort for (u32 key, u32 value) pairs.
//
// No subgroup ops, no decoupled lookback, no inter-workgroup forward-progress
// assumption. Synchronization between phases happens at dispatch boundaries,
// which every GPU backend honors. Runs on Apple Metal, Vulkan, D3D12, WebGPU.
//
// Per pass (shift = pass * 8):
//   1. `histogram`       — per-block 256-bin digit histogram → block_hist[block][bin].
//   2. `block_scan`      — exclusive scan over blocks for each bin (one workgroup
//                          per bin), writes back to block_hist; sums → bin_totals.
//   3. `bin_scan`        — exclusive scan over the 256 bin_totals → bin_offsets.
//      (block_scan and bin_scan are both correctness-first / serial-per-bin; the
//       parallel-scan optimization is a future PR.)
//   4. `scatter`         — each block reads its keys+values into shared memory,
//                          does a 4-iteration 2-bit-radix stable local sort,
//                          then writes each key to its globally-correct position:
//                            global_pos = bin_offsets[digit]
//                                       + block_hist[block][digit]
//                                       + local_rank_within_digit
//
// Per-pass ping-pongs A↔B. Caller sizes both keys_a/b and values_a/b to
// `num_blocks * BLOCK_KEYS` (a multiple of 2048) so trailing padding keys
// (synthesized as 0xFFFFFFFF, sort to the end) have a write target.

override SHIFT: u32 = 0u;

const BLOCK_KEYS: u32 = 2048u;
const BLOCK_SIZE: u32 = 256u;
const KEYS_PER_THREAD: u32 = 8u; // BLOCK_KEYS / BLOCK_SIZE
const RADIX_BINS: u32 = 256u;

struct Uniforms {
    num_keys: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

// `uni` is a storage buffer (read-only in this shader) so that an external
// compute pass — e.g. the renderer's GPU cull — can write the per-frame
// `num_keys` / `num_blocks` directly into it on the GPU timeline. The
// `record_sort` direct-dispatch path still works: callers populate it via
// `queue.write_buffer` before submitting.
@group(0) @binding(0) var<storage, read> uni: Uniforms;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(3) var<storage, read> values_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> values_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_hist: array<u32>;
@group(0) @binding(6) var<storage, read_write> bin_totals: array<u32>;
@group(0) @binding(7) var<storage, read_write> bin_offsets: array<u32>;

// ---------------------------------------------------------------- histogram

var<workgroup> hist_smem: array<atomic<u32>, RADIX_BINS>;

@compute @workgroup_size(BLOCK_SIZE)
fn histogram(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block_id = wid.x;
    let tid = lid.x;

    atomicStore(&hist_smem[tid], 0u);
    workgroupBarrier();

    let base = block_id * BLOCK_KEYS;
    for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
        let idx = base + tid + i * BLOCK_SIZE;
        if (idx < uni.num_keys) {
            let digit = (keys_in[idx] >> SHIFT) & 0xFFu;
            atomicAdd(&hist_smem[digit], 1u);
        }
    }
    workgroupBarrier();

    block_hist[block_id * RADIX_BINS + tid] = atomicLoad(&hist_smem[tid]);
}

// ---------------------------------------------------------------- block_scan
// One workgroup per bin (256 wgs total). 256 threads cooperatively exclusive-
// scan block_hist[*, bin] across `num_blocks` blocks. Contiguous-stripe
// ownership: thread tid owns block indices [tid*ept, (tid+1)*ept) where
// ept = ceil(num_blocks / BLOCK_SIZE). Two passes over global memory + a
// 256-thread Hillis-Steele on the per-thread sums. Replaces the one-thread
// serial scan that ran ~30× under-saturated on Apple SIMD-groups (32-wide).

var<workgroup> bs_thread_sums: array<u32, BLOCK_SIZE>;

@compute @workgroup_size(BLOCK_SIZE)
fn block_scan(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bin = wid.x;
    let tid = lid.x;
    let num_blocks = uni.num_blocks;

    let ept = (num_blocks + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    let lo = tid * ept;
    let hi = min(lo + ept, num_blocks);

    // Phase 1: per-thread serial sum of its owned stripe.
    var per_thread_sum: u32 = 0u;
    for (var b = lo; b < hi; b = b + 1u) {
        per_thread_sum = per_thread_sum + block_hist[b * RADIX_BINS + bin];
    }
    bs_thread_sums[tid] = per_thread_sum;
    workgroupBarrier();

    // Phase 2: cross-thread Hillis-Steele inclusive scan over per-thread sums.
    var offset: u32 = 1u;
    while (offset < BLOCK_SIZE) {
        let v_self = bs_thread_sums[tid];
        var v_left: u32 = 0u;
        if (tid >= offset) {
            v_left = bs_thread_sums[tid - offset];
        }
        workgroupBarrier();
        bs_thread_sums[tid] = v_self + v_left;
        workgroupBarrier();
        offset = offset * 2u;
    }

    // Total of the bin = inclusive prefix at the last thread.
    if (tid == BLOCK_SIZE - 1u) {
        bin_totals[bin] = bs_thread_sums[BLOCK_SIZE - 1u];
    }
    // Exclusive prefix at thread tid = inclusive at thread tid-1.
    var prev_thread_sum: u32 = 0u;
    if (tid > 0u) {
        prev_thread_sum = bs_thread_sums[tid - 1u];
    }
    workgroupBarrier();

    // Phase 3: per-thread re-scan of its stripe, writing exclusive prefix.
    var running: u32 = prev_thread_sum;
    for (var b = lo; b < hi; b = b + 1u) {
        let idx = b * RADIX_BINS + bin;
        let v = block_hist[idx];
        block_hist[idx] = running;
        running = running + v;
    }
}

// ---------------------------------------------------------------- bin_scan
// Single workgroup of 256 threads. Hillis-Steele exclusive scan over the 256
// bin_totals → bin_offsets[bin] = starting global position for this digit.

var<workgroup> bin_scan_smem: array<u32, RADIX_BINS>;

@compute @workgroup_size(BLOCK_SIZE)
fn bin_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;

    bin_scan_smem[tid] = bin_totals[tid];
    workgroupBarrier();

    var offset: u32 = 1u;
    while (offset < RADIX_BINS) {
        let v_self = bin_scan_smem[tid];
        var v_left: u32 = 0u;
        if (tid >= offset) {
            v_left = bin_scan_smem[tid - offset];
        }
        workgroupBarrier();
        bin_scan_smem[tid] = v_self + v_left;
        workgroupBarrier();
        offset = offset * 2u;
    }

    // Inclusive → exclusive: shift right by one.
    var excl: u32 = 0u;
    if (tid > 0u) {
        excl = bin_scan_smem[tid - 1u];
    }
    workgroupBarrier();
    bin_offsets[tid] = excl;
}

// ---------------------------------------------------------------- scatter
// Each workgroup processes BLOCK_KEYS keys. Pulls keys+values into shared
// memory (padding with 0xFFFFFFFF for out-of-range positions so they sort to
// the high end), then performs a stable in-block sort by the
// active 8-bit digit via 4 iterations of a 2-bit radix split.
//
// After the local sort, sort_keys[local_pos] is in stable digit order. The
// final write computes each key's global position as:
//   global_pos = bin_offsets[digit] + block_hist[block][digit]
//              + (local_pos - digit_starts[digit])

var<workgroup> sort_keys: array<u32, BLOCK_KEYS>;
var<workgroup> sort_values: array<u32, BLOCK_KEYS>;
var<workgroup> thread_counts: array<vec2<u32>, BLOCK_SIZE>;
var<workgroup> row_counts: array<vec2<u32>, 16>;
var<workgroup> digit_starts: array<u32, RADIX_BINS>;

const ROW: u32 = 16u;

// Four 16-bit counters, one per value of a crumb (2 bits).
fn one_hot(crumb: u32) -> vec2<u32> {
    let count = 1u << (16u * (crumb & 1u));
    return select(vec2<u32>(count, 0u), vec2<u32>(0u, count), crumb >= 2u);
}

fn count_of(counts: vec2<u32>, crumb: u32) -> u32 {
    return (counts[crumb >> 1u] >> (16u * (crumb & 1u))) & 0xFFFFu;
}

@compute @workgroup_size(BLOCK_SIZE)
fn scatter(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block_id = wid.x;
    let tid = lid.x;
    let base = block_id * BLOCK_KEYS;

    // 1. Load keys + values into shared memory; pad with 0xFFFFFFFF.
    //    Stride pattern (`tid + i * BLOCK_SIZE`) keeps the global reads
    //    coalesced across the warp; the per-thread "owned" stripe used in
    //    the local sort uses the other (`tid * KEYS_PER_THREAD + i`) pattern.
    //    We re-index inside shared memory so the two views agree.
    for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
        let local_pos = tid + i * BLOCK_SIZE;
        let global_pos = base + local_pos;
        if (global_pos < uni.num_keys) {
            sort_keys[local_pos] = keys_in[global_pos];
            sort_values[local_pos] = values_in[global_pos];
        } else {
            sort_keys[local_pos] = 0xFFFFFFFFu;
            sort_values[local_pos] = 0xFFFFFFFFu;
        }
    }
    workgroupBarrier();

    // 2. Stable local sort by the digit, two bits at a time.
    for (var shift = SHIFT; shift < SHIFT + 8u; shift = shift + 2u) {
        // Ranks among the owned keys of the same crumb, as counts packed by `one_hot`.
        var keys: array<u32, KEYS_PER_THREAD>;
        var values: array<u32, KEYS_PER_THREAD>;
        var ranks: array<vec2<u32>, KEYS_PER_THREAD>;
        var counts = vec2<u32>(0u);
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let pos = tid * KEYS_PER_THREAD + i;
            keys[i] = sort_keys[pos];
            values[i] = sort_values[pos];
            ranks[i] = counts;
            counts += one_hot((keys[i] >> shift) & 3u);
        }
        thread_counts[tid] = counts;
        workgroupBarrier();

        // Exclusive scan over the threads: within rows of 16, then over the rows.
        let row = tid / ROW;
        var before = vec2<u32>(0u);
        for (var t = row * ROW; t < tid; t = t + 1u) {
            before += thread_counts[t];
        }
        if (tid % ROW == ROW - 1u) {
            row_counts[row] = before + counts;
        }
        workgroupBarrier();
        var totals = vec2<u32>(0u);
        for (var r = 0u; r < BLOCK_SIZE / ROW; r = r + 1u) {
            if (r == row) {
                before += totals;
            }
            totals += row_counts[r];
        }

        // Where each crumb starts: keys of smaller crumbs come first.
        let zeros = totals.x & 0xFFFFu;
        let ones = totals.x >> 16u;
        let twos = totals.y & 0xFFFFu;
        let starts = vec4<u32>(0u, zeros, zeros + ones, zeros + ones + twos);
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let crumb = (keys[i] >> shift) & 3u;
            let pos = starts[crumb] + count_of(before + ranks[i], crumb);
            sort_keys[pos] = keys[i];
            sort_values[pos] = values[i];
        }
        workgroupBarrier();
    }

    // 3. Digits are contiguous now, so each one starts where its predecessor differs.
    for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
        let pos = tid * KEYS_PER_THREAD + i;
        let digit = (sort_keys[pos] >> SHIFT) & 0xFFu;
        if (pos == 0u || ((sort_keys[max(pos, 1u) - 1u] >> SHIFT) & 0xFFu) != digit) {
            digit_starts[digit] = pos;
        }
    }
    workgroupBarrier();

    // 4. Write to global, using the stable in-block order produced by step 2.
    for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
        let pos = tid * KEYS_PER_THREAD + i;
        let key = sort_keys[pos];
        let value = sort_values[pos];
        let digit = (key >> SHIFT) & 0xFFu;
        let local_rank = pos - digit_starts[digit];
        let global_pos = bin_offsets[digit]
            + block_hist[block_id * RADIX_BINS + digit]
            + local_rank;
        keys_out[global_pos] = key;
        values_out[global_pos] = value;
    }
}
