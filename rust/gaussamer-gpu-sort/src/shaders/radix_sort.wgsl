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
//                          does an 8-iteration 1-bit-radix stable local sort,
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
// the high end), computes the per-block 256-bin histogram + its exclusive
// scan locally (digit_starts), then performs a stable in-block sort by the
// active 8-bit digit via 8 iterations of 1-bit radix split. Each iteration
// is a parallel exclusive scan of the bit-array followed by a scatter that
// writes 0-bit keys to the front and 1-bit keys to the back.
//
// After the local sort, sort_keys[local_pos] is in stable digit order. The
// final write computes each key's global position as:
//   global_pos = bin_offsets[digit] + block_hist[block][digit]
//              + (local_pos - digit_starts[digit])

var<workgroup> sort_keys: array<u32, BLOCK_KEYS>;
var<workgroup> sort_values: array<u32, BLOCK_KEYS>;
var<workgroup> bit_scan: array<u32, BLOCK_KEYS>;
var<workgroup> thread_sums: array<u32, BLOCK_SIZE>;
var<workgroup> local_hist: array<atomic<u32>, RADIX_BINS>;
var<workgroup> digit_starts: array<u32, RADIX_BINS>;
var<workgroup> total_ones: u32;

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

    // 2. Local histogram of digits, all in shared memory.
    atomicStore(&local_hist[tid], 0u);
    workgroupBarrier();

    for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
        let pos = tid * KEYS_PER_THREAD + i;
        let digit = (sort_keys[pos] >> SHIFT) & 0xFFu;
        atomicAdd(&local_hist[digit], 1u);
    }
    workgroupBarrier();

    // 3. Exclusive scan local_hist → digit_starts[256] (Hillis-Steele).
    digit_starts[tid] = atomicLoad(&local_hist[tid]);
    workgroupBarrier();

    var hs_offset: u32 = 1u;
    while (hs_offset < RADIX_BINS) {
        let v_self = digit_starts[tid];
        var v_left: u32 = 0u;
        if (tid >= hs_offset) {
            v_left = digit_starts[tid - hs_offset];
        }
        workgroupBarrier();
        digit_starts[tid] = v_self + v_left;
        workgroupBarrier();
        hs_offset = hs_offset * 2u;
    }
    var dstart_excl: u32 = 0u;
    if (tid > 0u) {
        dstart_excl = digit_starts[tid - 1u];
    }
    workgroupBarrier();
    digit_starts[tid] = dstart_excl;
    workgroupBarrier();

    // 4. 8-iteration 1-bit local sort. Stable: each 1-bit split is a stable
    //    partition (0-keys preserve relative order, 1-keys preserve relative
    //    order), and composing 8 of them gives a stable 8-bit-digit sort.
    for (var bit_idx = 0u; bit_idx < 8u; bit_idx = bit_idx + 1u) {
        // 4a. Stamp bit-value for each owned position.
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let pos = tid * KEYS_PER_THREAD + i;
            let bit_val = (sort_keys[pos] >> (SHIFT + bit_idx)) & 1u;
            bit_scan[pos] = bit_val;
        }
        workgroupBarrier();

        // 4b. Block-wide exclusive scan of bit_scan[0..BLOCK_KEYS).
        //     Phase 1: per-thread serial scan over its KEYS_PER_THREAD stripe.
        var per_thread_sum: u32 = 0u;
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let pos = tid * KEYS_PER_THREAD + i;
            let v = bit_scan[pos];
            bit_scan[pos] = per_thread_sum;
            per_thread_sum = per_thread_sum + v;
        }
        workgroupBarrier();

        // Phase 2: cross-thread Hillis-Steele over per-thread sums.
        thread_sums[tid] = per_thread_sum;
        workgroupBarrier();

        var ts_offset: u32 = 1u;
        while (ts_offset < BLOCK_SIZE) {
            let v_self = thread_sums[tid];
            var v_left: u32 = 0u;
            if (tid >= ts_offset) {
                v_left = thread_sums[tid - ts_offset];
            }
            workgroupBarrier();
            thread_sums[tid] = v_self + v_left;
            workgroupBarrier();
            ts_offset = ts_offset * 2u;
        }
        // thread_sums[tid] is now the inclusive prefix sum at thread tid.
        if (tid == BLOCK_SIZE - 1u) {
            total_ones = thread_sums[BLOCK_SIZE - 1u];
        }

        var prev_thread_sum: u32 = 0u;
        if (tid > 0u) {
            prev_thread_sum = thread_sums[tid - 1u];
        }
        workgroupBarrier();

        // Phase 3: add per-thread prefix back into the owned stripe.
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let pos = tid * KEYS_PER_THREAD + i;
            bit_scan[pos] = bit_scan[pos] + prev_thread_sum;
        }
        workgroupBarrier();

        // 4c. Compute new positions and stage keys+values in registers.
        let total_zeros = BLOCK_KEYS - total_ones;
        var my_keys: array<u32, KEYS_PER_THREAD>;
        var my_values: array<u32, KEYS_PER_THREAD>;
        var my_new_pos: array<u32, KEYS_PER_THREAD>;
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            let pos = tid * KEYS_PER_THREAD + i;
            my_keys[i] = sort_keys[pos];
            my_values[i] = sort_values[pos];
            let bit_val = (my_keys[i] >> (SHIFT + bit_idx)) & 1u;
            let ones_before = bit_scan[pos];
            if (bit_val == 0u) {
                my_new_pos[i] = pos - ones_before;
            } else {
                my_new_pos[i] = total_zeros + ones_before;
            }
        }
        workgroupBarrier();

        // 4d. Write to new positions.
        for (var i = 0u; i < KEYS_PER_THREAD; i = i + 1u) {
            sort_keys[my_new_pos[i]] = my_keys[i];
            sort_values[my_new_pos[i]] = my_values[i];
        }
        workgroupBarrier();
    }

    // 5. Write to global, using the stable in-block order produced by step 4.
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
