// Prefix sum and stable LSD radix sort. Kernel launches are the only
// synchronization between blocks.
#pragma once

#include "params.h"

#define ITEMS_PER_THREAD 8u
#define BLOCK_ITEMS (BLOCK_THREADS * ITEMS_PER_THREAD)
#define RADIX_DIGITS 256u

// Turns per-thread counts into an exclusive prefix sum and leaves the total in `total`.
// `sums` and `scratch` are SHARED arrays of BLOCK_THREADS; the result is in `sums`.
#define BLOCK_SCAN(sums, scratch, total)                                              \
    do {                                                                              \
        u32* from_ = sums;                                                            \
        u32* to_ = scratch;                                                           \
        for (u32 reach = 1u; reach < BLOCK_THREADS; reach *= 2u) {                    \
            EACH_THREAD(t) { to_[t] = from_[t] + (t >= reach ? from_[t - reach] : 0u); } \
            BARRIER();                                                                \
            u32* swap_ = from_;                                                       \
            from_ = to_;                                                              \
            to_ = swap_;                                                              \
        }                                                                             \
        /* Eight steps: the inclusive sums are back in `sums`. */                     \
        EACH_THREAD(t) {                                                              \
            scratch[t] = t == 0u ? 0u : sums[t - 1u];                                 \
            if (t == BLOCK_THREADS - 1u) total[0] = sums[t];                          \
        }                                                                             \
        BARRIER();                                                                    \
        EACH_THREAD(t) { sums[t] = scratch[t]; }                                      \
        BARRIER();                                                                    \
    } while (0)

KERNEL(scan_reduce) {
    SHARED u32 total[1];
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) { if (t == 0u) total[0] = 0u; }
    BARRIER();
    EACH_THREAD(t) {
        u32 sum = 0u;
        for (u32 i = 0u; i < ITEMS_PER_THREAD; ++i) {
            const u32 at = block * BLOCK_ITEMS + t * ITEMS_PER_THREAD + i;
            if (at < p.count) sum += p.scan[at];
        }
        atomic_add(&total[0], sum);
    }
    BARRIER();
    EACH_THREAD(t) { if (t == 0u) p.scan_sums[block] = total[0]; }
}

// Exclusive prefix sum in place. `scan_sums` holds the start of each block, or is
// null when there is one block.
KERNEL(scan_apply) {
    SHARED u32 sums[BLOCK_THREADS];
    SHARED u32 scratch[BLOCK_THREADS];
    SHARED u32 total[1];
    const u32 block = BLOCK_INDEX;
    const u32 base = p.scan_sums ? p.scan_sums[block] : 0u;
    EACH_THREAD(t) {
        sums[t] = 0u;
        for (u32 i = 0u; i < ITEMS_PER_THREAD; ++i) {
            const u32 at = block * BLOCK_ITEMS + t * ITEMS_PER_THREAD + i;
            if (at < p.count) sums[t] += p.scan[at];
        }
    }
    BARRIER();
    BLOCK_SCAN(sums, scratch, total);
    EACH_THREAD(t) {
        u32 running = base + sums[t];
        for (u32 i = 0u; i < ITEMS_PER_THREAD; ++i) {
            const u32 at = block * BLOCK_ITEMS + t * ITEMS_PER_THREAD + i;
            if (at >= p.count) break;
            const u32 value = p.scan[at];
            p.scan[at] = running;
            running += value;
        }
    }
}

KERNEL(radix_count) {
    SHARED u32 digits[RADIX_DIGITS];
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) { digits[t] = 0u; }
    BARRIER();
    EACH_THREAD(t) {
        for (u32 i = 0u; i < ITEMS_PER_THREAD; ++i) {
            const u32 at = block * BLOCK_ITEMS + t * ITEMS_PER_THREAD + i;
            if (at < p.count) atomic_add(&digits[(p.src_keys[at] >> p.radix_shift) & 0xffu], 1u);
        }
    }
    BARRIER();
    EACH_THREAD(t) { p.histogram[t * p.radix_blocks + block] = digits[t]; }
}

// Sorts the block by digit one bit at a time, then moves each digit's run to its
// place. `histogram` holds the scanned counts.
KERNEL(radix_scatter) {
    SHARED u32 keys_a[BLOCK_ITEMS];
    SHARED u32 keys_b[BLOCK_ITEMS];
    SHARED u32 values_a[BLOCK_ITEMS];
    SHARED u32 values_b[BLOCK_ITEMS];
    SHARED u32 zeros[BLOCK_THREADS];
    SHARED u32 scratch[BLOCK_THREADS];
    SHARED u32 digit_start[RADIX_DIGITS];
    SHARED u32 total[1];
    const u32 block = BLOCK_INDEX;
    const u32 begin = block * BLOCK_ITEMS;
    const u32 valid = umin(p.count - begin, BLOCK_ITEMS);

    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            // Padding has the largest key and comes last, so it stays last.
            keys_a[i] = i < valid ? p.src_keys[begin + i] : 0xffffffffu;
            values_a[i] = i < valid ? p.src_values[begin + i] : 0u;
        }
    }
    BARRIER();

    u32* keys = keys_a;
    u32* values = values_a;
    u32* next_keys = keys_b;
    u32* next_values = values_b;
    for (u32 bit = p.radix_shift; bit < p.radix_shift + 8u; ++bit) {
        EACH_THREAD(t) {
            u32 count = 0u;
            for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
                count += 1u - ((keys[i] >> bit) & 1u);
            }
            zeros[t] = count;
        }
        BARRIER();
        BLOCK_SCAN(zeros, scratch, total);
        EACH_THREAD(t) {
            u32 zeros_before = zeros[t];
            for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
                const bool one = (keys[i] >> bit) & 1u;
                const u32 to = one ? total[0] + i - zeros_before : zeros_before;
                next_keys[to] = keys[i];
                next_values[to] = values[i];
                if (!one) ++zeros_before;
            }
        }
        BARRIER();
        u32* swap_keys = keys;
        u32* swap_values = values;
        keys = next_keys;
        values = next_values;
        next_keys = swap_keys;
        next_values = swap_values;
    }

    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            const u32 digit = (keys[i] >> p.radix_shift) & 0xffu;
            if (i == 0u || ((keys[i - 1u] >> p.radix_shift) & 0xffu) != digit) digit_start[digit] = i;
        }
    }
    BARRIER();
    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            if (i >= valid) break;
            const u32 digit = (keys[i] >> p.radix_shift) & 0xffu;
            const u32 to = p.histogram[digit * p.radix_blocks + block] + i - digit_start[digit];
            p.dst_keys[to] = keys[i];
            p.dst_values[to] = values[i];
        }
    }
}
