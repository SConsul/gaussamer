// Prefix sum and stable LSD radix sort. Kernel launches are the only
// synchronization between blocks.
#pragma once

#include "params.h"

#define ITEMS_PER_THREAD 8u
#define BLOCK_ITEMS (BLOCK_THREADS * ITEMS_PER_THREAD)
#define RADIX_DIGITS 256u

// Turns per-thread counts into an exclusive prefix sum and leaves the total in `scratch[0]`.
// `sums` and `scratch` are SHARED arrays of BLOCK_THREADS; the result is in `sums`.
#define BLOCK_SCAN(sums, scratch)                                                     \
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
        EACH_THREAD(t) { scratch[t] = sums[t == 0u ? BLOCK_THREADS - 1u : t - 1u]; }  \
        BARRIER();                                                                    \
        EACH_THREAD(t) { sums[t] = t == 0u ? 0u : scratch[t]; }                       \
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
    BLOCK_SCAN(sums, scratch);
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

#define COUNTER_LANES 8u

// Sorts the block by digit, four bits at a time, then moves each digit's run to its
// place. `histogram` holds the scanned counts.
KERNEL(radix_scatter) {
    // Digit in the low byte and position in the block above it.
    SHARED u32 items_a[BLOCK_ITEMS];
    SHARED u32 items_b[BLOCK_ITEMS];
    // Counts per thread for 16 values: value v is in lane v % 8, in the high half if v >= 8.
    SHARED u32 counters[COUNTER_LANES * BLOCK_THREADS];
    SHARED u32 sums[BLOCK_THREADS];
    SHARED u32 scratch[BLOCK_THREADS];
    SHARED u32 digit_start[RADIX_DIGITS];
    const u32 block = BLOCK_INDEX;
    const u32 begin = block * BLOCK_ITEMS;
    const u32 valid = umin(p.count - begin, BLOCK_ITEMS);

    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            // Padding has the largest digit and comes last, so it stays last.
            const u32 digit = i < valid ? (p.src_keys[begin + i] >> p.radix_shift) & 0xffu : 0xffu;
            items_a[i] = digit | (i << 8);
        }
    }
    BARRIER();

    u32* items = items_a;
    u32* next = items_b;
    for (u32 shift = 0u; shift < 8u; shift += 4u) {
        EACH_THREAD(t) {
            for (u32 lane = 0u; lane < COUNTER_LANES; ++lane) counters[lane * BLOCK_THREADS + t] = 0u;
            for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
                const u32 value = (items[i] >> shift) & 15u;
                counters[value % COUNTER_LANES * BLOCK_THREADS + t] += value < COUNTER_LANES ? 1u : 1u << 16;
            }
        }
        BARRIER();
        // A prefix sum over all lanes: each thread first adds up eight neighbours.
        EACH_THREAD(t) {
            u32 sum = 0u;
            for (u32 i = 0u; i < COUNTER_LANES; ++i) sum += counters[t * COUNTER_LANES + i];
            sums[t] = sum;
        }
        BARRIER();
        BLOCK_SCAN(sums, scratch);
        EACH_THREAD(t) {
            // The high halves come after all the low ones.
            u32 running = sums[t] + (scratch[0] << 16);
            for (u32 i = 0u; i < COUNTER_LANES; ++i) {
                const u32 count = counters[t * COUNTER_LANES + i];
                counters[t * COUNTER_LANES + i] = running;
                running += count;
            }
        }
        BARRIER();
        EACH_THREAD(t) {
            for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
                const u32 value = (items[i] >> shift) & 15u;
                const u32 half = value < COUNTER_LANES ? 0u : 16u;
                u32* counter = &counters[value % COUNTER_LANES * BLOCK_THREADS + t];
                next[(*counter >> half) & 0xffffu] = items[i];
                *counter += 1u << half;
            }
        }
        BARRIER();
        u32* swap = items;
        items = next;
        next = swap;
    }

    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            const u32 digit = items[i] & 0xffu;
            if (i == 0u || (items[i - 1u] & 0xffu) != digit) digit_start[digit] = i;
        }
    }
    BARRIER();
    EACH_THREAD(t) {
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            if (i >= valid) break;
            const u32 digit = items[i] & 0xffu;
            const u32 from = begin + (items[i] >> 8);
            const u32 to = p.histogram[digit * p.radix_blocks + block] + i - digit_start[digit];
            p.dst_keys[to] = p.src_keys[from];
            p.dst_values[to] = p.src_values[from];
        }
    }
}
