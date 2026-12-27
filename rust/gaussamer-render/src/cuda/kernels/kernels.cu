// Tile-based gaussian splat rasterizer. `Renderer::render` in `mod.rs` launches
// these kernels in order.

#include "params.h"
#include "project.h"
#include "sort.h"

// Lower than one step of an 8-bit channel.
#define MIN_TRANSMITTANCE 0.001f

#define HIDDEN 0xffffffffu
#define HAS_COUNT 0x40000000u
#define HAS_TOTAL 0x80000000u

// Returns the sum of `count` over the blocks before this one, by walking back to the
// nearest block that knows its own total. Blocks start in order, so none waits forever.
FN u32 sum_before(u32* sums, u32 block, u32 count) {
    u32 before = 0u;
    if (block > 0u) {
        store_shared_word(&sums[block], HAS_COUNT | count);
        u32 found = 0u;
        for (u32 at = block; !(found & HAS_TOTAL);) {
            --at;
            do found = load_shared_word(&sums[at]);
            while (found == 0u);
            before += found & (HAS_COUNT - 1u);
        }
    }
    store_shared_word(&sums[block], HAS_TOTAL | (before + count));
    return before;
}

// Lists the visible splats, last one first: a stable sort then needs no tie-breaker.
KERNEL(cull) {
    SHARED u32 keys[BLOCK_ITEMS];
    SHARED u32 slots[BLOCK_THREADS];
    SHARED u32 scratch[BLOCK_THREADS];
    SHARED u32 tile_pairs[1];
    SHARED u32 first_slot[1];
    const u32 begin = BLOCK_INDEX * BLOCK_ITEMS;
    EACH_THREAD(t) { if (t == 0u) tile_pairs[0] = 0u; }
    BARRIER();
    EACH_THREAD(t) {
        u32 visible = 0u, pairs = 0u;
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            keys[i] = HIDDEN;
            Shape shape;
            if (begin + i >= p.count || !find_shape(p, p.count - 1u - begin - i, &shape)) continue;
            keys[i] = sort_key(p.camera, shape);
            const u32 min = tile_min(p, shape), max = tile_max(p, shape);
            pairs += columns(min, max) * rows(min, max);
            ++visible;
        }
        slots[t] = visible;
        atomic_add(&tile_pairs[0], pairs);
    }
    BARRIER();
    BLOCK_SCAN(slots, scratch);
    EACH_THREAD(t) {
        if (t != 0u) continue;
        const u32 visible = scratch[0];
        first_slot[0] = sum_before(p.visible_sums, BLOCK_INDEX, visible);
        if (visible > 0u) {
            atomic_add(&p.counters->tile_pairs, (u64)tile_pairs[0]);
            atomic_add(&p.counters->visible, visible);
        }
    }
    BARRIER();
    EACH_THREAD(t) {
        u32 slot = first_slot[0] + slots[t];
        for (u32 i = t * ITEMS_PER_THREAD; i < (t + 1u) * ITEMS_PER_THREAD; ++i) {
            if (keys[i] == HIDDEN) continue;
            p.visible[slot] = p.count - 1u - begin - i;
            p.dst_keys[slot] = keys[i];
            p.dst_values[slot] = slot;
            ++slot;
        }
    }
}

KERNEL(project) {
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) {
        const u32 slot = block * BLOCK_THREADS + t;
        if (slot >= p.count) continue;
        const u32 index = p.visible[slot];
        Shape shape;
        find_shape(p, index, &shape);
        p.splats[slot] = shade(p, index, shape);
    }
}

// Writes how many tiles each depth-sorted splat touches.
KERNEL(count_pairs) {
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) {
        const u32 rank = block * BLOCK_THREADS + t;
        if (rank >= p.count) continue;
        const Splat& splat = p.splats[p.src_values[rank]];
        p.pair_offsets[rank] = tile_columns(splat) * tile_rows(splat);
    }
}

// Writes one (tile, splat) pair per thread, which keeps large splats from
// stalling a block. `count` is the number of pairs and `radix_blocks` the number of splats.
KERNEL(emit_pairs) {
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) {
        const u32 pair = block * BLOCK_THREADS + t;
        if (pair >= p.count) continue;
        // The last splat whose first pair is at or before this one.
        u32 lo = 0u, hi = p.radix_blocks;
        while (hi - lo > 1u) {
            const u32 middle = lo + (hi - lo) / 2u;
            if (p.pair_offsets[middle] <= pair) lo = middle;
            else hi = middle;
        }
        const u32 slot = p.src_values[lo];
        const Splat& splat = p.splats[slot];
        const u32 nth = pair - p.pair_offsets[lo];
        const u32 columns = tile_columns(splat);
        const u32 x = (splat.tile_min & 0xffffu) + nth % columns;
        const u32 y = (splat.tile_min >> 16) + nth / columns;
        p.dst_keys[pair] = y * p.tiles_x + x;
        p.dst_values[pair] = slot;
    }
}

// Finds each tile's run in the sorted pairs. Tiles without one keep a zeroed range.
KERNEL(find_tile_ranges) {
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) {
        const u32 pair = block * BLOCK_THREADS + t;
        if (pair >= p.count) continue;
        const u32 tile = p.src_keys[pair];
        if (pair == 0u || p.src_keys[pair - 1u] != tile) p.tile_ranges[2u * tile] = pair;
        if (pair == p.count - 1u || p.src_keys[pair + 1u] != tile) p.tile_ranges[2u * tile + 1u] = pair + 1u;
    }
}

FN u32 to_unorm8(float value) { return (u32)(clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f); }

struct Pixel {
    float red, green, blue, transmittance;
};

// One block per tile, one thread per pixel, blending front to back.
//
// The threads first fetch a splat each into shared memory. Reading them one by one from
// global memory would make the time of the fullest tile that of the whole frame.
KERNEL(raster) {
    SHARED Splat batch[BLOCK_THREADS];
    // Whether any pixel is still transparent; batches alternate between the two.
    SHARED u32 open[2];
    PRIVATE(Pixel, pixel);
    const u32 tile = BLOCK_INDEX;
    const u32 begin = p.tile_ranges[2u * tile];
    const u32 end = p.tile_ranges[2u * tile + 1u];
    const u32 left = (tile % p.tiles_x) * TILE_SIZE;
    const u32 top = (tile / p.tiles_x) * TILE_SIZE;
    EACH_THREAD(t) {
        (void)t;
        OWN(pixel) = {0.0f, 0.0f, 0.0f, 1.0f};
    }
    for (u32 first = begin, side = 0u; first < end; first += BLOCK_THREADS, side ^= 1u) {
        const u32 count = umin(end - first, BLOCK_THREADS);
        EACH_THREAD(t) {
            if (t < count) batch[t] = p.splats[p.src_values[first + t]];
            if (t == 0u) open[side] = 0u;
        }
        BARRIER();
        EACH_THREAD(t) {
            Pixel own = OWN(pixel);
            const float x = (float)(left + t % TILE_SIZE) + 0.5f;
            const float y = (float)(top + t / TILE_SIZE) + 0.5f;
            for (u32 i = 0u; i < count && own.transmittance > MIN_TRANSMITTANCE; ++i) {
                const Splat& s = batch[i];
                const float dx = x - s.center[0], dy = y - s.center[1];
                const float power = -0.5f * (s.conic[0] * dx * dx + s.conic[2] * dy * dy) - s.conic[1] * dx * dy;
                const float falloff = (expf(power) - s.alpha_floor) * s.alpha_scale;
                if (falloff <= 0.0f) continue;
                const float weight = own.transmittance * falloff;
                own.red += weight * s.color[0];
                own.green += weight * s.color[1];
                own.blue += weight * s.color[2];
                own.transmittance -= weight;
            }
            if (own.transmittance > MIN_TRANSMITTANCE) store_shared_word(&open[side], 1u);
            OWN(pixel) = own;
        }
        BARRIER();
        if (!open[side]) break;
    }
    EACH_THREAD(t) {
        const u32 px = left + t % TILE_SIZE, py = top + t / TILE_SIZE;
        if (px >= p.width || py >= p.height) continue;
        // The background of the wgpu renderer.
        const Pixel own = OWN(pixel);
        const float red = own.red + own.transmittance * 0.02f;
        const float green = own.green + own.transmittance * 0.02f;
        const float blue = own.blue + own.transmittance * 0.04f;
        p.pixels[py * p.width + px] =
            to_unorm8(red) | (to_unorm8(green) << 8) | (to_unorm8(blue) << 16) | 0xff000000u;
    }
}
