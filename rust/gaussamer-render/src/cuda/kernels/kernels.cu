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

// Keeps the visible splats, last one first: a stable sort then needs no tie-breaker.
KERNEL(project) {
    SHARED Splat splats[BLOCK_THREADS];
    SHARED u32 keys[BLOCK_THREADS];
    SHARED u32 slots[BLOCK_THREADS];
    SHARED u32 scratch[BLOCK_THREADS];
    SHARED u32 total[1];
    SHARED u32 tile_pairs[1];
    SHARED u32 first_slot[1];
    const u32 block = BLOCK_INDEX;
    EACH_THREAD(t) { if (t == 0u) tile_pairs[0] = 0u; }
    BARRIER();
    EACH_THREAD(t) {
        const u32 nth = block * BLOCK_THREADS + t;
        slots[t] = 0u;
        keys[t] = HIDDEN;
        if (nth >= p.count) continue;
        Splat splat;
        u32 key;
        if (!project_splat(p, p.count - 1u - nth, &splat, &key)) continue;
        splats[t] = splat;
        keys[t] = key;
        slots[t] = 1u;
        atomic_add(&tile_pairs[0], tile_columns(splat) * tile_rows(splat));
    }
    BARRIER();
    BLOCK_SCAN(slots, scratch, total);
    EACH_THREAD(t) {
        if (t != 0u) continue;
        first_slot[0] = sum_before(p.visible_sums, block, total[0]);
        if (total[0] > 0u) {
            atomic_add(&p.counters->tile_pairs, (u64)tile_pairs[0]);
            atomic_add(&p.counters->visible, total[0]);
        }
    }
    BARRIER();
    EACH_THREAD(t) {
        if (keys[t] == HIDDEN) continue;
        const u32 slot = first_slot[0] + slots[t];
        p.splats[slot] = splats[t];
        p.dst_keys[slot] = keys[t];
        p.dst_values[slot] = slot;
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

// One block per tile, one thread per pixel, blending front to back.
KERNEL(raster) {
    const u32 tile = BLOCK_INDEX;
    const u32 begin = p.tile_ranges[2u * tile];
    const u32 end = p.tile_ranges[2u * tile + 1u];
    EACH_THREAD(t) {
        const u32 px = (tile % p.tiles_x) * TILE_SIZE + t % TILE_SIZE;
        const u32 py = (tile / p.tiles_x) * TILE_SIZE + t / TILE_SIZE;
        if (px >= p.width || py >= p.height) continue;
        const float x = (float)px + 0.5f, y = (float)py + 0.5f;
        float red = 0.0f, green = 0.0f, blue = 0.0f, transmittance = 1.0f;
        for (u32 pair = begin; pair < end && transmittance > MIN_TRANSMITTANCE; ++pair) {
            const Splat s = p.splats[p.src_values[pair]];
            const float dx = x - s.center[0], dy = y - s.center[1];
            const float power = -0.5f * (s.conic[0] * dx * dx + s.conic[2] * dy * dy) - s.conic[1] * dx * dy;
            const float falloff = (expf(power) - s.alpha_floor) * s.alpha_scale;
            if (falloff <= 0.0f) continue;
            const float weight = transmittance * falloff;
            red += weight * s.color[0];
            green += weight * s.color[1];
            blue += weight * s.color[2];
            transmittance -= weight;
        }
        // The background of the wgpu renderer.
        red += transmittance * 0.02f;
        green += transmittance * 0.02f;
        blue += transmittance * 0.04f;
        p.pixels[py * p.width + px] =
            to_unorm8(red) | (to_unorm8(green) << 8) | (to_unorm8(blue) << 16) | 0xff000000u;
    }
}
