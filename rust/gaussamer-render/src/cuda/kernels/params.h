// Mirrors `params.rs`. Every kernel takes the same block and reads what it needs.
#pragma once

#include "platform.h"

// Column-major matrices; the layout of `SplatsCameraUbo`.
struct CameraParams {
    float view_proj[16];
    float view[16];
    float sh_rot_inv[16];
    float eye[4];
    float viewport[2];
    float focal[2];
    float screen_to_view[2];
    u32 sh_degree;
    float foveated_strength;
    float depth_key_min;
    float depth_key_inv_range;
    float pad[2];
};

// What culling reads of every splat.
struct alignas(16) CullRow {
    float position[3];
    // f16 pair: the largest scale and the opacity.
    u32 scale_opacity;
};

// f16 pairs; the layout of `GaussianGpu`.
struct Gaussian {
    u32 rot_wx;
    u32 rot_yz;
    u32 scale_xy;
    u32 scale_z_op;
    u32 sh_dc_rg;
    u32 sh_dc_b;
};

// A visible splat, projected to the screen. Aligned so that it loads four words at a time.
struct alignas(16) Splat {
    float center[2];
    float conic[3];
    float alpha_floor;
    // Opacity over `1 - alpha_floor`.
    float alpha_scale;
    float color[3];
    // Inclusive range of tiles the splat touches, x in the low half and y in the high.
    u32 tile_min;
    u32 tile_max;
};

struct Counters {
    u64 tile_pairs;
    u32 visible;
    u32 pad;
};

struct Params {
    CameraParams camera;

    const CullRow* cull_rows;
    const Gaussian* gaussians;
    const u32* sh_rest;
    Counters* counters;
    Splat* splats;

    const u32* src_keys;
    const u32* src_values;
    u32* dst_keys;
    u32* dst_values;
    u32* histogram;

    u32* scan;
    u32* scan_sums;

    // Indices of the visible splats, and their running total per `cull` block.
    u32* visible;
    u32* visible_sums;
    u32* pair_offsets;
    u32* tile_ranges;
    u32* pixels;

    // Items the kernel processes.
    u32 count;
    u32 radix_shift;
    u32 radix_blocks;
    u32 tiles_x;
    u32 tiles_y;
    u32 width;
    u32 height;
    u32 pad;
};
