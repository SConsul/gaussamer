// Culls and projects splats. Port of `project` and `eval_sh` in the WGSL shaders.
#pragma once

#include "params.h"

#define TILE_SIZE 16u
#define SH_REST_WORDS 23u
#define DEPTH_KEY_TAIL 0.125f

struct Vec3 {
    float x, y, z;
};

FN float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

FN float half_to_float(u32 half) {
    // Rebiases the exponent by multiplying with 2^112, which also covers subnormals.
    float magnitude = bits_to_float((half & 0x7fffu) << 13) * 5.192296858534828e33f;
    return (half & 0x8000u) ? -magnitude : magnitude;
}
FN float low(u32 pair) { return half_to_float(pair & 0xffffu); }
FN float high(u32 pair) { return half_to_float(pair >> 16); }

FN float sh(const u32* rest, u32 k) { return (k & 1u) ? high(rest[k >> 1]) : low(rest[k >> 1]); }

// Larger is nearer.
FN u32 depth_key(const CameraParams& camera, float view_z) {
    float t = (view_z - camera.depth_key_min) * camera.depth_key_inv_range;
    float depth;
    if (t < 0.0f) {
        depth = DEPTH_KEY_TAIL / (1.0f - t);
    } else if (t > 1.0f) {
        depth = 1.0f - DEPTH_KEY_TAIL / t;
    } else {
        depth = DEPTH_KEY_TAIL + t * (1.0f - 2.0f * DEPTH_KEY_TAIL);
    }
    return (u32)(depth * 65535.0f);
}

FN u32 lod_sh_degree(u32 degree, float radius, float distance) {
    if (radius < 0.5f) return 0u;
    if (radius < 6.0f || distance > 30.0f) return umin(degree, 1u);
    if (radius < 12.0f) return umin(degree, 2u);
    return degree;
}

FN void eval_sh(const u32* rest, u32 degree, Vec3 d, const float dc[3], float out[3]) {
    float basis[15];
    float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
    u32 terms = (degree + 1u) * (degree + 1u) - 1u;
    if (degree >= 1u) {
        basis[0] = -0.48860251f * d.y;
        basis[1] = 0.48860251f * d.z;
        basis[2] = -0.48860251f * d.x;
    }
    if (degree >= 2u) {
        basis[3] = 1.0925484f * d.x * d.y;
        basis[4] = -1.0925484f * d.y * d.z;
        basis[5] = 0.31539157f * (2.0f * zz - xx - yy);
        basis[6] = -1.0925484f * d.x * d.z;
        basis[7] = 0.54627418f * (xx - yy);
    }
    if (degree >= 3u) {
        basis[8] = -0.5900436f * d.y * (3.0f * xx - yy);
        basis[9] = 2.8906114f * d.x * d.y * d.z;
        basis[10] = -0.4570458f * d.y * (4.0f * zz - xx - yy);
        basis[11] = 0.3731763f * d.z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        basis[12] = -0.4570458f * d.x * (4.0f * zz - xx - yy);
        basis[13] = 1.4453057f * d.z * (xx - yy);
        basis[14] = -0.5900436f * d.x * (xx - 3.0f * yy);
    }
    for (u32 channel = 0u; channel < 3u; ++channel) {
        float value = 0.2820948f * dc[channel];
        for (u32 k = 0u; k < terms; ++k) value += basis[k] * sh(rest, 15u * channel + k);
        out[channel] = fmaxf(value + 0.5f, 0.0f);
    }
}

FN u32 tile_of(float pixel, u32 tiles) {
    return (u32)clamp(floorf(pixel / (float)TILE_SIZE), 0.0f, (float)(tiles - 1u));
}

// A splat's ellipse on the screen, in pixels.
struct Shape {
    float a, b, c, det;
    float center_x, center_y;
    // Half-size of the bounding box.
    float ext_x, ext_y;
    float radius, sigmas;
    float distance, opacity;
};

// Returns whether the splat is visible.
FN bool find_shape(const Params& p, u32 index, Shape* out) {
    const CameraParams& camera = p.camera;
    const CullRow row = p.cull_rows[index];
    const float* pos = row.position;
    const float* vp = camera.view_proj;
    const float clip_x = vp[0] * pos[0] + vp[4] * pos[1] + vp[8] * pos[2] + vp[12];
    const float clip_y = vp[1] * pos[0] + vp[5] * pos[1] + vp[9] * pos[2] + vp[13];
    const float clip_z = vp[2] * pos[0] + vp[6] * pos[1] + vp[10] * pos[2] + vp[14];
    const float clip_w = vp[3] * pos[0] + vp[7] * pos[1] + vp[11] * pos[2] + vp[15];
    const float opacity = high(row.scale_opacity);
    if (clip_w <= 0.01f || clip_z < 0.0f || clip_z > clip_w || opacity < 0.01f
        || fabsf(clip_x) > 1.5f * clip_w || fabsf(clip_y) > 1.5f * clip_w) {
        return false;
    }

    // Rows of the projection's Jacobian times the view rotation.
    const float view_x = clip_x * camera.screen_to_view[0];
    const float view_y = clip_y * camera.screen_to_view[1];
    const float inv_z = -1.0f / clip_w;
    const float ndc_x = clip_x / clip_w, ndc_y = clip_y / clip_w;
    const float importance = 2.0f * (camera.viewport[1] / 720.0f)
        * (1.0f + camera.foveated_strength * (ndc_x * ndc_x + ndc_y * ndc_y));
    // No orientation can make the splat larger than this, so most can skip the full projection.
    const float max_sigma = low(row.scale_opacity) * fmaxf(camera.focal[0], camera.focal[1]) * inv_z;
    const float off_axis = 1.0f + (view_x * view_x + view_y * view_y) * inv_z * inv_z;
    const float max_radius = 3.0f * sqrtf(0.3f + max_sigma * max_sigma * off_axis);
    if (1.001f * max_radius * opacity < importance) return false;

    const Gaussian g = p.gaussians[index];
    const float* v = camera.view;
    const float jx = camera.focal[0] * inv_z, jxz = -jx * view_x * inv_z;
    const float jy = camera.focal[1] * inv_z, jyz = -jy * view_y * inv_z;
    const Vec3 row_x = {jx * v[0] + jxz * v[2], jx * v[4] + jxz * v[6], jx * v[8] + jxz * v[10]};
    const Vec3 row_y = {jy * v[1] + jyz * v[2], jy * v[5] + jyz * v[6], jy * v[9] + jyz * v[10]};

    const float r = low(g.rot_wx), x = high(g.rot_wx), y = low(g.rot_yz), z = high(g.rot_yz);
    const Vec3 axes[3] = {
        {1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + r * z), 2.0f * (x * z - r * y)},
        {2.0f * (x * y - r * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + r * x)},
        {2.0f * (x * z + r * y), 2.0f * (y * z - r * x), 1.0f - 2.0f * (x * x + y * y)},
    };
    const float scale[3] = {low(g.scale_xy), high(g.scale_xy), low(g.scale_z_op)};
    float a = 0.3f, b = 0.0f, c = 0.3f;
    for (u32 i = 0u; i < 3u; ++i) {
        const float tx = dot3(row_x, axes[i]) * scale[i];
        const float ty = dot3(row_y, axes[i]) * scale[i];
        a += tx * tx;
        b += tx * ty;
        c += ty * ty;
    }
    const float det = a * c - b * b;
    if (!(det > 0.0f)) return false;

    const float mid = 0.5f * (a + c);
    const float disc = sqrtf(fmaxf(mid * mid - det, 0.0f));
    const float sigmas = fminf(3.0f, sqrtf(fmaxf(2.0f * logf(255.0f * opacity), 0.0f)));
    const float radius = sigmas * sqrtf(mid + disc);
    if (radius * opacity < importance) return false;

    const float ext_x = sigmas * sqrtf(a), ext_y = sigmas * sqrtf(c);
    const float center_x = (0.5f + 0.5f * ndc_x) * camera.viewport[0];
    const float center_y = (0.5f - 0.5f * ndc_y) * camera.viewport[1];
    if (center_x + ext_x < 0.0f || center_x - ext_x > camera.viewport[0]
        || center_y + ext_y < 0.0f || center_y - ext_y > camera.viewport[1]) {
        return false;
    }
    *out = {a, b, c, det, center_x, center_y, ext_x, ext_y, radius, sigmas, clip_w, opacity};
    return true;
}

// Inclusive range of tiles the splat touches, x in the low half and y in the high.
FN u32 tile_min(const Params& p, const Shape& s) {
    return tile_of(s.center_x - s.ext_x, p.tiles_x) | (tile_of(s.center_y - s.ext_y, p.tiles_y) << 16);
}
FN u32 tile_max(const Params& p, const Shape& s) {
    return tile_of(s.center_x + s.ext_x, p.tiles_x) | (tile_of(s.center_y + s.ext_y, p.tiles_y) << 16);
}
FN u32 columns(u32 min, u32 max) { return (max & 0xffffu) - (min & 0xffffu) + 1u; }
FN u32 rows(u32 min, u32 max) { return (max >> 16) - (min >> 16) + 1u; }

// Ascending order is front to back.
FN u32 sort_key(const CameraParams& camera, const Shape& s) { return 0xffffu - depth_key(camera, -s.distance); }

FN Splat shade(const Params& p, u32 index, const Shape& s) {
    const CameraParams& camera = p.camera;
    const Gaussian g = p.gaussians[index];
    const CullRow row = p.cull_rows[index];
    const float* pos = row.position;
    Splat out;
    const u32* rest = p.sh_rest + SH_REST_WORDS * index;
    const u32 degree = lod_sh_degree(camera.sh_degree, s.radius, s.distance);
    Vec3 dir = {pos[0] - camera.eye[0], pos[1] - camera.eye[1], pos[2] - camera.eye[2]};
    const float inv_length = 1.0f / sqrtf(dot3(dir, dir));
    const float* m = camera.sh_rot_inv;
    const Vec3 sh_dir = {
        (m[0] * dir.x + m[4] * dir.y + m[8] * dir.z) * inv_length,
        (m[1] * dir.x + m[5] * dir.y + m[9] * dir.z) * inv_length,
        (m[2] * dir.x + m[6] * dir.y + m[10] * dir.z) * inv_length,
    };
    const float dc[3] = {low(g.sh_dc_rg), high(g.sh_dc_rg), low(g.sh_dc_b)};
    eval_sh(rest, degree, sh_dir, dc, out.color);

    out.center[0] = s.center_x;
    out.center[1] = s.center_y;
    out.conic[0] = s.c / s.det;
    // Pixel y points down, view y up.
    out.conic[1] = s.b / s.det;
    out.conic[2] = s.a / s.det;
    out.alpha_floor = expf(-0.5f * s.sigmas * s.sigmas);
    out.alpha_scale = s.opacity / fmaxf(1.0f - out.alpha_floor, 1e-6f);
    out.tile_min = tile_min(p, s);
    out.tile_max = tile_max(p, s);
    return out;
}

FN u32 tile_columns(const Splat& s) { return columns(s.tile_min, s.tile_max); }
FN u32 tile_rows(const Splat& s) { return rows(s.tile_min, s.tile_max); }
