struct Camera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    // Inverse of the scene rotation baked into positions+rotations at load.
    // `view_dir` is rotated back through this before SH evaluation so the
    // SH coefficients (still in the *original* world frame) return the right
    // view-dependent color. Identity when no transform was applied.
    sh_rot_inv: mat4x4<f32>,
    eye: vec4<f32>,
    viewport: vec2<f32>,
    focal: vec2<f32>,
    screen_to_view: vec2<f32>,
    sh_degree: u32,
    // Foveated culling strength. 0 = uniform (bench-default). Higher values
    // scale the importance-cull threshold up at the periphery as
    // `threshold * (1 + foveated_strength * ndc_r²)`, so peripheral splats
    // need more importance to draw. Typical interactive value: 0.5–1.0.
    foveated_strength: f32,
    depth_key_min: f32,
    depth_key_inv_range: f32,
    // 1 when `sh_rest` holds 12 words of 8-bit coefficients per splat, else 23 words of f16 pairs.
    sh_rest_8bit: u32,
};

// 24 B/splat: f16 pairs unpacked via unpack2x16float. Positions are split into
// their own 12 B/splat buffer (`positions`, flat f32×3) so the cull pass reads
// only positions; the VS reads both.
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
    return vec4<f32>(wx.x, wx.y, yz.x, yz.y); // [w, x, y, z] for quat_to_mat3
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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;
// SH-rest coefficients in one of the layouts of `camera.sh_rest_8bit`; `shc`
// unpacks coefficient `k` of a splat.
@group(0) @binding(3) var<storage, read> sh_rest: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<f32>;

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

fn shc(splat: u32, k: u32) -> f32 {
    let pair = unpack2x16float(sh_rest[splat * 23u + (k >> 1u)]);
    return select(pair.x, pair.y, (k & 1u) == 1u);
}

// Tile-based GPUs keep every vertex output of the frame in memory before
// shading, so this struct's size times the splat count is a real cost.
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    // Position in the quad in standard deviations along the ellipse axes.
    @location(0) sigmas: vec2<f32>,
    // (color.rg, (color.b, opacity)) as f16 pairs, then alpha_floor as f32 bits:
    // the Gaussian's value at the quad's edge, exp(-k²/2). The FS subtracts it
    // so alpha tapers to *exactly* zero there. A step at the edge is what made
    // the sutro_tower antenna lattice jaggy.
    @location(1) @interpolate(flat) shading: vec3<u32>,
};

// Joint size·opacity importance-cull floor at a 720p reference height, scaled
// per frame by `viewport.y / REF_HEIGHT` so culling is resolution-independent
// (see gpu_cull.wgsl for the rationale). Must stay in sync with the same consts
// in gpu_cull.wgsl and lib.rs (the CPU cull path).
const GPU_IMPORTANCE_CULL: f32 = 2.0;
const IMPORTANCE_CULL_REF_HEIGHT: f32 = 720.0;

const SH_C0: f32 = 0.2820948;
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

const QUAD_VERTS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0),
);

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + r*z),       2.0 * (x*z - r*y)),
        vec3<f32>(2.0 * (x*y - r*z),       1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + r*x)),
        vec3<f32>(2.0 * (x*z + r*y),       2.0 * (y*z - r*x),       1.0 - 2.0 * (x*x + y*y)),
    );
}

// Sum of `weights[i]` times the RGB coefficient `i` of four consecutive ones, stored as 12 bytes.
fn sh_rest_group(first_word: u32, weights: vec4<f32>) -> vec3<f32> {
    let a = unpack4x8unorm(sh_rest[first_word]) * 255.0 - 128.0;
    let b = unpack4x8unorm(sh_rest[first_word + 1u]) * 255.0 - 128.0;
    let c = unpack4x8unorm(sh_rest[first_word + 2u]) * 255.0 - 128.0;
    let sum = weights.x * a.xyz
        + weights.y * vec3<f32>(a.w, b.xy)
        + weights.z * vec3<f32>(b.zw, c.x)
        + weights.w * c.yzw;
    return sum / 128.0;
}

// `eval_sh` for 8-bit coefficients. Degree 1 needs one group of words, degree 2 two, degree 3 four.
fn eval_sh_8bit(dir: vec3<f32>, dc: vec3<f32>, splat: u32, degree: u32) -> vec3<f32> {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let base = splat * 12u;
    var color = SH_C0 * dc;
    if degree >= 1u {
        let weight3 = select(0.0, SH_C2_0 * x * y, degree >= 2u);
        color += sh_rest_group(base, vec4<f32>(vec3<f32>(-y, z, -x) * SH_C1, weight3));
    }
    if degree >= 2u {
        color += sh_rest_group(base + 3u, vec4<f32>(
            SH_C2_1 * y * z,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * x * z,
            SH_C2_4 * (xx - yy),
        ));
    }
    if degree >= 3u {
        color += sh_rest_group(base + 6u, vec4<f32>(
            SH_C3_0 * y * (3.0 * xx - yy),
            SH_C3_1 * x * y * z,
            SH_C3_2 * y * (4.0 * zz - xx - yy),
            SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        ));
        color += sh_rest_group(base + 9u, vec4<f32>(
            SH_C3_4 * x * (4.0 * zz - xx - yy),
            SH_C3_5 * z * (xx - yy),
            SH_C3_6 * x * (xx - 3.0 * yy),
            0.0,
        ));
    }
    return max(color + vec3<f32>(0.5), vec3<f32>(0.0));
}

fn eval_sh(dir: vec3<f32>, dc: vec3<f32>, splat: u32, degree: u32) -> vec3<f32> {
    if camera.sh_rest_8bit != 0u {
        return eval_sh_8bit(dir, dc, splat, degree);
    }
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var color = SH_C0 * dc;

    if degree >= 1u {
        let r1 = vec3<f32>(shc(splat, 0u), shc(splat, 1u), shc(splat, 2u));
        let g1 = vec3<f32>(shc(splat, 15u), shc(splat, 16u), shc(splat, 17u));
        let b1 = vec3<f32>(shc(splat, 30u), shc(splat, 31u), shc(splat, 32u));
        let basis = vec3<f32>(-y, z, -x) * SH_C1;
        color.r += dot(basis, r1);
        color.g += dot(basis, g1);
        color.b += dot(basis, b1);
    }
    if degree >= 2u {
        let xx = x*x;
        let yy = y*y;
        let zz = z*z;
        let xy = x*y;
        let yz = y*z;
        let xz = x*z;
        let basis2 = array<f32, 5>(
            SH_C2_0 * xy,
            SH_C2_1 * yz,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * xz,
            SH_C2_4 * (xx - yy),
        );
        for (var i = 0u; i < 5u; i = i + 1u) {
            color.r += basis2[i] * shc(splat, 3u + i);
            color.g += basis2[i] * shc(splat, 18u + i);
            color.b += basis2[i] * shc(splat, 33u + i);
        }
    }
    if degree >= 3u {
        let xx = x*x;
        let yy = y*y;
        let zz = z*z;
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
            color.r += basis3[i] * shc(splat, 8u + i);
            color.g += basis3[i] * shc(splat, 23u + i);
            color.b += basis3[i] * shc(splat, 38u + i);
        }
    }
    return max(color + vec3<f32>(0.5), vec3<f32>(0.0));
}

fn degenerate() -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.sigmas = vec2<f32>(0.0);
    out.shading = vec3<u32>(0u);
    return out;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let g_idx = sort[iid];
    let g = gaussians[g_idx];
    let world_pos = pos_at(g_idx);

    // Cheap clip-space cull first: behind camera + coarse NDC. clip.w = −view_pos.z
    // for a perspective_rh projection, so the behind-camera check is identical
    // to the later view_pos.z ≥ −0.01.
    let clip_center = camera.view_proj * vec4<f32>(world_pos, 1.0);
    if clip_center.w <= 0.01 {
        return degenerate();
    }
    let slack = 1.5 * clip_center.w;
    if clip_center.x < -slack || clip_center.x > slack
        || clip_center.y < -slack || clip_center.y > slack {
        return degenerate();
    }

    // `scale_opacity.w` is pre-sigmoid'd at scene load (was the raw logit).
    // Cull anything with effective opacity below 1% — same threshold as the
    // old `opacity_logit < log(0.01/0.99) ≈ -4.595` check.
    let opacity = g_opacity(g);
    if opacity < 0.01 {
        return degenerate();
    }

    let view_pos = vec3<f32>(
        clip_center.x * camera.screen_to_view.x,
        clip_center.y * camera.screen_to_view.y,
        -clip_center.w,
    );

    // `scale_opacity.xyz` is pre-exp'd at scene load (was log-scale).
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
        return degenerate();
    }

    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - det, 0.0));
    let lambda1 = mid + disc;
    let lambda2 = max(mid - disc, 0.0);
    // Opacity-adaptive oriented quad. An axis-aligned square sized by the major
    // axis wastes fragment area ∝ sqrt(λ1/λ2) on elongated splats — most of the
    // quad sits outside the ellipse and gets discarded. Sizing a rectangle to
    // the cov2d eigenvectors (r1 along the major axis, r2 along the minor)
    // tightly bounds the ellipse, and lets the FS evaluate the Gaussian from
    // the position along those axes alone.
    //
    // The Gaussian falls off as alpha(d) = opacity * exp(-d² / (2 σ²)) and the
    // FS discards alpha < 1/255, so the tightest pixel-perfect half-extent is
    // k σ with k = sqrt(2 · ln(255 · opacity)). Cap at 3 σ: above opacity ≈
    // 0.357 the cutoff sits outside 3 σ but the missed edge pixels have
    // alpha < exp(-4.5) ≈ 0.011 which the old shader already truncated; below
    // it we shrink low-opacity quads (the garden foliage win).
    let k = min(3.0, sqrt(max(2.0 * log(255.0 * opacity), 0.0)));
    let r1 = k * sqrt(lambda1);
    let r2 = k * sqrt(lambda2);
    // Major-axis eigenvector of [[a,b],[b,c]]. `vec2(b, λ1 − a)` is degenerate
    // when b ≈ 0 (already axis-aligned); fall back to the axis of the larger
    // diagonal entry. e2 is perpendicular.
    var e1 = vec2<f32>(b, lambda1 - a);
    if dot(e1, e1) < 1e-12 {
        e1 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a >= c);
    }
    e1 = normalize(e1);
    let e2 = vec2<f32>(-e1.y, e1.x);
    // Major-axis radius drives the importance cull and SH LOD tiers — unchanged
    // from the square quad so PSNR / LOD behavior stays comparable.
    let radius_px = r1;

    // Importance cull: small splats with low opacity contribute < 1/255 even
    // at peak intensity, so they're invisible. radius * opacity < threshold
    // captures this jointly. The threshold is the resolution-scaled
    // GPU_IMPORTANCE_CULL; foveated mode further multiplies it by
    // (1 + strength * ndc_r²) so periphery gets culled more aggressively.
    let ndc_xy = clip_center.xy / clip_center.w;
    let ndc_r2 = dot(ndc_xy, ndc_xy);
    let importance_threshold = GPU_IMPORTANCE_CULL
        * (camera.viewport.y / IMPORTANCE_CULL_REF_HEIGHT)
        * (1.0 + camera.foveated_strength * ndc_r2);
    if radius_px * opacity < importance_threshold {
        return degenerate();
    }
    // Tight axis-aligned extent of the rotated rect for the frustum reject.
    let ext_px = vec2<f32>(
        sqrt(pow(r1 * e1.x, 2.0) + pow(r2 * e2.x, 2.0)),
        sqrt(pow(r1 * e1.y, 2.0) + pow(r2 * e2.y, 2.0)),
    );
    let ext_ndc = ext_px * 2.0 / camera.viewport;
    if ndc_xy.x + ext_ndc.x < -1.0 || ndc_xy.x - ext_ndc.x > 1.0
        || ndc_xy.y + ext_ndc.y < -1.0 || ndc_xy.y - ext_ndc.y > 1.0 {
        return degenerate();
    }

    // 4-tier LOD: tiny → SH-0 only, small → SH-1, medium → SH-2, big → full.
    let far = clip_center.w > 30.0;
    // SH-0 tier loosened from `radius_px < 2.5` to `< 0.5` — only truly
    // sub-pixel splats lose view-dependent shading. Distant lattices /
    // antennae now keep at least SH-1 (DC + linear term) for direction
    // info. Preserves the SH-1/SH-2 perf wins on garden / train_30k.
    let sh_cap_med = select(camera.sh_degree, min(camera.sh_degree, 2u), radius_px < 12.0);
    let sh_cap_small = select(sh_cap_med, min(sh_cap_med, 1u), radius_px < 6.0 || far);
    let sh_degree_lod = select(sh_cap_small, 0u, radius_px < 0.5);
    // view_dir is only needed for SH-1+ basis evaluation. The SH coefficients
    // live in the scene's *pre-transform* frame, so rotate view_dir back into
    // that frame via sh_rot_inv (identity when no sidecar transform).
    var view_dir = vec3<f32>(0.0);
    if sh_degree_lod >= 1u {
        let dir_post = normalize(world_pos - camera.eye.xyz);
        view_dir = (camera.sh_rot_inv * vec4<f32>(dir_post, 0.0)).xyz;
    }

    let qv = QUAD_VERTS[vid];
    let off_px = qv.x * r1 * e1 + qv.y * r2 * e2;
    let off_ndc = off_px * 2.0 / camera.viewport;
    var out: VsOut;
    out.clip_pos = vec4<f32>(
        clip_center.x + off_ndc.x * clip_center.w,
        clip_center.y + off_ndc.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    out.sigmas = qv * k;
    let color = eval_sh(view_dir, g_sh_dc(g), g_idx, sh_degree_lod);
    out.shading = vec3<u32>(
        pack2x16float(color.rg),
        pack2x16float(vec2<f32>(color.b, opacity)),
        bitcast<u32>(exp(-0.5 * k * k)),
    );
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let alpha_floor = bitcast<f32>(in.shading.z);
    let gaussian = exp(-0.5 * dot(in.sigmas, in.sigmas));
    let alpha_unscaled = max(gaussian - alpha_floor, 0.0) / max(1.0 - alpha_floor, 1e-6);
    if alpha_unscaled <= 0.0 {
        discard;
    }
    let blue_opacity = unpack2x16float(in.shading.y);
    let alpha = blue_opacity.y * alpha_unscaled;
    return vec4<f32>(vec3<f32>(unpack2x16float(in.shading.x), blue_opacity.x) * alpha, alpha);
}
