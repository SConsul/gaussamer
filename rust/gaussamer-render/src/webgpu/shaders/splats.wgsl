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
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> gaussians: array<GaussianGpu>;
@group(0) @binding(2) var<storage, read> sort: array<u32>;
@group(0) @binding(3) var<storage, read> sh_rest: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<f32>;

fn pos_at(idx: u32) -> vec3<f32> {
    let b = 3u * idx;
    return vec3<f32>(positions[b], positions[b + 1u], positions[b + 2u]);
}

// Tile-based GPUs keep every vertex output of the frame in memory before
// shading, so this struct's size times the splat count is a real cost.
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    // Position in the quad in standard deviations along the ellipse axes.
    @location(0) sigmas: vec2<f32>,
    // (color.rg, (color.b, opacity)) as f16 pairs.
    @location(1) @interpolate(flat) shading: vec2<u32>,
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


fn degenerate() -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.sigmas = vec2<f32>(0.0);
    out.shading = vec2<u32>(0u);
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
    let rotation = g_rotation(g);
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
    // None of these subtract nearly equal numbers. The FS shades along the axes, so rounding
    // errors in them would bend long splats.
    let half_diff = 0.5 * (a - c);
    let disc = length(vec2<f32>(half_diff, b));
    let lambda1 = mid + disc;
    let lambda2 = det / lambda1;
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
    // Major-axis eigenvector of [[a,b],[b,c]]; any direction will do for a circle.
    // e2 is perpendicular.
    var e1 = select(
        vec2<f32>(b, disc - half_diff),
        vec2<f32>(half_diff + disc, b),
        half_diff >= 0.0,
    );
    if dot(e1, e1) < 1e-12 {
        e1 = vec2<f32>(1.0, 0.0);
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
    let color = eval_sh(view_dir, g, g_idx, sh_degree_lod);
    out.shading = vec2<u32>(pack2x16float(color.rg), pack2x16float(vec2<f32>(color.b, opacity)));
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let blue_opacity = unpack2x16float(in.shading.y);
    // The Gaussian's value at the edge of the quad, exp(-k²/2). Subtracting it tapers alpha to
    // zero there: a step made the sutro_tower antenna lattice jaggy.
    let alpha_floor = clamp(1.0 / (255.0 * blue_opacity.y), exp(-4.5), 1.0);
    let gaussian = exp(-0.5 * dot(in.sigmas, in.sigmas));
    let alpha_unscaled = max(gaussian - alpha_floor, 0.0) / max(1.0 - alpha_floor, 1e-6);
    if alpha_unscaled <= 0.0 {
        discard;
    }
    let alpha = blue_opacity.y * alpha_unscaled;
    return vec4<f32>(vec3<f32>(unpack2x16float(in.shading.x), blue_opacity.x) * alpha, alpha);
}
