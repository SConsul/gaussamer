// Prepended to gpu_cull.wgsl: (3 sigma of the longest axis, opacity) of a splat.
fn cull_proxy_at(splat: u32) -> vec2<f32> {
    let g = gaussians[splat];
    let scale = g_scale(g);
    return vec2<f32>(3.0 * max(scale.x, max(scale.y, scale.z)), g_opacity(g));
}
