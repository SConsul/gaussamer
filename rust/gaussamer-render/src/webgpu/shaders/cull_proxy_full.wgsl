// Prepended to gpu_cull.wgsl: (3 sigma of the longest axis, opacity) of a splat.
@group(0) @binding(2) var<storage, read> cull_proxy: array<vec2<f32>>;

fn cull_proxy_at(splat: u32) -> vec2<f32> { return cull_proxy[splat]; }
