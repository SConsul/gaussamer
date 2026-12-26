// Tiny fullscreen-quad blit. The tile rasterizer writes RGBA8 into a storage
// texture; this pass copies it onto the render-target. Pre-multiplied alpha is
// already baked into the storage texture, so we just blend src*1 + dst*(1−α)
// the same way the splats render pipeline does.

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

const TRI_VERTS: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    // Full-screen triangle covers [−1,−1]→[3,−1]→[−1,3], so the unclipped
    // portion is the standard NDC quad.
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let p = TRI_VERTS[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    // UV: clip-space [−1, 3] maps to [0, 2] in U and [1, −1] (flipped) in V.
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, 1.0 - (p.y + 1.0) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_sampler, in.uv);
}
