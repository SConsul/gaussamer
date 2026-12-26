// Multiplies each splat's (1 - alpha) into the channel of its depth slice.
// Multiplication commutes, so the splats need no sorting first.

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> occluders: array<Occluder>;
@group(0) @binding(2) var<storage, read> slice_of_bin: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    // Position in standard deviations along the splat's axes.
    @location(0) sigmas: vec2<f32>,
    @location(1) @interpolate(flat) opacity: f32,
    @location(2) @interpolate(flat) alpha_floor: f32,
    @location(3) @interpolate(flat) slice: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let o = occluders[iid];
    let corner = vec2<f32>(
        select(-1.0, 1.0, vid == 1u || vid == 2u || vid == 4u),
        select(-1.0, 1.0, vid == 2u || vid == 4u || vid == 5u),
    );
    let offset = corner.x * unpack2x16float(o.major) + corner.y * unpack2x16float(o.minor);
    let ndc = o.ndc + offset * 2.0 / camera.viewport;
    // The low-res target rounds up, so it covers slightly more than the viewport.
    let fit = camera.viewport / (ceil(camera.viewport / OCCLUDER_SCALE) * OCCLUDER_SCALE);
    let k = quad_sigmas(o.opacity);
    var out: VsOut;
    out.clip_pos = vec4<f32>((ndc.x + 1.0) * fit.x - 1.0, 1.0 - (1.0 - ndc.y) * fit.y, 0.0, 1.0);
    out.sigmas = corner * k;
    out.opacity = o.opacity;
    out.alpha_floor = exp(-0.5 * k * k);
    out.slice = slice_of_bin[o.bin];
    return out;
}

struct FsOut {
    @location(0) near: vec4<f32>,
    @location(1) far: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let gaussian = exp(-0.5 * dot(in.sigmas, in.sigmas));
    let alpha = in.opacity * max(gaussian - in.alpha_floor, 0.0) / max(1.0 - in.alpha_floor, 1e-6);
    let channel = vec4<u32>(0u, 1u, 2u, 3u);
    var out: FsOut;
    out.near = select(vec4<f32>(0.0), vec4<f32>(alpha), channel == vec4<u32>(in.slice));
    out.far = select(vec4<f32>(0.0), vec4<f32>(alpha), channel + 4u == vec4<u32>(in.slice));
    return out;
}
