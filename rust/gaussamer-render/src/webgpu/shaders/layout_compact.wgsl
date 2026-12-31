// Prepended to shaders that read splats packed as `CompactSplat`, in the 8-bit encodings of SPZ.
//
// Rotations are those before the scene's transform, which `camera.sh_rot_inv` undoes.

struct GaussianGpu {
    rotation: u32,    // Index of the largest component, then the other three as i8.
    scale_alpha: u32,
    dc_sh0: u32,      // RGB, then the first of 9 indices into the SH codebook.
    dc_sh1: u32,
    dc_sh2: u32,
};

fn g_rotation(g: GaussianGpu) -> mat3x3<f32> {
    let three = vec3<f32>(extractBits(
        vec3<i32>(bitcast<i32>(g.rotation)) >> vec3<u32>(8u, 16u, 24u),
        0u,
        8u,
    )) * (0.70710678 / 127.0);
    let largest = sqrt(max(1.0 - dot(three, three), 0.0));
    var q = vec4<f32>(three, largest);
    switch g.rotation & 3u {
        case 0u: { q = q.wxyz; }
        case 1u: { q = q.xwyz; }
        case 2u: { q = q.xywz; }
        default: {}
    }
    let scene_rotation = transpose(mat3x3<f32>(
        camera.sh_rot_inv[0].xyz,
        camera.sh_rot_inv[1].xyz,
        camera.sh_rot_inv[2].xyz,
    ));
    return scene_rotation * quat_to_mat3(normalize(q));
}
fn g_scale(g: GaussianGpu) -> vec3<f32> {
    return exp(unpack4x8unorm(g.scale_alpha).xyz * (255.0 / 16.0) - 10.0);
}
fn g_opacity(g: GaussianGpu) -> f32 {
    return clamp(unpack4x8unorm(g.scale_alpha).w, 1.0 / 510.0, 509.0 / 510.0);
}
fn g_sh_dc(g: GaussianGpu) -> vec3<f32> {
    return (unpack4x8unorm(g.dc_sh0).xyz - 0.5) / 0.15;
}
