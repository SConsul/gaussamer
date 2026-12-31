// Prepended to shaders that read splats packed by `build_per_splat_arrays`.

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

fn g_rotation(g: GaussianGpu) -> mat3x3<f32> { return quat_to_mat3(g_quat(g)); }
