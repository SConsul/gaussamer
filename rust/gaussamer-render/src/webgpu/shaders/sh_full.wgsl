// Prepended to splats.wgsl for SH-rest coefficients packed by `pack_sh_rest_f16`.

fn shc(splat: u32, k: u32) -> f32 {
    let pair = unpack2x16float(sh_rest[splat * 23u + (k >> 1u)]);
    return select(pair.x, pair.y, (k & 1u) == 1u);
}

fn eval_sh(dir: vec3<f32>, g: GaussianGpu, splat: u32, degree: u32) -> vec3<f32> {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var color = SH_C0 * g_sh_dc(g);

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
