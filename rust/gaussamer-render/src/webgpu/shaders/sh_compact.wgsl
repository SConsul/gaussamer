// Prepended to splats.wgsl for the SH storage laid out by `CompactScene`.
//
// `sh_rest` starts with the tier count and, per tier, its first splat and the word where its SH
// data starts. The top bit of the latter marks a codebook; other tiers store every splat's SH.

const CODEBOOK_BIT: u32 = 0x80000000u;

fn sh_tier(splat: u32) -> u32 {
    var low = 0u;
    var high = sh_rest[0];
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if sh_rest[1u + 2u * middle] <= splat {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

fn signed_bytes(word: u32) -> vec4<f32> {
    return unpack4x8unorm(word) * (255.0 / 128.0) - 1.0;
}

// Sum of `weights[i]` times the RGB coefficient `i` of four consecutive ones, stored as 12 bytes.
fn row_group(first_word: u32, weights: vec4<f32>) -> vec3<f32> {
    let a = signed_bytes(sh_rest[first_word]);
    let b = signed_bytes(sh_rest[first_word + 1u]);
    let c = signed_bytes(sh_rest[first_word + 2u]);
    return weights.x * a.xyz
        + weights.y * vec3<f32>(a.w, b.xy)
        + weights.z * vec3<f32>(b.zw, c.x)
        + weights.w * c.yzw;
}

// Weighted sum of the five coefficients of the centroid that `indices` picks for each channel.
// Subspaces hold 256 centroids of two words each.
fn codebook_group(base: u32, group: u32, indices: vec3<u32>, weights: vec4<f32>, fifth: f32) -> vec3<f32> {
    let words = base + 2u * (indices + 256u * (vec3<u32>(0u, 3u, 6u) + group));
    var sum = vec3<f32>(
        dot(weights, signed_bytes(sh_rest[words.x])),
        dot(weights, signed_bytes(sh_rest[words.y])),
        dot(weights, signed_bytes(sh_rest[words.z])),
    );
    if fifth != 0.0 {
        sum += fifth * vec3<f32>(
            signed_bytes(sh_rest[words.x + 1u]).x,
            signed_bytes(sh_rest[words.y + 1u]).x,
            signed_bytes(sh_rest[words.z + 1u]).x,
        );
    }
    return sum;
}

fn eval_sh(dir: vec3<f32>, g: GaussianGpu, splat: u32, degree: u32) -> vec3<f32> {
    var color = SH_C0 * g_sh_dc(g) + vec3<f32>(0.5);
    if degree == 0u {
        return max(color, vec3<f32>(0.0));
    }
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    // Basis functions 1 to 15 in order; those above `degree` stay zero.
    var w0 = vec4<f32>(vec3<f32>(-y, z, -x) * SH_C1, 0.0);
    var w1 = vec4<f32>(0.0);
    var w2 = vec4<f32>(0.0);
    var w3 = vec3<f32>(0.0);
    if degree >= 2u {
        w0.w = SH_C2_0 * x * y;
        w1 = vec4<f32>(
            SH_C2_1 * y * z,
            SH_C2_2 * (2.0 * zz - xx - yy),
            SH_C2_3 * x * z,
            SH_C2_4 * (xx - yy),
        );
    }
    if degree >= 3u {
        w2 = vec4<f32>(
            SH_C3_0 * y * (3.0 * xx - yy),
            SH_C3_1 * x * y * z,
            SH_C3_2 * y * (4.0 * zz - xx - yy),
            SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        );
        w3 = vec3<f32>(
            SH_C3_4 * x * (4.0 * zz - xx - yy),
            SH_C3_5 * z * (xx - yy),
            SH_C3_6 * x * (xx - 3.0 * yy),
        );
    }
    let tier = sh_tier(splat);
    let start = sh_rest[2u + 2u * tier];
    let base = start & ~CODEBOOK_BIT;
    if (start & CODEBOOK_BIT) != 0u {
        let i0 = (vec3<u32>(g.dc_sh0, g.dc_sh1, g.dc_sh2) >> vec3<u32>(24u, 16u, 8u)) & vec3<u32>(255u);
        color += codebook_group(base, 0u, i0, w0, w1.x);
        if degree >= 2u {
            let i1 = (vec3<u32>(g.dc_sh1, g.dc_sh1, g.dc_sh2) >> vec3<u32>(0u, 24u, 16u)) & vec3<u32>(255u);
            color += codebook_group(base, 1u, i1, vec4<f32>(w1.yzw, w2.x), w2.y);
        }
        if degree >= 3u {
            let i2 = (vec3<u32>(g.dc_sh1, g.dc_sh2, g.dc_sh2) >> vec3<u32>(8u, 0u, 24u)) & vec3<u32>(255u);
            color += codebook_group(base, 2u, i2, vec4<f32>(w2.zw, w3.xy), w3.z);
        }
    } else {
        let row = base + 12u * (splat - sh_rest[1u + 2u * tier]);
        color += row_group(row, w0);
        if degree >= 2u {
            color += row_group(row + 3u, w1);
        }
        if degree >= 3u {
            color += row_group(row + 6u, w2) + row_group(row + 9u, vec4<f32>(w3, 0.0));
        }
    }
    return max(color, vec3<f32>(0.0));
}
