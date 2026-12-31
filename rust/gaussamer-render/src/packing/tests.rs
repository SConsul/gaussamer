use gaussamer_types::ShDegree;

use super::pack_sh_rest_f16;

/// Two splats whose coefficients are all different and exact in half precision.
fn coefficients(degree: ShDegree) -> Vec<f32> {
    (1..=2 * degree.rest_floats_per_gaussian())
        .map(|i| i as f32)
        .collect()
}

/// Adds zeros to the end of each channel until there are 15 coefficients.
fn padded_to_degree_3(sh_rest: &[f32], degree: ShDegree) -> Vec<f32> {
    sh_rest
        .chunks(degree.rest_floats_per_gaussian() / 3)
        .flat_map(|channel| channel.iter().copied().chain([0.0; 15]).take(15))
        .collect()
}

#[test]
fn lower_degrees_pack_like_degree_3_with_zeros() {
    for degree in [1, 2, 3].map(ShDegree::new) {
        let sh_rest = coefficients(degree);
        let padded = padded_to_degree_3(&sh_rest, degree);
        assert_eq!(padded.len(), 90);
        assert_eq!(
            pack_sh_rest_f16(&sh_rest, 2, degree),
            pack_sh_rest_f16(&padded, 2, ShDegree::new(3)),
        );
    }
}

#[test]
fn degree_3_packs_in_order() {
    let sh_rest = coefficients(ShDegree::new(3));
    let packed = pack_sh_rest_f16(&sh_rest, 2, ShDegree::new(3));
    let unpacked: Vec<f32> = packed
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .map(|bits| half::f16::from_bits(bits).to_f32())
        .collect();
    assert_eq!(unpacked[..45], sh_rest[..45]);
    assert_eq!(unpacked[45], 0.0);
    assert_eq!(unpacked[46..91], sh_rest[45..]);
}
