//! Repacking of quantized `.pspz` attributes for the GPU, without decoding them.

use std::ops::Range;

use gaussamer_render::{
    CODEBOOK_WORDS, CompactBatch, CompactScene, CompactSplat, CompactTier, SH_ROW_WORDS,
};
use glam::{Mat3, Mat4};
use pspz::{ProgHeader, SH_CENTROIDS, SH_SUBSPACE_DIM, SH_SUBSPACES, ShColumns, TierColumns};

const SH_CHANNEL: usize = 15;

/// Whether `transform` keeps shapes and sizes, which the compact splats do not follow.
pub(super) fn is_rotation(transform: &Mat4) -> bool {
    let linear = Mat3::from_mat4(*transform);
    (linear * linear.transpose()).abs_diff_eq(Mat3::IDENTITY, 1e-4) && linear.determinant() > 0.0
}

pub(super) fn scene(header: &ProgHeader) -> CompactScene {
    let tiers = header
        .tiers
        .iter()
        .enumerate()
        .map(|(index, tier)| CompactTier {
            count: tier.count,
            has_codebook: header.has_codebook(index),
        })
        .collect::<Vec<_>>();
    CompactScene::new(header.sh_degree, &tiers)
}

/// Packs the splats in `range` of a tier whose SH data starts at word `sh_start`.
pub(super) fn pack(
    columns: &TierColumns,
    range: Range<usize>,
    transform: &Mat4,
    sh_start: usize,
) -> CompactBatch {
    let start = range.start;
    let byte = |plane: &[u8], i: usize| plane[i];
    let sh_indices = |i: usize| match &columns.sh {
        ShColumns::Codebook {
            codebook: _,
            indices,
        } => indices.map(|plane| byte(plane, i)),
        ShColumns::Rows(_) => [0; SH_SUBSPACES],
    };
    let (sh, sh_offset) = match &columns.sh {
        ShColumns::Codebook {
            codebook,
            indices: _,
        } if start == 0 => (codebook_words(codebook), 0),
        ShColumns::Codebook { .. } => (Vec::new(), 0),
        ShColumns::Rows(rows) => {
            let rest_per = rows.len() / columns.alpha.len();
            let rows = &rows[start * rest_per..range.end * rest_per];
            (
                row_words(rows),
                if rest_per > 0 {
                    start * SH_ROW_WORDS
                } else {
                    0
                },
            )
        }
    };
    CompactBatch {
        positions: range
            .clone()
            .map(|i| transform.transform_point3(columns.position(i)))
            .collect(),
        sh,
        sh_start: sh_start + sh_offset,
        splats: range
            .map(|i| CompactSplat {
                rotation: columns.rotation.map(|plane| byte(plane, i)),
                scale: columns.scale.map(|plane| byte(plane, i)),
                alpha: columns.alpha[i],
                sh_dc: columns.color.map(|plane| byte(plane, i)),
                sh_indices: sh_indices(i),
            })
            .collect(),
    }
}

/// Pads the 5 bytes of each centroid to two words.
fn codebook_words(codebook: &[u8]) -> Vec<u32> {
    assert_eq!(
        codebook.len(),
        SH_SUBSPACES * SH_CENTROIDS * SH_SUBSPACE_DIM
    );
    let words = codebook
        .as_chunks::<SH_SUBSPACE_DIM>()
        .0
        .iter()
        .flat_map(|&[a, b, c, d, e]| [u32::from_le_bytes([a, b, c, d]), u32::from(e)])
        .collect::<Vec<_>>();
    assert_eq!(words.len(), CODEBOOK_WORDS);
    words
}

/// Puts the channels of each coefficient side by side, so that lower degrees read fewer words.
fn row_words(rows: &[u8]) -> Vec<u32> {
    let (rows, rest) = rows.as_chunks::<{ 3 * SH_CHANNEL }>();
    assert!(rest.is_empty());
    let mut words = Vec::with_capacity(rows.len() * SH_ROW_WORDS);
    for row in rows {
        let mut bytes = [0; 4 * SH_ROW_WORDS];
        for (i, rgb) in bytes.as_chunks_mut::<3>().0[..SH_CHANNEL]
            .iter_mut()
            .enumerate()
        {
            *rgb = [row[i], row[SH_CHANNEL + i], row[2 * SH_CHANNEL + i]];
        }
        words.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word)),
        );
    }
    words
}
