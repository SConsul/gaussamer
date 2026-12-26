// Single-tier LOD for the gaussian-splat renderer. Opt-in via the `lod`
// feature; composes on top of the GPU sort + cull path (on by default, unless
// `GSPLAT_GPU_SORT=0` / `GSPLAT_GPU_CULL=0`).
//
// Algorithm:
// 1. At scene load, partition splats into clusters of K (default 32) using a
//    uniform 3D grid over the scene bbox: assign each splat to its cell,
//    chunk every cell into groups of K. Compute a summary "super-splat" per
//    cluster.
// 2. At cull time, decide per cluster whether to render the summary (small
//    screen radius) or the K members (large). Emit one entry per draw into
//    the existing sorter's keys/values arrays. The summary case marks the
//    value with `LOD_SUMMARY_BIT` so the VS knows to read from `summary_gbuf`.
// 3. The VS strips the bit and branches.

use bytemuck::{Pod, Zeroable};
use gaussamer_types::Gaussians;
use glam::Vec3;

use super::GaussianGpuFull;
use crate::camera::Bbox;
use crate::packing::f16x2;

/// High bit of a 32-bit value-array entry. Set by the LOD cull when the
/// entry refers to a summary splat (read from `summary_gbuf`); cleared when
/// it refers to a member of the main `gbuf`. Splat indices are bounded well
/// below 2^31 so the bit is safe to use. Mirrored in WGSL as
/// `LOD_SUMMARY_BIT` in both `gpu_cull_lod.wgsl` and `splats_lod.wgsl`.
#[allow(dead_code)]
pub(crate) const LOD_SUMMARY_BIT: u32 = 1u32 << 31;

/// Default cluster size. Override via `GSPLAT_LOD_K`.
pub(crate) const DEFAULT_LOD_K: u32 = 32;

/// Default summary-vs-members screen-radius threshold in pixels. Override
/// via `GSPLAT_LOD_THRESH_PX`.
pub(crate) const DEFAULT_LOD_THRESH_PX: f32 = 8.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LodParams {
    pub num_clusters: u32,
    pub cluster_k: u32,
    pub threshold_px: f32,
    pub num_splats: u32,
    pub capacity: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

pub(crate) struct ClusterBuild {
    /// One `GaussianGpuFull` per cluster (the summary super-splat). Uploaded
    /// as `summary_gbuf`; positions stay embedded (unlike the main split gbuf).
    pub summaries: Vec<GaussianGpuFull>,
    /// `cluster_k * num_clusters` u32 splat indices. Index `c * K + t` is the
    /// t-th member of cluster c, or `u32::MAX` for short clusters whose
    /// trailing slots have no member.
    pub member_table: Vec<u32>,
    #[allow(dead_code)]
    pub cluster_k: u32,
    /// Number of clusters that are fully populated (K members).
    pub full_clusters: u32,
    /// Number of clusters that are short (< K members).
    pub short_clusters: u32,
}

pub(crate) fn read_env_k() -> u32 {
    std::env::var("GSPLAT_LOD_K")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .inspect(|&k| {
            assert!((2..=256).contains(&k), "GSPLAT_LOD_K out of range: {k}");
        })
        .unwrap_or(DEFAULT_LOD_K)
}

pub(crate) fn read_env_threshold_px() -> f32 {
    std::env::var("GSPLAT_LOD_THRESH_PX")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .inspect(|&t| {
            assert!(
                t > 0.0 && t < 256.0,
                "GSPLAT_LOD_THRESH_PX out of range: {t}"
            );
        })
        .unwrap_or(DEFAULT_LOD_THRESH_PX)
}

/// Build clusters via uniform 3D grid + per-cell chunking.
///
/// The grid resolution is chosen so the average cell holds roughly K splats:
/// `cells_per_axis ≈ cbrt(N / K)`. Cells are then split into runs of K — the
/// final run in each cell may be shorter and is padded with `u32::MAX`
/// sentinels in `member_table`.
pub(crate) fn build_clusters(gaussians: &Gaussians, k: u32) -> ClusterBuild {
    let n = gaussians.count();
    assert!(n > 0);
    let bbox = Bbox::from_positions(&gaussians.positions);
    let mut extent = bbox.max - bbox.min;
    // Guard against degenerate axes (single-point cloud or planar scenes).
    extent.x = extent.x.max(1e-6);
    extent.y = extent.y.max(1e-6);
    extent.z = extent.z.max(1e-6);
    let target_cells = (n as f32 / k as f32).max(1.0);
    let cells_per_axis = (target_cells.cbrt().ceil() as u32).max(1);
    let cells_per_axis_f = cells_per_axis as f32;

    let cell_index = |p: Vec3| -> u32 {
        let q = (p - bbox.min) / extent;
        let cx = (q.x * cells_per_axis_f)
            .floor()
            .clamp(0.0, cells_per_axis_f - 1.0) as u32;
        let cy = (q.y * cells_per_axis_f)
            .floor()
            .clamp(0.0, cells_per_axis_f - 1.0) as u32;
        let cz = (q.z * cells_per_axis_f)
            .floor()
            .clamp(0.0, cells_per_axis_f - 1.0) as u32;
        cx + cy * cells_per_axis + cz * cells_per_axis * cells_per_axis
    };

    // Bucket splats by cell id. We sort indices by cell id and then split
    // each cell's run into chunks of K. Sorting is O(N log N) once at load —
    // tolerated since it's not in the per-frame path.
    let mut by_cell: Vec<(u32, u32)> = (0..n as u32)
        .map(|i| (cell_index(gaussians.positions[i as usize]), i))
        .collect();
    by_cell.sort_unstable_by_key(|&(c, _)| c);

    let mut summaries: Vec<GaussianGpuFull> = Vec::new();
    let mut member_table: Vec<u32> = Vec::new();
    let mut full_clusters = 0u32;
    let mut short_clusters = 0u32;

    let mut start = 0usize;
    while start < by_cell.len() {
        let cell = by_cell[start].0;
        let mut end = start;
        while end < by_cell.len() && by_cell[end].0 == cell {
            end += 1;
        }
        // Chunk this cell's run into groups of K.
        let mut chunk_start = start;
        while chunk_start < end {
            let chunk_end = (chunk_start + k as usize).min(end);
            let members = &by_cell[chunk_start..chunk_end];
            let summary = summarize_cluster(gaussians, members);
            summaries.push(summary);
            for t in 0..k as usize {
                let m = if t < members.len() {
                    members[t].1
                } else {
                    u32::MAX
                };
                member_table.push(m);
            }
            if members.len() as u32 == k {
                full_clusters += 1;
            } else {
                short_clusters += 1;
            }
            chunk_start = chunk_end;
        }
        start = end;
    }

    ClusterBuild {
        summaries,
        member_table,
        cluster_k: k,
        full_clusters,
        short_clusters,
    }
}

fn summarize_cluster(gaussians: &Gaussians, members: &[(u32, u32)]) -> GaussianGpuFull {
    // Opacity-weighted mean position. Opacities in `gaussians.opacity` are
    // pre-sigmoid logits; convert to sigmoid before weighting.
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

    let mut wsum = 0.0f32;
    let mut pos_sum = Vec3::ZERO;
    let mut dc_sum = Vec3::ZERO;
    for &(_, idx) in members {
        let op = sigmoid(gaussians.opacity[idx as usize]);
        wsum += op;
        pos_sum += gaussians.positions[idx as usize] * op;
        dc_sum += gaussians.sh_dc[idx as usize] * op;
    }
    // Fall back to uniform mean when total opacity is effectively zero —
    // those clusters would never draw anyway, but we still need finite
    // values to avoid NaNs downstream.
    let (pos, sh_dc) = if wsum > 1e-6 {
        (pos_sum / wsum, dc_sum / wsum)
    } else {
        let n = members.len() as f32;
        let mut p = Vec3::ZERO;
        let mut d = Vec3::ZERO;
        for &(_, idx) in members {
            p += gaussians.positions[idx as usize];
            d += gaussians.sh_dc[idx as usize];
        }
        (p / n, d / n)
    };

    // Bounding-sphere radius: max over members of `dist(member.pos, summary.pos) +
    // 3·max(exp(scale))`. This is a safe upper bound on the 3σ-ellipsoid
    // extent of every member relative to the summary centre.
    let mut radius = 0.0f32;
    for &(_, idx) in members {
        let mp = gaussians.positions[idx as usize];
        let s = gaussians.scale[idx as usize];
        let mr = 3.0 * s.x.exp().max(s.y.exp()).max(s.z.exp());
        let d = (mp - pos).length();
        radius = radius.max(d + mr);
    }
    // scale_opacity now stores **post-exp / post-sigmoid** values (the VS no
    // longer applies them per-frame). For an isotropic summary blob with
    // sphere radius `radius`, set `scale = radius / 3` so the renderer's
    // `3·scale` lands at `radius`.
    let scale_iso = (radius / 3.0).max(1e-6);

    // Independent-alpha composition: opacity_summary = 1 - prod(1 - op_i).
    let mut keep = 1.0f32;
    for &(_, idx) in members {
        let op = sigmoid(gaussians.opacity[idx as usize]);
        keep *= 1.0 - op;
    }
    let opacity = (1.0 - keep).clamp(1e-4, 1.0 - 1e-4);

    GaussianGpuFull {
        pos: pos.into(),
        // Identity quaternion (w, x, y, z) = (1, 0, 0, 0).
        rot_wx: f16x2(1.0, 0.0),
        rot_yz: f16x2(0.0, 0.0),
        scale_xy: f16x2(scale_iso, scale_iso),
        scale_z_op: f16x2(scale_iso, opacity),
        sh_dc_rg: f16x2(sh_dc.x, sh_dc.y),
        sh_dc_b: f16x2(sh_dc.z, 0.0),
    }
}

/// Convenience for logging.
pub(crate) const fn cluster_member_table_bytes(c: &ClusterBuild) -> usize {
    c.member_table.len() * std::mem::size_of::<u32>()
}

pub(crate) const fn cluster_summaries_bytes(c: &ClusterBuild) -> usize {
    c.summaries.len() * std::mem::size_of::<GaussianGpuFull>()
}
