//! Scenes that stay in the 8-bit encodings of SPZ on the GPU.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use gaussamer_types::ShDegree;
use glam::{Mat4, Vec3};

use super::upload::write_in_pieces;
use super::{
    DEPTH_SORT_PASSES, GpuCull, GpuCullParams, Renderer, SplatLayout, SplatsResources,
    build_gpu_cull, build_gpu_cull_stuff, build_splats_pipeline, create_buffer, prefix_lod,
};
use crate::camera::Bbox;
use crate::packing::SplatsCameraUbo;

const CODEBOOK_BIT: u32 = 1 << 31;
/// 9 subspaces of 256 centroids, each 5 bytes padded to 2 words.
pub const CODEBOOK_WORDS: usize = 9 * 256 * 2;
/// 15 RGB coefficients padded to whole words.
pub const SH_ROW_WORDS: usize = 12;

/// See `layout_compact.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CompactSplat {
    /// Index of the largest quaternion component, then the other three as i8.
    pub rotation: [u8; 4],
    pub scale: [u8; 3],
    pub alpha: u8,
    pub sh_dc: [u8; 3],
    pub sh_indices: [u8; 9],
}

#[derive(Clone, Copy)]
pub struct CompactTier {
    pub count: usize,
    pub has_codebook: bool,
}

/// What must be known of a scene before its splats arrive.
#[derive(Clone)]
pub struct CompactScene {
    count: usize,
    sh_degree: ShDegree,
    /// Tier count, then the first splat and the start of the SH data of each tier.
    sh_directory: Vec<u32>,
    sh_words: usize,
}

impl CompactScene {
    pub fn new(sh_degree: ShDegree, tiers: &[CompactTier]) -> Self {
        assert!(matches!(sh_degree.get(), 0 | 3), "{sh_degree:?}");
        let mut count = 0;
        let mut sh_directory = vec![u32::try_from(tiers.len()).unwrap()];
        let mut sh_words = 1 + 2 * tiers.len();
        for &CompactTier {
            count: tier_count,
            has_codebook,
        } in tiers
        {
            let start = u32::try_from(sh_words).unwrap();
            assert_eq!(start & CODEBOOK_BIT, 0);
            sh_directory.push(u32::try_from(count).unwrap());
            sh_directory.push(if has_codebook {
                start | CODEBOOK_BIT
            } else {
                start
            });
            count += tier_count;
            sh_words += if has_codebook {
                CODEBOOK_WORDS
            } else if sh_degree.get() > 0 {
                tier_count * SH_ROW_WORDS
            } else {
                0
            };
        }
        Self {
            count,
            sh_degree,
            sh_directory,
            sh_words,
        }
    }

    /// Word of the SH buffer where the data of a tier starts.
    pub fn sh_start(&self, tier: usize) -> usize {
        (self.sh_directory[2 + 2 * tier] & !CODEBOOK_BIT) as usize
    }

    /// Bytes of the largest buffer that rendering the scene takes.
    pub fn max_binding_bytes(&self) -> u64 {
        (self.count * size_of::<CompactSplat>()).max(self.sh_words * size_of::<u32>()) as u64
    }
}

/// Consecutive splats of a [`CompactScene`].
pub struct CompactBatch {
    /// In world space.
    pub positions: Vec<Vec3>,
    /// SH rows or a codebook, to be written at word `sh_start`. May be empty.
    pub sh: Vec<u32>,
    pub sh_start: usize,
    pub splats: Vec<CompactSplat>,
}

pub(super) struct CompactPipelines {
    pub(super) cull: GpuCull,
    pub(super) splats: wgpu::RenderPipeline,
}

impl CompactPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        splats_layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            cull: build_gpu_cull(device, true, SplatLayout::Compact),
            splats: build_splats_pipeline(device, splats_layout, format, SplatLayout::Compact),
        }
    }
}

impl Renderer {
    /// Largest [`CompactScene::max_binding_bytes`] this renderer can draw, or `None` if it has no
    /// GPU culling.
    pub fn max_compact_binding_bytes(&self) -> Option<u64> {
        let limits = self.device.limits();
        let can_sort = limits.max_compute_workgroup_storage_size
            >= gaussamer_gpu_sort::SCATTER_WORKGROUP_STORAGE_BYTES;
        (self.gpu_cull.is_some() && can_sort).then_some(
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        )
    }

    /// Allocates the buffers of a scene without any splats in it yet.
    pub fn build_compact_resources(&self, scene: &CompactScene) -> SplatsResources {
        assert!(scene.max_binding_bytes() <= self.max_compact_binding_bytes().unwrap());
        let CompactScene {
            count: capacity,
            sh_degree,
            sh_directory,
            sh_words,
        } = scene;
        let pipelines = self.compact_pipelines();
        let storage = wgpu::BufferUsages::STORAGE;
        let gbuf = create_buffer(
            &self.device,
            "compact.splats",
            capacity * size_of::<CompactSplat>(),
            storage,
        );
        let pos_buf = create_buffer(
            &self.device,
            "compact.positions",
            capacity * size_of::<Vec3>(),
            storage,
        );
        let sh_rest_buf = create_buffer(
            &self.device,
            "compact.sh",
            sh_words * size_of::<u32>(),
            storage,
        );
        self.queue
            .write_buffer(&sh_rest_buf, 0, bytemuck::cast_slice(sh_directory));
        let ubo = create_buffer(
            &self.device,
            "compact.ubo",
            size_of::<SplatsCameraUbo>(),
            wgpu::BufferUsages::UNIFORM,
        );
        let sort_stuff = self.gpu_sorter.as_ref().unwrap().create_buffers(
            &self.device,
            u32::try_from(*capacity).unwrap(),
            DEPTH_SORT_PASSES,
        );
        let cull_stuff = build_gpu_cull_stuff(
            &self.device,
            &self.queue,
            &pipelines.cull,
            &ubo,
            &gbuf,
            &pos_buf,
            None,
            0,
            &sort_stuff,
        );
        let bind_group =
            self.splats_bind_group([&ubo, &gbuf, &sort_stuff.values_a, &sh_rest_buf, &pos_buf]);
        SplatsResources {
            bbox_sample: Vec::new(),
            bind_group,
            count: 0,
            cpu_cull_proxy: Arc::new(Vec::new()),
            foveated_strength: 0.0,
            gbuf,
            gpu_cull_stuff: Some(cull_stuff),
            gpu_sort_stuff: Some(sort_stuff),
            layout: SplatLayout::Compact,
            #[cfg(not(target_arch = "wasm32"))]
            lod_stuff: None,
            #[cfg(not(target_arch = "wasm32"))]
            occlusion_stuff: None,
            pos_buf,
            positions: Arc::new(Vec::new()),
            prefix_lod: prefix_lod::PrefixLodParams::platform_default(),
            robust_bbox: Bbox {
                min: Vec3::NEG_ONE,
                max: Vec3::ONE,
            },
            sh_degree: sh_degree.get(),
            sh_rest_buf,
            sh_rot_inv: Mat4::IDENTITY,
            sort_buf: None,
            #[cfg(not(target_arch = "wasm32"))]
            tile_raster_stuff: None,
            ubo,
            #[cfg(target_arch = "wasm32")]
            wasm_prepass: None,
        }
    }

    pub fn append_compact(&self, resources: &mut SplatsResources, batch: &CompactBatch) {
        let CompactBatch {
            positions,
            sh,
            sh_start,
            splats,
        } = batch;
        assert_eq!(positions.len(), splats.len());
        let first = resources.count as usize;
        let capacity = resources.capacity();
        assert!(first + splats.len() <= capacity);
        let write = |buffer, start, data| write_in_pieces(&self.queue, buffer, start, data);
        write(
            &resources.gbuf,
            first * size_of::<CompactSplat>(),
            bytemuck::cast_slice(splats),
        );
        write(
            &resources.pos_buf,
            first * size_of::<Vec3>(),
            bytemuck::cast_slice(positions),
        );
        write(
            &resources.sh_rest_buf,
            sh_start * size_of::<u32>(),
            bytemuck::cast_slice(sh),
        );
        resources.count += u32::try_from(splats.len()).unwrap();
        let cull_stuff = resources.gpu_cull_stuff.as_ref().unwrap();
        self.queue.write_buffer(
            &cull_stuff.params_buf,
            0,
            bytemuck::bytes_of(&GpuCullParams {
                num_splats: resources.count,
                capacity: cull_stuff.capacity,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        resources.extend_bbox(positions, first, capacity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_do_not_overlap() {
        let tiers =
            [(10, false), (1_000, true), (3, false)].map(|(count, has_codebook)| CompactTier {
                count,
                has_codebook,
            });
        let scene = CompactScene::new(ShDegree::new(3), &tiers);
        let directory = 1 + 2 * tiers.len();
        assert_eq!(scene.sh_start(0), directory);
        assert_eq!(scene.sh_start(1), directory + 10 * SH_ROW_WORDS);
        assert_eq!(scene.sh_start(2), scene.sh_start(1) + CODEBOOK_WORDS);
        assert_eq!(scene.sh_words, scene.sh_start(2) + 3 * SH_ROW_WORDS);
        assert_eq!(scene.count, 1_013);
        let is_codebook = |tier: usize| scene.sh_directory[2 + 2 * tier] & CODEBOOK_BIT != 0;
        assert_eq!([0, 1, 2].map(is_codebook), [false, true, false]);
    }

    #[test]
    fn scenes_without_sh_store_only_the_directory() {
        let tiers = [CompactTier {
            count: 5,
            has_codebook: false,
        }];
        let scene = CompactScene::new(ShDegree::new(0), &tiers);
        assert_eq!(scene.sh_words, 3);
        assert_eq!(
            scene.max_binding_bytes(),
            5 * size_of::<CompactSplat>() as u64
        );
    }
}
