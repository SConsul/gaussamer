use std::sync::{Arc, mpsc};

use bytemuck::{Pod, Zeroable};
use gaussamer_types::Gaussians;
use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

pub use wgpu::Color;

pub use self::compact::{
    CODEBOOK_WORDS, CompactBatch, CompactScene, CompactSplat, CompactTier, SH_ROW_WORDS,
};
pub use self::prefix_lod::PrefixLodParams;
#[cfg(target_arch = "wasm32")]
use self::upload::write_in_pieces;
use crate::camera::{Bbox, Camera};
#[cfg(target_arch = "wasm32")]
use crate::packing::GaussianGpu;
use crate::packing::{
    SH_REST_PAIRS_PER_SPLAT, SplatsCameraUbo, build_per_splat_arrays, depth_key_range,
    pack_sh_rest_f16,
};

mod compact;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpu_timing;
#[cfg(not(target_arch = "wasm32"))]
mod lod;
#[cfg(not(target_arch = "wasm32"))]
mod occlusion;
mod prefix_lod;
mod upload;
// GPU radix sort: `gaussamer_gpu_sort`, written in-tree, used on every target.
// It stays out of the inter-workgroup decoupled-lookback trap that hangs
// upstream `wgpu_sort` on Apple Metal (dispatch boundaries are the only
// synchronization; no subgroup ops), which also makes it WebGPU-baseline-safe.
// The old vendored web-splat sorter (`vendored_wgpu_sort`) is retired.

pub const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub struct Renderer {
    centers_pipeline: wgpu::RenderPipeline,
    centers_uniform_layout: wgpu::BindGroupLayout,
    device: wgpu::Device,
    /// GPU radix sort pipeline. `None` when the GPU-sort path isn't enabled.
    /// `gaussamer_gpu_sort::GpuRadixSort` on every target — no inter-workgroup
    /// lookback, so it runs on native Metal and WebGPU alike. It's the default
    /// (faster than CPU pdqsort on every corpus scene); on native
    /// `GSPLAT_GPU_SORT=0` opts back into the CPU sort (no runtime opt-out on
    /// wasm — the decision is compile-time features only).
    gpu_sorter: Option<gaussamer_gpu_sort::GpuRadixSort>,
    /// GPU-side cull pass. `Some` unless `GSPLAT_GPU_CULL=0` (native only), and
    /// only when the GPU sort is also active (the cull writes into the sorter's
    /// input buffers). On by default — the cull replaces the CPU pre-filter and
    /// the per-frame keys+values upload by writing directly into the sorter's
    /// input buffers with an atomic slot counter.
    gpu_cull: Option<GpuCull>,
    #[cfg(not(target_arch = "wasm32"))]
    occlusion: Option<occlusion::Occlusion>,
    /// Tile-based compute rasterizer (3DGS paper). `Some` iff
    /// `GSPLAT_TILE_RASTER=1` *and* both gpu_sort + gpu_cull are also on.
    /// Native-only — replaces the per-splat VS/FS draw with a compute
    /// pipeline that bins splats into 16×16 tiles, sorts tile entries, and
    /// alpha-composites per pixel inside one workgroup per tile.
    #[cfg(not(target_arch = "wasm32"))]
    tile_raster: Option<TileRaster>,
    /// LOD path (single-tier cluster summaries). `Some` iff `GSPLAT_LOD=1`
    /// and both gpu_sort + gpu_cull are also on. Native-only — clusters are
    /// built at scene load and a dedicated cull + VS variant are used at
    /// render time.
    #[cfg(not(target_arch = "wasm32"))]
    lod: Option<LodPipelines>,
    /// GPU pass-timestamp telemetry. `Some` iff `GSPLAT_TS=1` and the adapter
    /// supports `TIMESTAMP_QUERY`. Only the GPU-cull path is instrumented.
    #[cfg(not(target_arch = "wasm32"))]
    gpu_timing: Option<gpu_timing::GpuTiming>,
    output_format: wgpu::TextureFormat,
    #[cfg(target_arch = "wasm32")]
    blit_layout: wgpu::BindGroupLayout,
    #[cfg(target_arch = "wasm32")]
    blit_pipeline: wgpu::RenderPipeline,
    #[cfg(target_arch = "wasm32")]
    blit_sampler: wgpu::Sampler,
    /// Compute pre-pass: projects per-instance data (covariance, SH, conic) once
    /// instead of 6× per quad vertex. The thin VS reads from the prepass buffer.
    #[cfg(target_arch = "wasm32")]
    prepass_compute_layout: wgpu::BindGroupLayout,
    #[cfg(target_arch = "wasm32")]
    prepass_compute_pipeline: wgpu::ComputePipeline,
    #[cfg(target_arch = "wasm32")]
    prepass_render_layout: wgpu::BindGroupLayout,
    #[cfg(target_arch = "wasm32")]
    prepass_render_pipeline: wgpu::RenderPipeline,
    /// `Some` when the device has `VERTEX_WRITABLE_STORAGE`; required to write
    /// atomic counters from VS. Viewers running on browsers without that feature
    /// (WebGPU base spec doesn't include it) keep this as `None` and call sites
    /// must handle it explicitly.
    profile: Option<ProfilePipeline>,
    queue: wgpu::Queue,
    splats_layout: wgpu::BindGroupLayout,
    splats_pipeline: wgpu::RenderPipeline,
    /// Compiled on first use, so that other scenes do not wait for it.
    compact_pipelines: std::cell::OnceCell<compact::CompactPipelines>,
}

/// Whether a GPU-path toggle is enabled — true unless the var is set to `"0"`.
///
/// The GPU sort + cull path beats the CPU pdqsort default on every corpus
/// scene, so it runs by default; the env vars are the escape hatch for A/B
/// benchmarking and debugging on old drivers. Unset ⇒ enabled.
#[cfg(not(target_arch = "wasm32"))]
fn gpu_path_enabled(var: &str) -> bool {
    match std::env::var(var) {
        Ok(value) => value != "0",
        Err(std::env::VarError::NotPresent) => true,
        Err(e @ std::env::VarError::NotUnicode(_)) => panic!("{var}: {e:?}"),
    }
}

struct GpuCull {
    init_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    /// Single-thread dispatch after `cull` that primes the radix sorter's
    /// uniforms (num_keys, num_blocks) and indirect-dispatch args from the
    /// GPU-side visible count, so the sort only processes the visible range.
    finalize_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

#[cfg(not(target_arch = "wasm32"))]
struct TileRaster {
    /// Bind-group layout shared by `init`, `tile_assign`,
    /// `tile_assign_finalize`, and `range_extract`. The render target binding
    /// is added at the tile_render stage via a separate bind group (different
    /// per resize) — keeping it out of this layout lets the per-stage bind
    /// group stay viewport-agnostic.
    tile_layout: wgpu::BindGroupLayout,
    init_pipeline: wgpu::ComputePipeline,
    tile_assign_pipeline: wgpu::ComputePipeline,
    tile_assign_finalize_pipeline: wgpu::ComputePipeline,
    range_extract_pipeline: wgpu::ComputePipeline,
    tile_render_pipeline: wgpu::ComputePipeline,
    blit_layout: wgpu::BindGroupLayout,
    blit_pipeline: wgpu::RenderPipeline,
    blit_sampler: wgpu::Sampler,
}

struct ProfilePipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

#[cfg(not(target_arch = "wasm32"))]
struct LodPipelines {
    cull_layout: wgpu::BindGroupLayout,
    init_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    splats_layout: wgpu::BindGroupLayout,
    splats_pipeline: wgpu::RenderPipeline,
    /// Cluster size (K). Read once from `GSPLAT_LOD_K` at init; identical
    /// for every scene in this Renderer. Mismatch with the per-scene
    /// `cluster_k` is a bug.
    cluster_k: u32,
    /// Screen-radius threshold in pixels for the summary-vs-members
    /// decision. Read once from `GSPLAT_LOD_THRESH_PX`.
    threshold_px: f32,
}

/// Per-stage cull / draw counts gathered by a single profile frame. See
/// `splats_profile.wgsl` for the slot definitions.
#[derive(Clone, Copy, Debug)]
pub struct ProfileCounters {
    pub vs_dispatches: u32,
    pub cull_behind_camera: u32,
    pub cull_coarse_ndc: u32,
    pub cull_opacity: u32,
    pub cull_degenerate_cov: u32,
    pub cull_importance: u32,
    pub cull_aabb_off_screen: u32,
    pub drawn: u32,
    pub bucket_sh0: u32,
    pub bucket_sh1: u32,
    pub bucket_sh2: u32,
    pub bucket_sh3: u32,
    pub drawn_far: u32,
}

/// How the splats of a scene are packed.
#[derive(Clone, Copy)]
enum SplatLayout {
    /// `layout_compact.wgsl`
    Compact,
    /// `layout_full.wgsl`
    Full,
}

impl SplatLayout {
    const fn cull_shader(self) -> &'static str {
        match self {
            Self::Compact => concat!(
                include_str!("shaders/layout_compact.wgsl"),
                include_str!("shaders/cull_proxy_compact.wgsl"),
                include_str!("shaders/projection.wgsl"),
                include_str!("shaders/gpu_cull.wgsl"),
            ),
            Self::Full => concat!(
                include_str!("shaders/layout_full.wgsl"),
                include_str!("shaders/cull_proxy_full.wgsl"),
                include_str!("shaders/projection.wgsl"),
                include_str!("shaders/gpu_cull.wgsl"),
            ),
        }
    }

    const fn splats_shader(self) -> &'static str {
        match self {
            Self::Compact => concat!(
                include_str!("shaders/layout_compact.wgsl"),
                include_str!("shaders/sh_compact.wgsl"),
                include_str!("shaders/splats.wgsl"),
            ),
            Self::Full => concat!(
                include_str!("shaders/layout_full.wgsl"),
                include_str!("shaders/sh_full.wgsl"),
                include_str!("shaders/splats.wgsl"),
            ),
        }
    }
}

pub struct SplatsResources {
    layout: SplatLayout,
    bind_group: wgpu::BindGroup,
    count: u32,
    /// Per-splat `(world_radius_max, sigmoid_opacity)`. Arc-wrapped so the
    /// pipelined async cull can share the slice with rayon workers without
    /// blocking the main thread.
    cpu_cull_proxy: Arc<Vec<[f32; 2]>>,
    gbuf: wgpu::Buffer,
    /// World-space positions, 12 B/splat (flat f32×3), split out of `gbuf` so
    /// the GPU-cull pass reads only positions. The VS reads both.
    pos_buf: wgpu::Buffer,
    /// World-space positions kept on CPU for the per-frame depth-sort.
    /// Arc-wrapped so [`start_async_cull`] can hand a cheap reference to
    /// rayon workers.
    positions: Arc<Vec<Vec3>>,
    /// The few positions that `robust_bbox` depends on, so that the CPU need not keep them all.
    bbox_sample: Vec<Vec3>,
    /// Robust (2nd/98th-percentile) scene bbox, kept for per-frame depth-key
    /// normalization. Trimming outliers concentrates the 16-bit depth-key
    /// resolution on the geometry the camera actually orbits.
    robust_bbox: Bbox,
    sh_degree: u8,
    sh_rest_buf: wgpu::Buffer,
    /// Inverse of the scene rotation that was baked into positions+rotations
    /// at load time. The VS multiplies `view_dir` by this before SH evaluation
    /// so the SH (still in the *original* world frame) returns the right
    /// view-dependent color after the scene has been re-oriented. Identity
    /// when no transform sidecar was applied. See `apply_transform` in
    /// gaussamer-io for the wider story.
    sh_rot_inv: Mat4,
    /// Foveated-cull strength (0 = uniform, the bench default). Higher values
    /// raise the importance cull threshold quadratically with NDC distance
    /// from screen center — peripheral splats need more importance to draw.
    /// Useful for zoomed-in / VR / eye-tracked views.
    foveated_strength: f32,
    /// View-adaptive importance-prefix LOD config. `enabled == false` (native
    /// default, no env) ⇒ the cull processes the full count, byte-identical to
    /// no LOD. Wasm defaults it on.
    prefix_lod: prefix_lod::PrefixLodParams,
    /// Per-scene GPU radix sort buffers. `Some` iff `Renderer.gpu_sorter` is
    /// initialized and (on wasm) the scene fits the device limits.
    gpu_sort_stuff: Option<gaussamer_gpu_sort::SortBuffers>,
    /// GPU-cull per-scene state. `Some` iff `Renderer.gpu_cull` is enabled and
    /// (on wasm) the scene fits the device limits.
    gpu_cull_stuff: Option<GpuCullStuff>,
    #[cfg(not(target_arch = "wasm32"))]
    occlusion_stuff: Option<occlusion::OcclusionStuff>,
    /// Tile-raster per-scene state. `Some` iff `Renderer.tile_raster` is on.
    /// Native-only. Storage texture is sized to the *last* viewport rendered;
    /// `render_splats_encode_inner` re-creates it on resize.
    #[cfg(not(target_arch = "wasm32"))]
    tile_raster_stuff: Option<std::cell::RefCell<TileRasterStuff>>,
    /// LOD per-scene state. `Some` iff `Renderer.lod` is enabled.
    #[cfg(not(target_arch = "wasm32"))]
    lod_stuff: Option<LodStuff>,
    /// Double-buffered compute pre-pass state. `Some` only on the wasm CPU
    /// fallback path (no GPU cull); the GPU-cull path draws from `values_a`
    /// via `draw_indirect` and never runs the prepass.
    #[cfg(target_arch = "wasm32")]
    wasm_prepass: Option<WasmPrepass>,
    /// Draw-time source of sorted splat indices for the VS. `None` on the
    /// GPU-cull path, where the draw binds `gpu_sort_stuff.values_a` directly
    /// (the radix sort leaves its output there) — saving a count×4-byte
    /// allocation and a per-frame copy. `Some` on every path that uploads
    /// CPU-computed indices (CPU sort, precomputed cull, wasm prepass).
    sort_buf: Option<wgpu::Buffer>,
    ubo: wgpu::Buffer,
}

#[cfg(not(target_arch = "wasm32"))]
struct LodStuff {
    _summary_gbuf: wgpu::Buffer,
    _member_table_buf: wgpu::Buffer,
    _params_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    sort_dispatch_args_buf: wgpu::Buffer,
    cull_bind_group: wgpu::BindGroup,
    /// Splats render bind group with the extra summary binding wired in.
    /// Replaces the regular `bind_group` when LOD is active.
    splats_bind_group: wgpu::BindGroup,
    num_clusters: u32,
}

struct GpuCullStuff {
    /// Per-splat `(world_radius_max, sigmoid_opacity)` on the GPU, COPY_DST so
    /// the progressive [`Renderer::append_tier`] can write appended tiers into
    /// the tail.
    ///
    /// `None` for [`SplatLayout::Compact`], whose cull reads the splats.
    cull_proxy_buf: Option<wgpu::Buffer>,
    indirect_args_buf: wgpu::Buffer,
    /// 3×u32 `(workgroups_x, 1, 1)` written by `finalize` and consumed by
    /// the radix sort's histogram + scatter passes via
    /// `record_sort_indirect`. Lives in its own buffer (separate from
    /// `indirect_args_buf`) for clarity; both are GPU-written so neither
    /// has COPY_DST.
    sort_dispatch_args_buf: wgpu::Buffer,
    /// `GpuCullParams` (num_splats, capacity). COPY_DST so `append_tier` can
    /// bump `num_splats` as progressive tiers land.
    params_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Capacity of the sort buffers (rounded up to sort `BLOCK_KEYS`). The
    /// init dispatch fills `[0..capacity)` of `keys_a` with the sentinel.
    capacity: u32,
}

/// Double-buffered compute pre-pass state for the wasm CPU-fallback path.
/// Alternating frames use slot 0 vs 1 to avoid a write-after-read stall
/// between the compute pass (writes the slot's buffer) and the previous
/// frame's render pass (reads it).
#[cfg(target_arch = "wasm32")]
struct WasmPrepass {
    compute_bgs: [wgpu::BindGroup; 2],
    frame: std::cell::Cell<u32>,
    /// Per-frame visible-count buffer the host writes each frame.
    params_buf: wgpu::Buffer,
    render_bgs: [wgpu::BindGroup; 2],
}

#[cfg(not(target_arch = "wasm32"))]
struct TileRasterStuff {
    /// Sort buffers for the per-tile entries. Sized for `4 × num_splats`
    /// pairs by default — at MAX_TILES_PER_SPLAT=64 the worst case is
    /// 64× num_splats, but realistic scenes use ~3–6× so 4× is a balance.
    /// If we hit overflow we silently drop tail entries; tune higher then.
    tile_sort_stuff: gaussamer_gpu_sort::SortBuffers,
    /// Atomic counter for tile_entry allocation, single u32.
    entry_count_buf: wgpu::Buffer,
    /// 3×u32 `(workgroups_x, 1, 1)` for the tile-entry sort's
    /// `record_sort_indirect`. Written by `tile_assign_finalize`.
    sort_dispatch_args_buf: wgpu::Buffer,
    /// tile_ranges: per-tile (start, end) in the sorted tile-entry buffer.
    /// Lives in 8 × tiles_x × tiles_y bytes (2 u32 per tile).
    tile_ranges_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    /// Dispatch counts for `init` (entries_capacity / 256) and `tile_assign`
    /// (num_splats / 256) — both CPU-known.
    init_workgroups: u32,
    tile_assign_workgroups: u32,
    /// Width × Height of the storage texture. Rebuilt on viewport change.
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    render_target_size: (u32, u32),
    tiles: (u32, u32),
    /// Bind groups depend on the storage texture; rebuilt with it.
    bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
    entries_capacity: u32,
}

impl SplatsResources {
    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    pub fn positions_arc(&self) -> Arc<Vec<Vec3>> {
        Arc::clone(&self.positions)
    }

    pub fn cull_proxy_arc(&self) -> Arc<Vec<[f32; 2]>> {
        Arc::clone(&self.cpu_cull_proxy)
    }

    /// `(min_view_z, inv_range)` for this frame's `view`, feeding the 16-bit
    /// depth-key normalization shared by the CPU cull and the GPU cull shaders.
    pub fn depth_key_range(&self, view: Mat4) -> (f32, f32) {
        depth_key_range(view, &self.robust_bbox)
    }

    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Accounts for `positions`, which start at splat `first` of a scene of `capacity`, in the
    /// range of the depth keys.
    fn extend_bbox(&mut self, positions: &[Vec3], first: usize, capacity: usize) {
        self.bbox_sample
            .extend(sample_for_bbox(positions, first, capacity));
        self.robust_bbox = Bbox::from_positions_robust(&self.bbox_sample);
    }

    /// Number of splats the GPU buffers have room for.
    fn capacity(&self) -> usize {
        self.pos_buf.size() as usize / std::mem::size_of::<[f32; 3]>()
    }

    /// `true` when this scene culls + sorts entirely on the GPU, so the
    /// per-frame CPU sort over [`Self::positions`] is dead work.
    pub const fn uses_gpu_cull(&self) -> bool {
        self.gpu_cull_stuff.is_some()
    }

    /// Release the CPU position copy. Valid only on the GPU-cull path, where
    /// nothing reads [`Self::positions`] per frame; the caller keeps its own
    /// position source (e.g. the original `Gaussians`) for picking.
    pub fn release_positions(&mut self) {
        assert!(self.uses_gpu_cull());
        self.positions = Arc::new(Vec::new());
    }

    /// Record the inverse of the scene rotation that was applied at load time
    /// so the VS can rotate `view_dir` back into the original SH frame.
    /// Pass `Mat4::IDENTITY` (the default) when no transform was applied.
    pub const fn set_sh_rot_inv(&mut self, m: Mat4) {
        self.sh_rot_inv = m;
    }

    /// Foveated-cull strength. 0 (default) = uniform importance cull, matches
    /// the bench. Typical interactive value 0.5–1.0; higher means more
    /// aggressive periphery cull.
    pub const fn set_foveated_strength(&mut self, s: f32) {
        self.foveated_strength = s;
    }

    pub const fn foveated_strength(&self) -> f32 {
        self.foveated_strength
    }

    /// Override the view-adaptive importance-prefix LOD config (see
    /// [`prefix_lod::PrefixLodParams`]). The viewer calls this to honor the
    /// `?lod=` URL param; unset leaves the per-platform default.
    pub const fn set_prefix_lod(&mut self, params: prefix_lod::PrefixLodParams) {
        self.prefix_lod = params;
    }

    pub const fn prefix_lod(&self) -> prefix_lod::PrefixLodParams {
        self.prefix_lod
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderTimings {
    pub encode_ns: u64,
    pub sort_ns: u64,
    pub submit_ns: u64,
    pub total_ns: u64,
    /// Splats that survived the CPU importance pre-cull and were sorted +
    /// uploaded for drawing. The GPU's own importance / NDC / det cull runs
    /// on this count and may discard more.
    pub visible_count: u32,
}

/// Pre-computed CPU cull + sort output: depth-sorted splat indices ready
/// for direct upload to `sort_buf`. Produced by [`cpu_cull_and_sort`] /
/// [`start_async_cull`], consumed by [`Renderer::render_splats_encode_with_cull`].
#[derive(Clone)]
pub struct CullResult {
    pub sort_idx: Arc<Vec<u32>>,
}

impl Renderer {
    pub fn new() -> Self {
        let (device, queue) = create_default_device(None);
        Self::from_device(device, queue, HEADLESS_FORMAT)
    }

    fn compact_pipelines(&self) -> &compact::CompactPipelines {
        self.compact_pipelines.get_or_init(|| {
            compact::CompactPipelines::new(&self.device, &self.splats_layout, self.output_format)
        })
    }

    fn splats_pipeline(&self, layout: SplatLayout) -> &wgpu::RenderPipeline {
        match layout {
            SplatLayout::Compact => &self.compact_pipelines().splats,
            SplatLayout::Full => &self.splats_pipeline,
        }
    }

    /// `buffers` are in binding order.
    fn splats_bind_group(&self, buffers: [&wgpu::Buffer; 5]) -> wgpu::BindGroup {
        let entries = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats.bind_group"),
            layout: &self.splats_layout,
            entries: &entries,
        })
    }

    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Block CPU until all previously submitted GPU work completes. Used by
    /// the bench harness to make per-frame wall-time include GPU pass time.
    pub fn poll(&self) {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }

    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Latest GPU pass timings, or `None` when telemetry is off (`GSPLAT_TS`
    /// unset), unsupported, or no measured frame has been read back yet.
    /// Native-only; the GPU-cull path is the only instrumented path.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn gpu_pass_times(&self) -> Option<gpu_timing::GpuPassTimes> {
        self.gpu_timing
            .as_ref()
            .and_then(gpu_timing::GpuTiming::latest)
    }

    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        let output_format_for_pipeline = output_format;

        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/centers.wgsl"));
        let centers_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("centers.uniform"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("centers.pipeline_layout"),
            bind_group_layouts: &[Some(&centers_uniform_layout)],
            immediate_size: 0,
        });
        let centers_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("centers"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format_for_pipeline,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            cache: None,
            multiview_mask: None,
        });

        let splats_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats.bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let splats_pipeline = build_splats_pipeline(
            &device,
            &splats_layout,
            output_format_for_pipeline,
            SplatLayout::Full,
        );

        let profile = device
            .features()
            .contains(wgpu::Features::VERTEX_WRITABLE_STORAGE)
            .then(|| build_profile_pipeline(&device, output_format_for_pipeline));

        // GPU sort + cull is the native default (compiled in via the `gpu-cull`
        // default feature); `gpu_path_enabled` is the runtime opt-out. Building
        // `--no-default-features` drops the path at compile time, so the
        // `cfg!` guard keeps the env var inert when the code isn't there.
        // On wasm the env-var opt-out doesn't exist (no `std::env`); the
        // decision is compile-time features only.
        #[cfg(not(target_arch = "wasm32"))]
        let gpu_sort_on = cfg!(feature = "gpu-sort") && gpu_path_enabled("GSPLAT_GPU_SORT");
        #[cfg(target_arch = "wasm32")]
        let gpu_sort_on = cfg!(feature = "gpu-sort");
        let gpu_sorter = gpu_sort_on.then(|| gaussamer_gpu_sort::GpuRadixSort::new(&device));

        // GPU-cull pass. The cull writes straight into the sorter's input
        // buffers, so it requires the GPU sort to be active; `GSPLAT_GPU_SORT=0`
        // therefore disables the cull too.
        #[cfg(not(target_arch = "wasm32"))]
        let gpu_cull_on = gpu_sorter.is_some()
            && cfg!(feature = "gpu-cull")
            && gpu_path_enabled("GSPLAT_GPU_CULL");
        #[cfg(target_arch = "wasm32")]
        let gpu_cull_on = gpu_sorter.is_some() && cfg!(feature = "gpu-cull");
        #[cfg(not(target_arch = "wasm32"))]
        let occlusion = occlusion::requested().then(|| {
            assert!(gpu_cull_on);
            occlusion::Occlusion::new(&device)
        });
        // The occlusion passes project every candidate themselves.
        #[cfg(not(target_arch = "wasm32"))]
        let exact_reject = occlusion.is_none();
        #[cfg(target_arch = "wasm32")]
        let exact_reject = true;
        let gpu_cull =
            gpu_cull_on.then(|| build_gpu_cull(&device, exact_reject, SplatLayout::Full));

        // Tile-raster path. Composes on top of gpu-cull by consuming its
        // depth-sorted visible-splat list into a per-tile binning +
        // compositing compute pipeline.
        #[cfg(not(target_arch = "wasm32"))]
        let tile_raster = (gpu_cull.is_some() && cfg!(feature = "tile-raster"))
            .then(|| build_tile_raster(&device, output_format_for_pipeline));

        // Hierarchical LOD path.
        #[cfg(not(target_arch = "wasm32"))]
        let lod = (gpu_cull.is_some() && cfg!(feature = "lod"))
            .then(|| build_lod_pipelines(&device, output_format_for_pipeline));

        // GPU pass-timestamp telemetry (opt-in via `GSPLAT_TS=1`). Requires the
        // device to have been created with `TIMESTAMP_QUERY` — the request is
        // gated on the same env var, so a missing feature here means the
        // adapter lacks it. Warn once and continue without.
        #[cfg(not(target_arch = "wasm32"))]
        let gpu_timing = gpu_timing::requested().then(|| {
            if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                Some(gpu_timing::GpuTiming::new(&device, &queue))
            } else {
                log::warn!("GSPLAT_TS=1 but adapter lacks TIMESTAMP_QUERY; timing disabled");
                None
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        let gpu_timing = gpu_timing.flatten();

        #[cfg(target_arch = "wasm32")]
        let (blit_layout, blit_pipeline, blit_sampler) =
            build_blit_pipeline(&device, output_format_for_pipeline);

        #[cfg(target_arch = "wasm32")]
        let (
            prepass_compute_layout,
            prepass_compute_pipeline,
            prepass_render_layout,
            prepass_render_pipeline,
        ) = build_prepass_pipelines(&device, output_format_for_pipeline);

        Self {
            centers_pipeline,
            centers_uniform_layout,
            device,
            gpu_sorter,
            gpu_cull,
            #[cfg(not(target_arch = "wasm32"))]
            occlusion,
            #[cfg(not(target_arch = "wasm32"))]
            tile_raster,
            #[cfg(not(target_arch = "wasm32"))]
            lod,
            #[cfg(not(target_arch = "wasm32"))]
            gpu_timing,
            output_format,
            #[cfg(target_arch = "wasm32")]
            blit_layout,
            #[cfg(target_arch = "wasm32")]
            blit_pipeline,
            #[cfg(target_arch = "wasm32")]
            blit_sampler,
            #[cfg(target_arch = "wasm32")]
            prepass_compute_layout,
            #[cfg(target_arch = "wasm32")]
            prepass_compute_pipeline,
            #[cfg(target_arch = "wasm32")]
            prepass_render_layout,
            #[cfg(target_arch = "wasm32")]
            prepass_render_pipeline,
            profile,
            queue,
            splats_layout,
            splats_pipeline,
            compact_pipelines: std::cell::OnceCell::new(),
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn create_blit_bind_group(&self, src_view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit.bind_group"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        })
    }

    #[cfg(target_arch = "wasm32")]
    pub const fn blit_pipeline(&self) -> &wgpu::RenderPipeline {
        &self.blit_pipeline
    }

    /// Streaming-load fast path: replace just the `sh_rest_buf` (and
    /// rebuild the primary bind group, which references it) on an
    /// existing [`SplatsResources`]. Used by the streaming web flow
    /// to finalise SH-3 colour after a partial SH-0 launch — avoids
    /// re-uploading the ~192 MB `gbuf` (positions/rotations/scale/
    /// opacity/sh_dc), which is identical between the partial and
    /// the full scene.
    ///
    /// Native-only (no `lod_stuff` / `tile_raster_stuff` rewiring
    /// here — those bind groups also reference `sh_rest_buf`). The
    /// streaming web path is the only consumer today; tile-raster /
    /// LOD are opt-in and aren't used in streaming.
    pub fn swap_sh_rest(
        &self,
        resources: &mut SplatsResources,
        sh_rest: &[f32],
        sh_degree: gaussamer_types::ShDegree,
    ) {
        let count = resources.count as usize;
        let packed = pack_sh_rest_f16(sh_rest, count, sh_degree);
        resources.sh_rest_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splats.sh_rest"),
                contents: bytemuck::cast_slice(&packed),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let splats_sort_binding: &wgpu::Buffer = match resources.sort_buf.as_ref() {
            Some(b) => b,
            None => &resources.gpu_sort_stuff.as_ref().unwrap().values_a,
        };
        resources.bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats.bind_group"),
            layout: &self.splats_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resources.ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: resources.gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: splats_sort_binding.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: resources.sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: resources.pos_buf.as_entire_binding(),
                },
            ],
        });
        // The prepass bind groups (fallback path only) reference `sh_rest_buf`,
        // so rebuild them against the new buffer.
        #[cfg(target_arch = "wasm32")]
        if resources.wasm_prepass.is_some() {
            resources.wasm_prepass = Some(self.build_wasm_prepass(
                &resources.ubo,
                &resources.gbuf,
                &resources.pos_buf,
                resources.sort_buf.as_ref().unwrap(),
                &resources.sh_rest_buf,
                count,
            ));
        }
        resources.sh_degree = sh_degree.get();
    }

    /// Build GPU buffers + the CPU-side state needed for per-frame sort/cull.
    /// `positions` is cloned into [`SplatsResources`] so the caller can drop
    /// the rest of [`Gaussians`] right after — sh_rest / rotation / scale /
    /// opacity / sh_dc don't need to stay resident.
    #[vor::profile]
    pub fn build_splats_resources(&self, gaussians: &Gaussians) -> SplatsResources {
        let count = gaussians.count();
        let (gpu_data, cpu_cull_proxy) = build_per_splat_arrays(gaussians);
        let gbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splats.gaussians"),
                contents: bytemuck::cast_slice(&gpu_data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let positions_flat = flatten_positions(&gaussians.positions);
        let pos_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splats.positions"),
                contents: bytemuck::cast_slice(&positions_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sh_rest_packed = pack_sh_rest_f16(&gaussians.sh_rest, count, gaussians.sh_degree);
        let sh_rest_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splats.sh_rest"),
                contents: bytemuck::cast_slice(&sh_rest_packed),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ubo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.ubo"),
            size: std::mem::size_of::<SplatsCameraUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The GPU cull+sort path is used when the sorter is present and (on
        // wasm) the scene's storage bindings fit the device limits; otherwise
        // we fall back to the CPU cull + upload into `sort_buf`.
        let gpu_ok = gpu_cull_fits_limits(&self.device, count as u32, SH_REST_PAIRS_PER_SPLAT);
        let gpu_sort_stuff = self
            .gpu_sorter
            .as_ref()
            .filter(|_| gpu_ok)
            .map(|s| s.create_buffers(&self.device, count as u32, DEPTH_SORT_PASSES));
        let gpu_cull_stuff = match (self.gpu_cull.as_ref(), gpu_sort_stuff.as_ref()) {
            (Some(cull), Some(sort_stuff)) => Some(build_gpu_cull_stuff(
                &self.device,
                &self.queue,
                cull,
                &ubo,
                &gbuf,
                &pos_buf,
                Some(&cpu_cull_proxy),
                count as u32,
                sort_stuff,
            )),
            (Some(_), None) | (None, _) => None,
        };

        // On the GPU-cull path the sort leaves the sorted splat indices in
        // `gpu_sort_stuff.values_a`, which the draw binds directly — so
        // `sort_buf` is never allocated (~23 MB on garden). Every other path
        // uploads CPU-computed indices into `sort_buf`.
        let draw_from_values_a = gpu_cull_stuff.is_some();
        let sort_buf = (!draw_from_values_a).then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splats.sort"),
                size: (count as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let splats_sort_binding: &wgpu::Buffer = match sort_buf.as_ref() {
            Some(b) => b,
            None => &gpu_sort_stuff.as_ref().unwrap().values_a,
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats.bind_group"),
            layout: &self.splats_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: splats_sort_binding.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pos_buf.as_entire_binding(),
                },
            ],
        });

        #[cfg(not(target_arch = "wasm32"))]
        let tile_raster_stuff = match (
            self.tile_raster.as_ref(),
            gpu_sort_stuff.as_ref(),
            gpu_cull_stuff.as_ref(),
        ) {
            (Some(tr), Some(sort_stuff), Some(cull_stuff)) => {
                Some(std::cell::RefCell::new(build_tile_raster_stuff(
                    &self.device,
                    self.gpu_sorter.as_ref().unwrap(),
                    tr,
                    &ubo,
                    &gbuf,
                    &pos_buf,
                    &sh_rest_buf,
                    sort_stuff,
                    cull_stuff,
                    count as u32,
                )))
            }
            _ => None,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let occlusion_stuff = self.occlusion.as_ref().map(|occlusion| {
            let sort_stuff = gpu_sort_stuff.as_ref().unwrap();
            let cull_stuff = gpu_cull_stuff.as_ref().unwrap();
            let candidates = occlusion::Candidates::new(&self.device, cull_stuff.capacity);
            let cull = gpu_cull_bind_group(
                &self.device,
                self.gpu_cull.as_ref().unwrap(),
                [
                    &ubo,
                    &pos_buf,
                    cull_stuff.cull_proxy_buf.as_ref().unwrap(),
                    &candidates.keys,
                    &candidates.values,
                    &candidates.args,
                    &cull_stuff.params_buf,
                    sort_stuff.uniforms_buffer(),
                    &cull_stuff.sort_dispatch_args_buf,
                    &gbuf,
                ],
            );
            occlusion.build_stuff(
                &self.device,
                candidates,
                cull,
                &occlusion::SceneBuffers {
                    camera: &ubo,
                    draw_args: &cull_stuff.indirect_args_buf,
                    gaussians: &gbuf,
                    keys: &sort_stuff.keys_a,
                    positions: &pos_buf,
                    values: &sort_stuff.values_a,
                },
            )
        });
        #[cfg(not(target_arch = "wasm32"))]
        let lod_stuff = match (
            self.lod.as_ref(),
            gpu_sort_stuff.as_ref(),
            gpu_cull_stuff.as_ref(),
        ) {
            (Some(lod), Some(sort_stuff), Some(cull_stuff)) => Some(build_lod_stuff(
                &self.device,
                lod,
                gaussians,
                &ubo,
                &gbuf,
                &pos_buf,
                &sh_rest_buf,
                &cpu_cull_proxy,
                sort_stuff,
                cull_stuff,
                count as u32,
            )),
            _ => None,
        };

        // The compute pre-pass only serves the wasm CPU-fallback path (thin VS
        // reading a projected-instance buffer); the GPU-cull path draws inline
        // via `splats.wgsl` + draw_indirect, so it builds no prepass.
        #[cfg(target_arch = "wasm32")]
        let wasm_prepass = sort_buf
            .as_ref()
            .map(|sb| self.build_wasm_prepass(&ubo, &gbuf, &pos_buf, sb, &sh_rest_buf, count));

        SplatsResources {
            layout: SplatLayout::Full,
            bind_group,
            count: count as u32,
            cpu_cull_proxy: Arc::new(cpu_cull_proxy),
            foveated_strength: 0.0,
            gbuf,
            gpu_sort_stuff,
            gpu_cull_stuff,
            #[cfg(not(target_arch = "wasm32"))]
            occlusion_stuff,
            #[cfg(not(target_arch = "wasm32"))]
            tile_raster_stuff,
            #[cfg(not(target_arch = "wasm32"))]
            lod_stuff,
            pos_buf,
            positions: Arc::new(gaussians.positions.clone()),
            prefix_lod: prefix_lod::PrefixLodParams::platform_default(),
            bbox_sample: Vec::new(),
            robust_bbox: Bbox::from_positions_robust(&gaussians.positions),
            #[cfg(target_arch = "wasm32")]
            wasm_prepass,
            sh_degree: gaussians.sh_degree.get(),
            sh_rest_buf,
            sh_rot_inv: Mat4::IDENTITY,
            sort_buf,
            ubo,
        }
    }

    /// Build the double-buffered compute pre-pass state for the CPU-fallback
    /// render path. `count` sizes the per-instance prepass buffers (pass the
    /// full capacity on the progressive path). `sort_buf` is the sorted-index
    /// source the thin VS reads.
    #[cfg(target_arch = "wasm32")]
    fn build_wasm_prepass(
        &self,
        ubo: &wgpu::Buffer,
        gbuf: &wgpu::Buffer,
        pos_buf: &wgpu::Buffer,
        sort_buf: &wgpu::Buffer,
        sh_rest_buf: &wgpu::Buffer,
        count: usize,
    ) -> WasmPrepass {
        let bufs = std::array::from_fn(|i| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if i == 0 {
                    "prepass.buf.0"
                } else {
                    "prepass.buf.1"
                }),
                size: (count as u64) * 64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prepass.params"),
            size: std::mem::size_of::<PrepassParams>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (compute_bgs, render_bgs) = build_prepass_bind_groups(
            &self.device,
            &self.prepass_compute_layout,
            &self.prepass_render_layout,
            ubo,
            gbuf,
            pos_buf,
            sort_buf,
            sh_rest_buf,
            &bufs,
            &params_buf,
        );
        WasmPrepass {
            compute_bgs,
            frame: std::cell::Cell::new(0),
            params_buf,
            render_bgs,
        }
    }

    /// Build resources with GPU buffers pre-sized for `capacity` splats
    /// but filled with only `first`'s splats. Subsequent tiers are written
    /// into the tail via [`Self::append_tier`] — no rebuild, no re-pack of
    /// already-loaded splats. Used by the progressive (`.pspz`) web path.
    ///
    /// The GPU cull+sort path (default) reads `num_splats` from a uniform the
    /// append bumps, so a partially-filled capacity buffer Just Works; the CPU
    /// fallback grows `positions` + `sort_buf` the same way. The bind groups
    /// built once here stay valid across appends.
    #[cfg(target_arch = "wasm32")]
    pub fn build_splats_resources_capacity(
        &self,
        first: &Gaussians,
        capacity: usize,
    ) -> SplatsResources {
        let n0 = first.count();
        assert!(
            n0 <= capacity,
            "first tier {n0} exceeds capacity {capacity}"
        );
        let (gpu_data, cpu_cull_proxy) = build_per_splat_arrays(first);
        let gbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.gaussians.capacity"),
            size: (capacity * std::mem::size_of::<GaussianGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        write_in_pieces(&self.queue, &gbuf, 0, bytemuck::cast_slice(&gpu_data));

        let pos_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.positions.capacity"),
            size: (capacity * std::mem::size_of::<[f32; 3]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        write_in_pieces(
            &self.queue,
            &pos_buf,
            0,
            bytemuck::cast_slice(&flatten_positions(&first.positions)),
        );

        let sh_rest_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.sh_rest.capacity"),
            size: (capacity * SH_REST_PAIRS_PER_SPLAT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sh_rest_packed = pack_sh_rest_f16(&first.sh_rest, n0, first.sh_degree);
        write_in_pieces(
            &self.queue,
            &sh_rest_buf,
            0,
            bytemuck::cast_slice(&sh_rest_packed),
        );

        let ubo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.ubo"),
            size: std::mem::size_of::<SplatsCameraUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Buffers are pre-sized to the full capacity, so the limits check uses
        // `capacity` (not `n0`): a later tier can't grow past it.
        let gpu_ok = gpu_cull_fits_limits(&self.device, capacity as u32, SH_REST_PAIRS_PER_SPLAT);
        let gpu_sort_stuff = self
            .gpu_sorter
            .as_ref()
            .filter(|_| gpu_ok)
            .map(|s| s.create_buffers(&self.device, capacity as u32, DEPTH_SORT_PASSES));
        let gpu_cull_stuff = match (self.gpu_cull.as_ref(), gpu_sort_stuff.as_ref()) {
            (Some(cull), Some(sort_stuff)) => Some(build_gpu_cull_stuff(
                &self.device,
                &self.queue,
                cull,
                &ubo,
                &gbuf,
                &pos_buf,
                Some(&cpu_cull_proxy),
                n0 as u32,
                sort_stuff,
            )),
            (Some(_), None) | (None, _) => None,
        };
        let draw_from_values_a = gpu_cull_stuff.is_some();
        let sort_buf = (!draw_from_values_a).then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splats.sort"),
                size: (capacity as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let splats_sort_binding: &wgpu::Buffer = match sort_buf.as_ref() {
            Some(b) => b,
            None => &gpu_sort_stuff.as_ref().unwrap().values_a,
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats.bind_group"),
            layout: &self.splats_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: splats_sort_binding.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pos_buf.as_entire_binding(),
                },
            ],
        });

        let wasm_prepass = sort_buf
            .as_ref()
            .map(|sb| self.build_wasm_prepass(&ubo, &gbuf, &pos_buf, sb, &sh_rest_buf, capacity));

        let bbox_sample: Vec<Vec3> = sample_for_bbox(&first.positions, 0, capacity).collect();
        let robust_bbox = Bbox::from_positions_robust(&bbox_sample);
        // Only the CPU cull reads the full copies.
        let (positions, cpu_cull_proxy) = if gpu_cull_stuff.is_some() {
            (Vec::new(), Vec::new())
        } else {
            (first.positions.clone(), cpu_cull_proxy)
        };
        SplatsResources {
            layout: SplatLayout::Full,
            bbox_sample,
            bind_group,
            count: n0 as u32,
            cpu_cull_proxy: Arc::new(cpu_cull_proxy),
            foveated_strength: 0.0,
            gbuf,
            gpu_sort_stuff,
            gpu_cull_stuff,
            pos_buf,
            positions: Arc::new(positions),
            prefix_lod: prefix_lod::PrefixLodParams::platform_default(),
            robust_bbox,
            wasm_prepass,
            sh_degree: first.sh_degree.get(),
            sh_rest_buf,
            sh_rot_inv: Mat4::IDENTITY,
            sort_buf,
            ubo,
        }
    }

    /// Append a tier's splats to the tail of a capacity-built
    /// [`SplatsResources`]: write the packed gbuf + SH-rest slices at the
    /// current offset and grow the CPU `positions` / cull-proxy the
    /// depth-sort iterates. No bind-group rebuild, no re-pack of loaded
    /// splats. The caller guarantees the running total stays within the
    /// `capacity` the buffers were sized for.
    #[cfg(target_arch = "wasm32")]
    pub fn append_tier(&self, resources: &mut SplatsResources, tier: &Gaussians) {
        let offset = resources.count as usize;
        let (gpu_data, cull_proxy) = build_per_splat_arrays(tier);
        write_in_pieces(
            &self.queue,
            &resources.gbuf,
            offset * std::mem::size_of::<GaussianGpu>(),
            bytemuck::cast_slice(&gpu_data),
        );
        write_in_pieces(
            &self.queue,
            &resources.pos_buf,
            offset * std::mem::size_of::<[f32; 3]>(),
            bytemuck::cast_slice(&flatten_positions(&tier.positions)),
        );
        let packed = pack_sh_rest_f16(&tier.sh_rest, tier.count(), tier.sh_degree);
        write_in_pieces(
            &self.queue,
            &resources.sh_rest_buf,
            offset * SH_REST_PAIRS_PER_SPLAT * 4,
            bytemuck::cast_slice(&packed),
        );
        // The GPU cull reads the appended tier straight from `cull_proxy_buf`
        // and bounds itself by `params.num_splats`, so write the proxy tail and
        // bump the count in the uniform. Without this the cull would ignore the
        // newly appended splats.
        if let Some(cull_stuff) = resources.gpu_cull_stuff.as_ref() {
            write_in_pieces(
                &self.queue,
                cull_stuff.cull_proxy_buf.as_ref().unwrap(),
                offset * std::mem::size_of::<[f32; 2]>(),
                bytemuck::cast_slice(&cull_proxy),
            );
            let params = GpuCullParams {
                num_splats: resources.count + tier.count() as u32,
                capacity: cull_stuff.capacity,
                _pad0: 0,
                _pad1: 0,
            };
            self.queue
                .write_buffer(&cull_stuff.params_buf, 0, bytemuck::bytes_of(&params));
        }
        if !resources.uses_gpu_cull() {
            Arc::make_mut(&mut resources.positions).extend_from_slice(&tier.positions);
            Arc::make_mut(&mut resources.cpu_cull_proxy).extend_from_slice(&cull_proxy);
        }
        resources.count += tier.count() as u32;
        // Widen the depth-key range to cover the newly appended tier so its
        // splats don't all clamp to one 16-bit bucket.
        let capacity = resources.capacity();
        resources.extend_bbox(&tier.positions, offset, capacity);
    }

    /// Progressive incremental upload is a web path; see
    /// [`Self::build_splats_resources_capacity`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn append_tier(&self, _resources: &mut SplatsResources, _tier: &Gaussians) {
        unimplemented!()
    }

    /// Native fallback: progressive incremental upload is a wasm/web path
    /// (the native bench eager-reads `.pspz`), so just build normally —
    /// `capacity` is unused. Keeps `gaussamer-viewer` compiling on native.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn build_splats_resources_capacity(
        &self,
        first: &Gaussians,
        _capacity: usize,
    ) -> SplatsResources {
        self.build_splats_resources(first)
    }

    pub fn render_splats_to_view(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
    ) -> RenderTimings {
        let (cb, mut timings) =
            self.render_splats_encode_inner(view, resources, camera, viewport, None, true);
        let submit_start = web_time::Instant::now();
        self.queue.submit(std::iter::once(cb));
        let submit_ns = submit_start.elapsed().as_nanos() as u64;
        timings.submit_ns = submit_ns;
        timings.total_ns += submit_ns;
        timings
    }

    pub fn render_splats_encode(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
    ) -> (wgpu::CommandBuffer, RenderTimings) {
        self.render_splats_encode_inner(view, resources, camera, viewport, None, true)
    }

    pub fn render_splats_encode_with_cull(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
        cull: &CullResult,
        sort_dirty: bool,
    ) -> (wgpu::CommandBuffer, RenderTimings) {
        self.render_splats_encode_inner(view, resources, camera, viewport, Some(cull), sort_dirty)
    }

    #[vor::profile]
    fn render_splats_encode_inner(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
        precomputed_cull: Option<&CullResult>,
        sort_dirty: bool,
    ) -> (wgpu::CommandBuffer, RenderTimings) {
        use web_time::Instant;
        let positions: &[Vec3] = &resources.positions;
        let (width, height) = viewport;

        // GPU-cull path: skip the entire CPU filter + upload. The compute
        // shader reads positions/cull_proxy from GPU buffers, writes
        // (keys, values) into the sorter's input buffers, and bumps the
        // indirect-draw instance count. CPU never learns the visible count.
        let use_gpu_cull = self.gpu_cull.is_some() && resources.gpu_cull_stuff.is_some();
        // Importance-prefix LOD cap (disabled = full count → byte-identical).
        let eff_count = prefix_lod::effective_count(
            &resources.prefix_lod,
            resources.count,
            &resources.robust_bbox,
            camera,
            viewport,
        );
        #[cfg(not(target_arch = "wasm32"))]
        let use_lod = self.lod.is_some() && resources.lod_stuff.is_some();
        #[cfg(not(target_arch = "wasm32"))]
        let use_tile_raster = self.tile_raster.is_some() && resources.tile_raster_stuff.is_some();

        let view_m = camera.view;
        // Importance-cull floor at a 720p reference, scaled by viewport height so
        // culling is resolution-independent (mirrors gpu_cull.wgsl / splats.wgsl).
        const GPU_IMPORTANCE_CULL: f32 = 2.0;
        const IMPORTANCE_CULL_REF_HEIGHT: f32 = 720.0;
        const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167; // 3 * sqrt(0.3)
        let importance_cull =
            GPU_IMPORTANCE_CULL * (viewport.1 as f32 / IMPORTANCE_CULL_REF_HEIGHT);
        let proj00 = camera.proj.x_axis.x;
        let proj11 = camera.proj.y_axis.y;
        let frustum = (proj00, proj11);
        let focal_x = (viewport.0 as f32) * 0.5 * proj00;
        let cull_proxy = &resources.cpu_cull_proxy;
        let (depth_min, depth_inv_range) = resources.depth_key_range(view_m);
        let sort_start = Instant::now();
        let use_gpu_sort = self.gpu_sorter.is_some() && resources.gpu_sort_stuff.is_some();
        let cull_u64 = |(i, p): (usize, &glam::Vec3)| -> Option<u64> {
            cull_pack_opt(
                (view_m * p.extend(1.0)).truncate(),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                importance_cull,
                frustum,
                depth_min,
                depth_inv_range,
                i as u32,
            )
        };
        let cull_split = |(i, p): (usize, &glam::Vec3)| -> Option<(u32, u32)> {
            cull_split_opt(
                (view_m * p.extend(1.0)).truncate(),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                importance_cull,
                frustum,
                depth_min,
                depth_inv_range,
                i as u32,
            )
        };
        let (sort_idx, gpu_keys_values, visible) = if let Some(cull) = precomputed_cull {
            (Vec::<u32>::new(), None, cull.sort_idx.len())
        } else if use_gpu_cull {
            // CPU stays idle; cull dispatch will write keys+values directly.
            (Vec::<u32>::new(), None, 0usize)
        } else if use_gpu_sort {
            // Filter only — leave the sort to the GPU. Two parallel Vec<u32>s.
            // Rayon falls back to sequential when no thread pool exists (the
            // default on wasm32 unless gaussamer-web initialized the pool), so
            // the same code path serves both platforms.
            use rayon::prelude::*;
            let (keys, values): (Vec<u32>, Vec<u32>) = if positions.len() < 100_000 {
                positions.iter().enumerate().filter_map(cull_split).unzip()
            } else {
                positions
                    .par_iter()
                    .enumerate()
                    .filter_map(cull_split)
                    .unzip()
            };
            let v = keys.len();
            (Vec::<u32>::new(), Some((keys, values)), v)
        } else {
            // CPU pdqsort path (historical). Same single-source treatment as
            // the GPU-sort branch above; rayon parallelism only kicks in
            // when the pool is initialized.
            use rayon::prelude::*;
            let (idx, v) = if positions.len() < 100_000 {
                let mut pairs: Vec<u64> =
                    positions.iter().enumerate().filter_map(cull_u64).collect();
                pairs.sort_unstable();
                let v = pairs.len();
                let sort_idx: Vec<u32> = pairs.iter().map(|p| *p as u32).collect();
                (sort_idx, v)
            } else {
                let mut pairs: Vec<u64> = positions
                    .par_iter()
                    .enumerate()
                    .filter_map(cull_u64)
                    .collect();
                let v = pairs.len();
                if v < 100_000 {
                    pairs.sort_unstable();
                } else {
                    pairs.par_sort_unstable();
                }
                let sort_idx: Vec<u32> = if v < 200_000 {
                    pairs.iter().map(|p| *p as u32).collect()
                } else {
                    pairs.par_iter().map(|p| *p as u32).collect()
                };
                (sort_idx, v)
            };
            (idx, None, v)
        };
        let sort_elapsed = sort_start.elapsed();

        let encode_start = Instant::now();
        let camera_ubo = SplatsCameraUbo::new(
            camera,
            [width as f32, height as f32],
            resources.sh_degree,
            resources.sh_rot_inv,
            resources.foveated_strength,
            depth_min,
            depth_inv_range,
        );
        self.queue
            .write_buffer(&resources.ubo, 0, bytemuck::bytes_of(&camera_ubo));
        if let Some((keys, values)) = gpu_keys_values.as_ref() {
            // Upload unsorted (keys, values) into the sorter's input buffers.
            // gaussamer_gpu_sort writes the uniforms itself inside record_sort
            // (num_keys + num_blocks from the `visible` count passed below).
            let sort_stuff = resources.gpu_sort_stuff.as_ref().unwrap();
            self.queue
                .write_buffer(&sort_stuff.keys_a, 0, bytemuck::cast_slice(keys));
            self.queue
                .write_buffer(&sort_stuff.values_a, 0, bytemuck::cast_slice(values));
        } else if let Some(cull) = precomputed_cull {
            if sort_dirty {
                self.queue.write_buffer(
                    resources.sort_buf.as_ref().unwrap(),
                    0,
                    bytemuck::cast_slice(&cull.sort_idx),
                );
            }
        } else if let Some(sort_buf) = resources.sort_buf.as_ref() {
            // GPU-cull path has no `sort_buf` (draws from `values_a`) and
            // leaves `sort_idx` empty, so this only fires on the CPU path.
            self.queue
                .write_buffer(sort_buf, 0, bytemuck::cast_slice(&sort_idx));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // GPU pass-timestamp telemetry: only the plain GPU-cull path writes all
        // six slots (cull pass + sort + splats render pass). LOD / tile-raster
        // take different pass structures, so they're left uninstrumented.
        // `before_encode` advances the one-frame-late readback and reports
        // whether this frame's passes should carry timestamp writes.
        #[cfg(not(target_arch = "wasm32"))]
        let ts = if use_gpu_cull && !use_lod && !use_tile_raster {
            self.gpu_timing.as_ref()
        } else {
            None
        };
        #[cfg(not(target_arch = "wasm32"))]
        let measure = ts.is_some_and(gpu_timing::GpuTiming::before_encode);
        #[cfg(not(target_arch = "wasm32"))]
        if use_lod {
            // LOD cull: one workgroup per cluster, K threads each. Emits
            // either one summary entry or up to K member entries, then runs
            // the same finalize + indirect sort as the gpu_cull path.
            let lod = self.lod.as_ref().unwrap();
            let lod_stuff = resources.lod_stuff.as_ref().unwrap();
            let cull_stuff = resources.gpu_cull_stuff.as_ref().unwrap();
            let sort_stuff = resources.gpu_sort_stuff.as_ref().unwrap();
            let sorter = self.gpu_sorter.as_ref().unwrap();
            let capacity = cull_stuff.capacity;
            const BLOCK_SIZE: u32 = 256;
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu_cull_lod"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, &lod_stuff.cull_bind_group, &[]);
                cp.set_pipeline(&lod.init_pipeline);
                cp.dispatch_workgroups(capacity.div_ceil(BLOCK_SIZE), 1, 1);
                cp.set_pipeline(&lod.cull_pipeline);
                // Cluster count can exceed wgpu's 65535 per-dim dispatch
                // cap on big scenes (garden ≈ 180k clusters). Split into a
                // 2D dispatch; the shader reconstructs `c = wg.y * 65535 +
                // wg.x` (see `cull_lod`).
                let cdim = lod_stuff.num_clusters;
                if cdim <= 65535 {
                    cp.dispatch_workgroups(cdim, 1, 1);
                } else {
                    let x = 65535;
                    let y = cdim.div_ceil(x);
                    cp.dispatch_workgroups(x, y, 1);
                }
                cp.set_pipeline(&lod.finalize_pipeline);
                cp.dispatch_workgroups(1, 1, 1);
            }
            sorter.record_sort_indirect(
                &mut encoder,
                sort_stuff,
                &lod_stuff.sort_dispatch_args_buf,
                0,
                None,
            );
            // No copy to resources.sort_buf: the LOD splats pipeline binds
            // sort_stuff.values_a at binding 2 directly. Saves a per-frame
            // copy that the gpu_cull path can't avoid (its VS reads through
            // the existing sort_buf binding).
        }

        // GPU cull+sort. Runs on native and wasm alike (the sorter has no
        // inter-workgroup lookback, so it's WebGPU-baseline-safe). LOD, above,
        // takes the same cull+sort tail with its own dispatch, so exclude it.
        //   Init: zero indirect_args + fill keys_a with 0xFFFFFFFF sentinels.
        //   Cull: per-splat depth-test → atomic-allocated write into keys/values.
        //   Finalize: read the visible count and prime the sort's uniforms +
        //             indirect-dispatch args so the sort only processes the
        //             visible prefix instead of the full capacity.
        //   Sort: indirect dispatch over the visible range.
        #[cfg(not(target_arch = "wasm32"))]
        let run_gpu_cull = use_gpu_cull && !use_lod;
        #[cfg(target_arch = "wasm32")]
        let run_gpu_cull = use_gpu_cull;
        if run_gpu_cull {
            let cull = match resources.layout {
                SplatLayout::Compact => &self.compact_pipelines().cull,
                SplatLayout::Full => self.gpu_cull.as_ref().unwrap(),
            };
            let stuff = resources.gpu_cull_stuff.as_ref().unwrap();
            let sort_stuff = resources.gpu_sort_stuff.as_ref().unwrap();
            let sorter = self.gpu_sorter.as_ref().unwrap();
            let capacity = stuff.capacity;
            const BLOCK_SIZE: u32 = 256;
            {
                // Pass-timestamp telemetry is native-only.
                #[cfg(not(target_arch = "wasm32"))]
                let cull_timestamps = measure.then(|| wgpu::ComputePassTimestampWrites {
                    query_set: ts.unwrap().query_set(),
                    beginning_of_pass_write_index: Some(gpu_timing::CULL_BEGIN),
                    end_of_pass_write_index: Some(gpu_timing::CULL_END),
                });
                #[cfg(target_arch = "wasm32")]
                let cull_timestamps: Option<wgpu::ComputePassTimestampWrites> = None;
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu_cull"),
                    timestamp_writes: cull_timestamps,
                });
                cp.set_bind_group(0, &stuff.bind_group, &[]);
                cp.set_pipeline(&cull.init_pipeline);
                cp.dispatch_workgroups(capacity.div_ceil(BLOCK_SIZE), 1, 1);
                #[cfg(not(target_arch = "wasm32"))]
                if let (Some(occlusion), Some(occlusion_stuff)) =
                    (self.occlusion.as_ref(), resources.occlusion_stuff.as_ref())
                {
                    drop(cp);
                    occlusion.record(
                        &self.device,
                        &mut encoder,
                        occlusion_stuff,
                        cull,
                        eff_count,
                        viewport,
                    );
                    cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gpu_cull.finalize"),
                        timestamp_writes: None,
                    });
                    cp.set_bind_group(0, &stuff.bind_group, &[]);
                } else {
                    cp.set_pipeline(&cull.cull_pipeline);
                    cp.dispatch_workgroups(eff_count.div_ceil(BLOCK_SIZE), 1, 1);
                }
                #[cfg(target_arch = "wasm32")]
                {
                    cp.set_pipeline(&cull.cull_pipeline);
                    cp.dispatch_workgroups(eff_count.div_ceil(BLOCK_SIZE), 1, 1);
                }
                cp.set_pipeline(&cull.finalize_pipeline);
                cp.dispatch_workgroups(1, 1, 1);
            }
            // Indirect sort: histogram + scatter dispatch_x = num_blocks
            // written by finalize. Sentinels in unused slots beyond visible
            // would otherwise inflate the sort by ~30× on garden.
            #[cfg(not(target_arch = "wasm32"))]
            let sort_ts = measure.then(|| gaussamer_gpu_sort::SortTimestamps {
                query_set: ts.unwrap().query_set(),
                begin_index: gpu_timing::SORT_BEGIN,
                end_index: gpu_timing::SORT_END,
            });
            #[cfg(target_arch = "wasm32")]
            let sort_ts: Option<gaussamer_gpu_sort::SortTimestamps> = None;
            sorter.record_sort_indirect(
                &mut encoder,
                sort_stuff,
                &stuff.sort_dispatch_args_buf,
                0,
                sort_ts,
            );
            // No copy: the draw binds `sort_stuff.values_a` (where the sort
            // leaves its output) at binding 2 directly. `instance_count`
            // (read by draw_indirect) bounds what the VS iterates; slots
            // beyond it hold garbage but are never read.
        }

        // CPU-cull + GPU-sort copy path (native only; the wasm fallback uses
        // the CPU pdqsort, so `gpu_sort_stuff` is `None` there).
        #[cfg(not(target_arch = "wasm32"))]
        if !use_lod
            && !use_gpu_cull
            && let (Some(sorter), Some(sort_stuff)) =
                (self.gpu_sorter.as_ref(), resources.gpu_sort_stuff.as_ref())
            && visible > 0
        {
            // After the sort the payload (= sorted splat indices) lives in
            // the sorter's "A-side" values buffer. Copy that into the VS's
            // existing sort_buf binding to avoid per-frame bind-group churn.
            sorter.record_sort(&mut encoder, &self.queue, sort_stuff, visible as u32);
            encoder.copy_buffer_to_buffer(
                &sort_stuff.values_a,
                0,
                resources.sort_buf.as_ref().unwrap(),
                0,
                (visible as u64) * 4,
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        if use_tile_raster {
            // Tile-raster path replaces the splats render pass with a
            // compute pipeline + a blit pass that copies the storage
            // texture onto the swapchain.
            let tr = self.tile_raster.as_ref().unwrap();
            let stuff_cell = resources.tile_raster_stuff.as_ref().unwrap();
            // Resize the storage texture if the viewport changed since the
            // last frame on this scene. We keep the bind groups alongside
            // the texture so they stay in sync.
            {
                let needs_resize = {
                    let stuff = stuff_cell.borrow();
                    stuff.render_target_size != (width, height)
                };
                if needs_resize {
                    let mut stuff = stuff_cell.borrow_mut();
                    rebuild_tile_render_target(
                        &self.device,
                        tr,
                        &mut stuff,
                        &resources.ubo,
                        &resources.gbuf,
                        &resources.pos_buf,
                        &resources.sh_rest_buf,
                        resources.gpu_sort_stuff.as_ref().unwrap(),
                        resources.gpu_cull_stuff.as_ref().unwrap(),
                        width,
                        height,
                    );
                }
            }
            let stuff = stuff_cell.borrow();
            const TILE_BLOCK: u32 = 256;
            // Split big linear workgroup counts into (x, y) so we stay under
            // the 65535 per-dim limit. Threads compute `idx = wg.y*65535 +
            // wg.x` inside the shader.
            let dispatch_1d = |n: u32| -> (u32, u32, u32) {
                if n <= 65535 {
                    (n, 1, 1)
                } else {
                    let x = 65535;
                    let y = n.div_ceil(x);
                    (x, y, 1)
                }
            };
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tile_raster"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, &stuff.bind_group, &[]);
                cp.set_pipeline(&tr.init_pipeline);
                let (ix, iy, iz) = dispatch_1d(stuff.init_workgroups);
                cp.dispatch_workgroups(ix, iy, iz);
                cp.set_pipeline(&tr.tile_assign_pipeline);
                let (ax, ay, az) = dispatch_1d(stuff.tile_assign_workgroups);
                cp.dispatch_workgroups(ax, ay, az);
                cp.set_pipeline(&tr.tile_assign_finalize_pipeline);
                cp.dispatch_workgroups(1, 1, 1);
            }
            // Sort the tile entries by (tile_id, depth).
            self.gpu_sorter.as_ref().unwrap().record_sort_indirect(
                &mut encoder,
                &stuff.tile_sort_stuff,
                &stuff.sort_dispatch_args_buf,
                0,
                None,
            );
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tile_raster.range_render"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, &stuff.bind_group, &[]);
                cp.set_pipeline(&tr.range_extract_pipeline);
                let entries_workgroups = stuff.entries_capacity.div_ceil(TILE_BLOCK);
                let (rx, ry, rz) = dispatch_1d(entries_workgroups);
                cp.dispatch_workgroups(rx, ry, rz);
                cp.set_pipeline(&tr.tile_render_pipeline);
                cp.dispatch_workgroups(stuff.tiles.0, stuff.tiles.1, 1);
            }
            // Blit the storage texture onto the swapchain.
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tile_raster.blit"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(BG),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&tr.blit_pipeline);
                pass.set_bind_group(0, &stuff.blit_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        } else {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: measure.then(|| wgpu::RenderPassTimestampWrites {
                    query_set: ts.unwrap().query_set(),
                    beginning_of_pass_write_index: Some(gpu_timing::RENDER_BEGIN),
                    end_of_pass_write_index: Some(gpu_timing::RENDER_END),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if use_lod {
                let lod = self.lod.as_ref().unwrap();
                let lod_stuff = resources.lod_stuff.as_ref().unwrap();
                pass.set_pipeline(&lod.splats_pipeline);
                pass.set_bind_group(0, &lod_stuff.splats_bind_group, &[]);
                pass.draw_indirect(&lod_stuff.indirect_args_buf, 0);
            } else {
                pass.set_pipeline(self.splats_pipeline(resources.layout));
                pass.set_bind_group(0, &resources.bind_group, &[]);
                if use_gpu_cull {
                    let stuff = resources.gpu_cull_stuff.as_ref().unwrap();
                    pass.draw_indirect(&stuff.indirect_args_buf, 0);
                } else {
                    pass.draw(0..4, 0..visible as u32);
                }
            }
        }
        // Resolve the query set once all six timestamps have been written. The
        // caller submits `encoder`; the result is read back next measured frame.
        #[cfg(not(target_arch = "wasm32"))]
        if measure {
            ts.unwrap().record_resolve(&mut encoder);
        }
        #[cfg(target_arch = "wasm32")]
        if use_gpu_cull {
            // GPU-cull path: one indirect draw over the visible instances the
            // cull compacted + sorted into `values_a`. The per-vertex splat VS
            // (splats.wgsl) projects inline — on desktop-class GPUs this beats
            // the compute pre-pass, which materializes a 64 B/instance buffer
            // the fallback path uses for weaker per-vertex throughput.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(self.splats_pipeline(resources.layout));
            pass.set_bind_group(0, &resources.bind_group, &[]);
            let stuff = resources.gpu_cull_stuff.as_ref().unwrap();
            pass.draw_indirect(&stuff.indirect_args_buf, 0);
        } else if visible > 0 {
            // CPU-fallback path: compute pre-pass projects each visible instance
            // once, then the thin VS reads the pre-pass buffer.
            let prepass = resources.wasm_prepass.as_ref().unwrap();
            let slot = (prepass.frame.get() & 1) as usize;
            prepass.frame.set(prepass.frame.get().wrapping_add(1));
            self.queue.write_buffer(
                &prepass.params_buf,
                0,
                bytemuck::bytes_of(&PrepassParams {
                    visible: visible as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
            );
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("prepass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.prepass_compute_pipeline);
                cp.set_bind_group(0, &prepass.compute_bgs[slot], &[]);
                cp.dispatch_workgroups((visible as u32).div_ceil(256), 1, 1);
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats_prepass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.prepass_render_pipeline);
            pass.set_bind_group(0, &prepass.render_bgs[slot], &[]);
            pass.draw(0..6, 0..visible as u32);
        } else {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let encode_elapsed = encode_start.elapsed();
        let reported_visible = if use_gpu_cull {
            eff_count
        } else {
            visible as u32
        };
        let sort_ns = sort_elapsed.as_nanos() as u64;
        let encode_ns = encode_elapsed.as_nanos() as u64;
        (
            encoder.finish(),
            RenderTimings {
                encode_ns,
                sort_ns,
                submit_ns: 0,
                total_ns: sort_ns + encode_ns,
                visible_count: reported_visible,
            },
        )
    }

    /// `true` if the device supports VS atomic counters (and thus
    /// [`Self::profile_one_frame`] will return real numbers instead of zeros).
    /// False on devices/browsers without the `VERTEX_WRITABLE_STORAGE` feature.
    pub const fn profile_supported(&self) -> bool {
        self.profile.is_some()
    }

    /// Run a single profile frame: same render path as `render_splats_to_view`
    /// except the VS atomically counts each cull/LOD branch. Returns the
    /// counter snapshot for diagnostic output, or zeroed counters if the
    /// device lacks `VERTEX_WRITABLE_STORAGE`. Slower than a normal frame
    /// (atomic adds, readback) — intended for one-shot diagnostics, not the
    /// timed loop.
    pub fn profile_one_frame(
        &self,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
    ) -> ProfileCounters {
        let Some(profile) = self.profile.as_ref() else {
            return ProfileCounters {
                vs_dispatches: 0,
                cull_behind_camera: 0,
                cull_coarse_ndc: 0,
                cull_opacity: 0,
                cull_degenerate_cov: 0,
                cull_importance: 0,
                cull_aabb_off_screen: 0,
                drawn: 0,
                bucket_sh0: 0,
                bucket_sh1: 0,
                bucket_sh2: 0,
                bucket_sh3: 0,
                drawn_far: 0,
            };
        };
        let (width, height) = viewport;
        let view_m = camera.view;
        let proj00 = camera.proj.x_axis.x;
        let proj11 = camera.proj.y_axis.y;
        let frustum = (proj00, proj11);
        let focal_x = (viewport.0 as f32) * 0.5 * proj00;
        const GPU_IMPORTANCE_CULL: f32 = 2.0;
        const IMPORTANCE_CULL_REF_HEIGHT: f32 = 720.0;
        const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167;
        let importance_cull =
            GPU_IMPORTANCE_CULL * (viewport.1 as f32 / IMPORTANCE_CULL_REF_HEIGHT);
        let cull_proxy = &resources.cpu_cull_proxy;
        let (depth_min, depth_inv_range) = resources.depth_key_range(view_m);
        let cull = |(i, p): (usize, &Vec3)| -> Option<u64> {
            cull_pack_opt(
                (view_m * p.extend(1.0)).truncate(),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                importance_cull,
                frustum,
                depth_min,
                depth_inv_range,
                i as u32,
            )
        };
        let sort_idx: Vec<u32> = {
            use rayon::prelude::*;
            let mut pairs: Vec<u64> = resources
                .positions
                .par_iter()
                .enumerate()
                .filter_map(cull)
                .collect();
            pairs.par_sort_unstable();
            pairs.par_iter().map(|p| *p as u32).collect()
        };
        let visible = sort_idx.len();
        let camera_ubo = SplatsCameraUbo::new(
            camera,
            [width as f32, height as f32],
            resources.sh_degree,
            resources.sh_rot_inv,
            resources.foveated_strength,
            depth_min,
            depth_inv_range,
        );
        self.queue
            .write_buffer(&resources.ubo, 0, bytemuck::bytes_of(&camera_ubo));
        // The GPU-cull path has no `sort_buf`; this diagnostic frame does its
        // own CPU cull + sort, so upload into (and bind) `values_a` instead —
        // no sort runs here to overwrite it.
        let profile_sort_target: &wgpu::Buffer = match resources.sort_buf.as_ref() {
            Some(b) => b,
            None => &resources.gpu_sort_stuff.as_ref().unwrap().values_a,
        };
        self.queue
            .write_buffer(profile_sort_target, 0, bytemuck::cast_slice(&sort_idx));

        let counters_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile.counters"),
            size: 16 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zero = [0u32; 16];
        self.queue
            .write_buffer(&counters_buf, 0, bytemuck::cast_slice(&zero));
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile.readback"),
            size: 16 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let texture = self.make_output_texture(width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats_profile.bind_group"),
            layout: &profile.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resources.ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: resources.gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: profile_sort_target.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: resources.sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: resources.pos_buf.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats_profile"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&profile.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..6, 0..visible as u32);
        }
        encoder.copy_buffer_to_buffer(&counters_buf, 0, &readback_buf, 0, 16 * 4);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let raw: &[u32] = bytemuck::cast_slice(&data);
        let c = ProfileCounters {
            vs_dispatches: raw[0],
            cull_behind_camera: raw[1],
            cull_coarse_ndc: raw[2],
            cull_opacity: raw[3],
            cull_degenerate_cov: raw[4],
            cull_importance: raw[5],
            cull_aabb_off_screen: raw[6],
            drawn: raw[7],
            bucket_sh0: raw[8],
            bucket_sh1: raw[9],
            bucket_sh2: raw[10],
            bucket_sh3: raw[11],
            drawn_far: raw[12],
        };
        drop(data);
        readback_buf.unmap();
        c
    }

    pub fn render_splats(
        &self,
        gaussians: &Gaussians,
        sh_rot_inv: Mat4,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let mut resources = self.build_splats_resources(gaussians);
        resources.set_sh_rot_inv(sh_rot_inv);
        let texture = self.make_output_texture(width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_splats_to_view(&view, &resources, camera, (width, height));
        self.read_back_texture(width, height, &texture)
    }

    pub fn render_clear(&self, width: u32, height: u32, color: Color) -> Vec<u8> {
        let texture = self.make_output_texture(width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.read_back_texture(width, height, &texture)
    }

    pub fn render_centers(
        &self,
        gaussians: &Gaussians,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let texture = self.make_output_texture(width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let positions: &[u8] = bytemuck::cast_slice(&gaussians.positions);
        let vbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("centers.vbuf"),
                contents: positions,
                usage: wgpu::BufferUsages::VERTEX,
            });
        let uniform = CameraUniform::from(camera);
        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("centers.ubuf"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("centers.bind_group"),
            layout: &self.centers_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            }],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("centers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BG),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.centers_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..gaussians.count() as u32, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.read_back_texture(width, height, &texture)
    }

    pub fn make_output_texture(&self, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("output"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    pub fn read_back_texture(&self, width: u32, height: u32, texture: &wgpu::Texture) -> Vec<u8> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let row_unpadded = width as usize * 4;
        let row_padded = row_unpadded.next_multiple_of(256);
        let buffer_size = (row_padded * height as usize) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_padded as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range().unwrap();
        let mut out = Vec::with_capacity(row_unpadded * height as usize);
        for row in 0..height as usize {
            let start = row * row_padded;
            out.extend_from_slice(&data[start..start + row_unpadded]);
        }
        drop(data);
        buffer.unmap();
        out
    }
}

/// `true` when GPU pass-timestamp telemetry is requested (`GSPLAT_TS=1`).
///
/// External device-creation paths (e.g. the viewer) call this to decide
/// whether to request `TIMESTAMP_QUERY` on the device.
#[cfg(not(target_arch = "wasm32"))]
pub fn gpu_timestamps_requested() -> bool {
    gpu_timing::requested()
}

pub fn create_default_device(
    compatible_surface: Option<&wgpu::Surface<'_>>,
) -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        flags: wgpu::InstanceFlags::empty(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    let want = {
        let mut want = wgpu::Features::VERTEX_WRITABLE_STORAGE;
        if gpu_timing::requested() {
            want |= wgpu::Features::TIMESTAMP_QUERY;
        }
        want
    };
    #[cfg(target_arch = "wasm32")]
    let want = wgpu::Features::VERTEX_WRITABLE_STORAGE;
    let features = adapter.features() & want;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: features,
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::default(),
    }))
    .unwrap()
}

const BG: Color = Color {
    r: 0.02,
    g: 0.02,
    b: 0.04,
    a: 1.0,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

impl From<&Camera> for CameraUniform {
    fn from(camera: &Camera) -> Self {
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
        }
    }
}

/// Positions-inlined variant (36 B). Used only for LOD cluster summaries,
/// which are few enough that embedding the position beats maintaining a
/// parallel summary-positions buffer. `pos` stays full f32 (quality-critical
/// and large scenes span a wide extent); scalar floats keep the WGSL struct
/// 4-byte-aligned so its 36 B stride matches this layout.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GaussianGpuFull {
    pos: [f32; 3],
    rot_wx: u32,
    rot_yz: u32,
    scale_xy: u32,
    scale_z_op: u32,
    sh_dc_rg: u32,
    sh_dc_b: u32,
}

#[cfg(target_arch = "wasm32")]
fn build_blit_pipeline(
    device: &wgpu::Device,
    output_format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::Sampler) {
    let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/blit.wgsl"));
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("blit.layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("blit.pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("blit"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: output_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("blit.sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (layout, pipeline, sampler)
}

#[cfg(target_arch = "wasm32")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrepassParams {
    visible: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[cfg(target_arch = "wasm32")]
fn build_prepass_pipelines(
    device: &wgpu::Device,
    output_format: wgpu::TextureFormat,
) -> (
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
    wgpu::BindGroupLayout,
    wgpu::RenderPipeline,
) {
    let storage_ro = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let uniform = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("prepass.compute.bgl"),
        entries: &[
            uniform(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_ro(5),
            storage_ro(6),
        ],
    });
    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("prepass.compute"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("prepass.compute.pl"),
                bind_group_layouts: &[Some(&compute_layout)],
                immediate_size: 0,
            }),
        ),
        module: &device.create_shader_module(wgpu::include_wgsl!("shaders/prepass.wgsl")),
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("prepass.render.bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let render_shader =
        device.create_shader_module(wgpu::include_wgsl!("shaders/splats_prepass.wgsl"));
    let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splats_prepass"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("prepass.render.pl"),
                bind_group_layouts: &[Some(&render_layout)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &render_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &render_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: output_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    });
    (
        compute_layout,
        compute_pipeline,
        render_layout,
        render_pipeline,
    )
}

#[cfg(target_arch = "wasm32")]
#[expect(clippy::too_many_arguments)]
fn build_prepass_bind_groups(
    device: &wgpu::Device,
    compute_layout: &wgpu::BindGroupLayout,
    render_layout: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    gbuf: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    sort_buf: &wgpu::Buffer,
    sh_rest_buf: &wgpu::Buffer,
    prepass_bufs: &[wgpu::Buffer; 2],
    params_buf: &wgpu::Buffer,
) -> ([wgpu::BindGroup; 2], [wgpu::BindGroup; 2]) {
    let mk = |i: usize| {
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prepass.compute.bg"),
            layout: compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sort_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: prepass_bufs[i].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: pos_buf.as_entire_binding(),
                },
            ],
        });
        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prepass.render.bg"),
            layout: render_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: prepass_bufs[i].as_entire_binding(),
            }],
        });
        (compute_bg, render_bg)
    };
    let (c0, r0) = mk(0);
    let (c1, r1) = mk(1);
    ([c0, c1], [r0, r1])
}

fn build_profile_pipeline(
    device: &wgpu::Device,
    output_format: wgpu::TextureFormat,
) -> ProfilePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/splats_profile.wgsl"));
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("splats_profile.bind_group_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("splats_profile.pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splats_profile"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: output_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    });
    ProfilePipeline { layout, pipeline }
}

fn build_splats_pipeline(
    device: &wgpu::Device,
    splats_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    layout: SplatLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("splats"),
        source: wgpu::ShaderSource::Wgsl(layout.splats_shader().into()),
    });
    let splats_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("splats.pipeline_layout"),
        bind_group_layouts: &[Some(splats_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splats"),
        layout: Some(&splats_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    })
}

fn build_gpu_cull(device: &wgpu::Device, exact_reject: bool, splat_layout: SplatLayout) -> GpuCull {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpu_cull"),
        source: wgpu::ShaderSource::Wgsl(splat_layout.cull_shader().into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpu_cull.bind_group_layout"),
        entries: &[
            // 0: camera UBO
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 1: positions (read)
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 2: cull_proxy (read)
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 3: keys (write)
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 4: values (write)
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 5: indirect args (atomic-write)
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 6: params UBO (num_splats, capacity)
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 7: sort uniforms (finalize-write; sort shader read-only-storage)
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 8: sort indirect-dispatch args (finalize-write)
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 9: gaussians (read)
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gpu_cull.pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let mk = |entry: &'static str, constants: &[(&str, f64)]| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        })
    };
    GpuCull {
        init_pipeline: mk("init", &[]),
        cull_pipeline: mk(
            "cull",
            &[("EXACT_REJECT", f64::from(u8::from(exact_reject)))],
        ),
        finalize_pipeline: mk("finalize", &[]),
        layout,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_gpu_cull_stuff(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cull: &GpuCull,
    ubo: &wgpu::Buffer,
    gbuf: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    cpu_cull_proxy: Option<&[[f32; 2]]>,
    num_splats: u32,
    sort_stuff: &gaussamer_gpu_sort::SortBuffers,
) -> GpuCullStuff {
    let capacity = sort_stuff.capacity();
    // Sized to the sort capacity (≥ the full scene count) and COPY_DST so the
    // progressive `append_tier` can write appended tiers' proxies into the tail.
    let cull_proxy_buf = cpu_cull_proxy.map(|cull_proxy| {
        let buffer = create_buffer(
            device,
            "gpu_cull.cull_proxy",
            capacity as usize * std::mem::size_of::<[f32; 2]>(),
            wgpu::BufferUsages::STORAGE,
        );
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(cull_proxy));
        buffer
    });
    // 4 × u32: vertex_count, instance_count, first_vertex, first_instance.
    // INDIRECT for `draw_indirect`, STORAGE for the cull shader's atomic
    // writes, COPY_DST not needed (init dispatch writes the whole struct).
    let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_cull.indirect_args"),
        size: 16,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    // 3 × u32: workgroups_x, workgroups_y, workgroups_z for the radix
    // sort's histogram + scatter dispatches. `finalize` writes it; the sort
    // consumes it via `record_sort_indirect`.
    let sort_dispatch_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_cull.sort_dispatch_args"),
        size: 12,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let params = GpuCullParams {
        num_splats,
        capacity,
        _pad0: 0,
        _pad1: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gpu_cull.params"),
        contents: bytemuck::bytes_of(&params),
        // COPY_DST so `append_tier` can bump `num_splats` on progressive loads.
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = gpu_cull_bind_group(
        device,
        cull,
        [
            ubo,
            pos_buf,
            // The compact cull shader leaves this binding unused.
            cull_proxy_buf.as_ref().unwrap_or(pos_buf),
            &sort_stuff.keys_a,
            &sort_stuff.values_a,
            &indirect_args_buf,
            &params_buf,
            sort_stuff.uniforms_buffer(),
            &sort_dispatch_args_buf,
            gbuf,
        ],
    );
    GpuCullStuff {
        cull_proxy_buf,
        indirect_args_buf,
        sort_dispatch_args_buf,
        params_buf,
        bind_group,
        capacity,
    }
}

/// `buffers` are in binding order.
fn gpu_cull_bind_group(
    device: &wgpu::Device,
    cull: &GpuCull,
    buffers: [&wgpu::Buffer; 10],
) -> wgpu::BindGroup {
    let entries = (0..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpu_cull.bind_group"),
        layout: &cull.layout,
        entries: &entries,
    })
}

/// Whether the GPU cull+sort path's storage bindings fit the device limits.
///
/// The path binds `gbuf`, `sh_rest`, `positions`, `cull_proxy` and the sort's
/// keys/values buffers as storage. On wasm/WebGPU a binding over
/// `max_storage_buffer_binding_size` would fail bind-group creation, so the
/// caller falls back to the CPU path with a warning. Always `true` on native
/// (desktop adapters expose the full-buffer limit).
// The native body is trivially const-eligible; the wasm body isn't. `allow`
// (not `expect`) so the wasm build doesn't see an unfulfilled expectation.
#[allow(clippy::missing_const_for_fn)]
fn gpu_cull_fits_limits(device: &wgpu::Device, count: u32, sh_rest_words: usize) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (device, count, sh_rest_words);
        true
    }
    #[cfg(target_arch = "wasm32")]
    {
        let limits = device.limits();
        let limit = limits.max_storage_buffer_binding_size;
        let n = count as u64;
        let cap = (count.div_ceil(gaussamer_gpu_sort::BLOCK_KEYS).max(1)
            * gaussamer_gpu_sort::BLOCK_KEYS) as u64;
        let largest = (n * std::mem::size_of::<GaussianGpu>() as u64)
            .max(n * sh_rest_words as u64 * 4)
            .max(n * 12)
            .max(cap * 4);
        if largest > limit {
            log::warn!(
                "gpu cull+sort path needs a {largest}-byte storage binding but the \
                 device max is {limit}; falling back to the CPU cull path"
            );
            return false;
        }
        // The radix sort's scatter pass needs more workgroup storage than the
        // WebGPU default; the device requests the adapter max, but a weak
        // adapter may still fall short.
        let wg = limits.max_compute_workgroup_storage_size;
        if wg < gaussamer_gpu_sort::SCATTER_WORKGROUP_STORAGE_BYTES {
            log::warn!(
                "gpu sort needs {}-byte compute workgroup storage but the device max \
                 is {wg}; falling back to the CPU cull path",
                gaussamer_gpu_sort::SCATTER_WORKGROUP_STORAGE_BYTES
            );
            return false;
        }
        true
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullParams {
    num_splats: u32,
    capacity: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileRasterParams {
    tiles_x: u32,
    tiles_y: u32,
    entries_capacity: u32,
    _pad: u32,
}

#[cfg(not(target_arch = "wasm32"))]
const TILE_SIZE: u32 = 16;

/// Per-splat tile-entry budget. Realistic dense scenes (garden) average ~3
/// tiles per visible splat; this is the per-scene capacity multiplier
/// applied to `num_splats` when sizing the tile-entry sort buffers. Tune
/// up on overflow.
#[cfg(not(target_arch = "wasm32"))]
const TILE_ENTRY_CAPACITY_MULT: u32 = 8;

#[cfg(not(target_arch = "wasm32"))]
fn build_tile_raster(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> TileRaster {
    let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/tile_raster.wgsl"));
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tile_raster.bind_group_layout"),
        entries: &[
            uniform(0),         // camera
            storage(1, true),   // gaussians
            storage(2, true),   // sh_rest
            storage(3, true),   // sorted_splat_indices (= sort_stuff.values_a)
            storage(4, true),   // cull_indirect (= gpu_cull_stuff.indirect_args_buf as storage)
            storage(5, false),  // tile_entry_keys (tile_sort_stuff.keys_a)
            storage(6, false),  // tile_entry_values (tile_sort_stuff.values_a)
            storage(7, false),  // tile_entry_count (atomic)
            uniform(8),         // params
            storage(9, false),  // tile_sort_uniforms (= tile_sort_stuff.uniforms_buffer())
            storage(10, false), // tile_sort_dispatch_args
            storage(11, false), // tile_ranges
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            storage(13, true), // positions (split-out 12 B/splat)
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tile_raster.pipeline_layout"),
        bind_group_layouts: &[Some(&tile_layout)],
        immediate_size: 0,
    });
    let mk = |entry: &'static str, label: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let init_pipeline = mk("init", "tile_raster.init");
    let tile_assign_pipeline = mk("tile_assign", "tile_raster.tile_assign");
    let tile_assign_finalize_pipeline = mk("tile_assign_finalize", "tile_raster.finalize");
    let range_extract_pipeline = mk("range_extract", "tile_raster.range_extract");
    let tile_render_pipeline = mk("tile_render", "tile_raster.tile_render");

    // Blit pipeline: tiny fullscreen-quad VS + sampled-texture FS.
    let blit_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/blit.wgsl"));
    let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tile_raster.blit.layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
        ],
    });
    let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tile_raster.blit.pipeline_layout"),
        bind_group_layouts: &[Some(&blit_layout)],
        immediate_size: 0,
    });
    let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tile_raster.blit"),
        layout: Some(&blit_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &blit_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &blit_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: output_format,
                // The storage texture already holds pre-multiplied colour.
                // We blend it over the swapchain with src=1, dst=1-src.a
                // to match the existing splats path.
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    });
    let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("tile_raster.blit.sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    TileRaster {
        tile_layout,
        init_pipeline,
        tile_assign_pipeline,
        tile_assign_finalize_pipeline,
        range_extract_pipeline,
        tile_render_pipeline,
        blit_layout,
        blit_pipeline,
        blit_sampler,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn build_tile_raster_stuff(
    device: &wgpu::Device,
    sorter: &gaussamer_gpu_sort::GpuRadixSort,
    tr: &TileRaster,
    ubo: &wgpu::Buffer,
    gbuf: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    sh_rest_buf: &wgpu::Buffer,
    sort_stuff: &gaussamer_gpu_sort::SortBuffers,
    cull_stuff: &GpuCullStuff,
    num_splats: u32,
) -> TileRasterStuff {
    // Tile-entry capacity: 8× num_splats by default with a floor at 500k.
    // Small scenes (luigi, 14k splats) have dense overdraw so need a higher
    // ratio; the floor catches them. Big scenes (garden, 5.8M) ride the
    // 8× multiplier — ~190 MB per sort-buffer side.
    let entries_capacity = num_splats
        .saturating_mul(TILE_ENTRY_CAPACITY_MULT)
        .max(500_000);
    // Tile entries sort by a full 32-bit (tile_id, depth) key → all 4 passes.
    let tile_sort_stuff = sorter.create_buffers(device, entries_capacity, 4);
    let actual_capacity = tile_sort_stuff.capacity();
    let entry_count_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_raster.entry_count"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sort_dispatch_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_raster.sort_dispatch_args"),
        size: 12,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    // tile_ranges + render target are sized by the *initial* viewport; the
    // first frame at a different size calls `rebuild_tile_render_target`.
    let initial_viewport = (1280u32, 720u32);
    let (tiles_x, tiles_y) = (
        initial_viewport.0.div_ceil(TILE_SIZE),
        initial_viewport.1.div_ceil(TILE_SIZE),
    );
    let tile_ranges_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_raster.tile_ranges"),
        size: (tiles_x as u64) * (tiles_y as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let params = TileRasterParams {
        tiles_x,
        tiles_y,
        entries_capacity: actual_capacity,
        _pad: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_raster.params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let render_target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tile_raster.render_target"),
        size: wgpu::Extent3d {
            width: initial_viewport.0,
            height: initial_viewport.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile_raster.bind_group"),
        layout: &tr.tile_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh_rest_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: cull_stuff.indirect_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tile_sort_stuff.keys_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: tile_sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: entry_count_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: tile_sort_stuff.uniforms_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: sort_dispatch_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: tile_ranges_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&render_target_view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: pos_buf.as_entire_binding(),
            },
        ],
    });
    let blit_bind_group = make_blit_bind_group(device, tr, &render_target_view);

    const TILE_BLOCK: u32 = 256;
    // 16M entries / 256 = 64k workgroups, which exceeds the 65535 max
    // dispatch-dim. Stash the *thread count* and split into a 2D grid at
    // dispatch time (workgroups_x = min(65535, n); workgroups_y = ceil(n/x)).
    //
    // init only needs to cover `num_tiles` threads (clear tile_ranges +
    // tile_entry_count). It used to also sentinel the keys buffer
    // (entries_capacity slots) but the indirect sort+range_extract clamp to
    // `tile_entry_count`, so the sentinels are unread.
    let num_tiles_max =
        (initial_viewport.0.div_ceil(TILE_SIZE)) * (initial_viewport.1.div_ceil(TILE_SIZE));
    let init_workgroups = num_tiles_max.div_ceil(TILE_BLOCK);
    let tile_assign_workgroups = num_splats.div_ceil(TILE_BLOCK);

    TileRasterStuff {
        tile_sort_stuff,
        entry_count_buf,
        sort_dispatch_args_buf,
        tile_ranges_buf,
        params_buf,
        init_workgroups,
        tile_assign_workgroups,
        render_target,
        render_target_view,
        render_target_size: initial_viewport,
        tiles: (tiles_x, tiles_y),
        bind_group,
        blit_bind_group,
        entries_capacity: actual_capacity,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn make_blit_bind_group(
    device: &wgpu::Device,
    tr: &TileRaster,
    render_target_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile_raster.blit.bind_group"),
        layout: &tr.blit_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(render_target_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&tr.blit_sampler),
            },
        ],
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn rebuild_tile_render_target(
    device: &wgpu::Device,
    tr: &TileRaster,
    stuff: &mut TileRasterStuff,
    ubo: &wgpu::Buffer,
    gbuf: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    sh_rest_buf: &wgpu::Buffer,
    sort_stuff: &gaussamer_gpu_sort::SortBuffers,
    cull_stuff: &GpuCullStuff,
    width: u32,
    height: u32,
) {
    let render_target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tile_raster.render_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());
    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let tile_ranges_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_raster.tile_ranges"),
        size: (tiles_x as u64) * (tiles_y as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let params = TileRasterParams {
        tiles_x,
        tiles_y,
        entries_capacity: stuff.entries_capacity,
        _pad: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_raster.params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile_raster.bind_group"),
        layout: &tr.tile_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh_rest_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: cull_stuff.indirect_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: stuff.tile_sort_stuff.keys_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: stuff.tile_sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: stuff.entry_count_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: stuff.tile_sort_stuff.uniforms_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: stuff.sort_dispatch_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: tile_ranges_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&render_target_view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: pos_buf.as_entire_binding(),
            },
        ],
    });
    let blit_bind_group = make_blit_bind_group(device, tr, &render_target_view);
    stuff.render_target = render_target;
    stuff.render_target_view = render_target_view;
    stuff.render_target_size = (width, height);
    stuff.tiles = (tiles_x, tiles_y);
    stuff.tile_ranges_buf = tile_ranges_buf;
    stuff.params_buf = params_buf;
    stuff.bind_group = bind_group;
    stuff.blit_bind_group = blit_bind_group;
    // init dispatch is sized to cover num_tiles only.
    const TILE_BLOCK: u32 = 256;
    let num_tiles = tiles_x * tiles_y;
    stuff.init_workgroups = num_tiles.div_ceil(TILE_BLOCK);
}

/// Run the CPU importance cull + depth sort. Returns sorted splat indices
/// ready for direct upload to the GPU sort buffer.
#[allow(clippy::too_many_arguments)]
pub fn cpu_cull_and_sort(
    positions: &[Vec3],
    cull_proxy: &[[f32; 2]],
    view_m: Mat4,
    focal_x: f32,
    importance_cull: f32,
    frustum: (f32, f32),
    depth_min: f32,
    depth_inv_range: f32,
) -> CullResult {
    use rayon::prelude::*;
    const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167;
    let cull_fn = |(i, p): (usize, &Vec3)| -> Option<u64> {
        cull_pack_opt(
            (view_m * p.extend(1.0)).truncate(),
            cull_proxy[i],
            focal_x,
            GPU_RADIUS_FLOOR_PX,
            importance_cull,
            frustum,
            depth_min,
            depth_inv_range,
            i as u32,
        )
    };
    let (sort_idx, _v) = if positions.len() < 100_000 {
        let mut pairs: Vec<u64> = positions.iter().enumerate().filter_map(cull_fn).collect();
        pairs.sort_unstable();
        let v = pairs.len();
        let idx: Vec<u32> = pairs.iter().map(|p| *p as u32).collect();
        (idx, v)
    } else {
        let mut pairs: Vec<u64> = positions
            .par_iter()
            .enumerate()
            .filter_map(cull_fn)
            .collect();
        let v = pairs.len();
        if v < 100_000 {
            pairs.sort_unstable();
        } else {
            pairs.par_sort_unstable();
        }
        let idx: Vec<u32> = if v < 200_000 {
            pairs.iter().map(|p| *p as u32).collect()
        } else {
            pairs.par_iter().map(|p| *p as u32).collect()
        };
        (idx, v)
    };
    CullResult {
        sort_idx: Arc::new(sort_idx),
    }
}

/// Spawn a CPU cull + sort on the rayon thread pool and return immediately.
/// The receiver delivers the [`CullResult`] once the workers finish.
/// Frame N draws with frame N-1's result while the current cull runs in
/// the background.
#[allow(clippy::too_many_arguments)]
pub fn start_async_cull(
    positions: Arc<Vec<Vec3>>,
    cull_proxy: Arc<Vec<[f32; 2]>>,
    view_m: Mat4,
    focal_x: f32,
    importance_cull: f32,
    frustum: (f32, f32),
    depth_min: f32,
    depth_inv_range: f32,
) -> mpsc::Receiver<CullResult> {
    let (tx, rx) = mpsc::sync_channel(1);
    rayon::spawn(move || {
        let result = cpu_cull_and_sort(
            &positions,
            &cull_proxy,
            view_m,
            focal_x,
            importance_cull,
            frustum,
            depth_min,
            depth_inv_range,
        );
        match tx.send(result) {
            Ok(()) => {}
            Err(_e) => log::warn!("async cull receiver dropped"),
        }
    });
    rx
}

/// Radix passes the depth sort runs = low key bytes ordered. Depth keys pack
/// a 16-bit depth into the high half and the splat index into the low half
/// (see [`normalized_depth_key`]), so all 4 passes are needed to order the
/// full 32-bit key. The index in the low bits is a deterministic tie-break for
/// equal-depth splats; ordering only the high bytes would leave those ties to
/// the GPU cull path's per-frame slot race and reintroduce the shimmer.
const DEPTH_SORT_PASSES: u32 = 4;

/// Share of the key space for splats beyond each end of the robust depth range.
///
/// Clamping them to the end keys instead would blend distant scenery in index order.
const DEPTH_KEY_TAIL: f32 = 0.125;

/// Quantize a view-space depth to a 16-bit back-to-front sort key over the
/// per-frame scene depth range, packed into the high 16 bits with the splat
/// index in the low 16 bits: `key = (depth16 << 16) | (idx & 0xFFFF)`.
///
/// `min_view_z` is the far end (most negative view z) of the robust scene
/// bbox and `inv_range = 1 / (near_view_z - min_view_z)`, so the key rises as
/// a splat approaches the camera — matching the ascending order the radix sort
/// produces (far splats drawn first). Concentrating 65536 buckets across the
/// robust range keeps depth resolution where the geometry is; splats beyond
/// the robust range clamp to the ends, where mutual order barely matters.
///
/// The index in the low bits makes the tie order among equal-depth splats
/// deterministic: the radix sort is stable but its input order on the GPU cull
/// path is a per-frame `atomicAdd` race, so without this the blend order of
/// tied splats reshuffles every frame — a static-camera shimmer. Packing the
/// index as a secondary sort key pins that order (see `DEPTH_SORT_PASSES`).
///
/// Byte-identical to the GPU key producers in `gpu_cull.wgsl` /
/// `gpu_cull_lod.wgsl`, which read `min_view_z` / `inv_range` from the camera
/// uniform.
fn normalized_depth_key(view_z: f32, min_view_z: f32, inv_range: f32, idx: u32) -> u32 {
    let t = (view_z - min_view_z) * inv_range;
    let normalized = if t < 0.0 {
        DEPTH_KEY_TAIL / (1.0 - t)
    } else if t > 1.0 {
        1.0 - DEPTH_KEY_TAIL / t
    } else {
        DEPTH_KEY_TAIL + t * (1.0 - 2.0 * DEPTH_KEY_TAIL)
    };
    let depth16 = (normalized * 65535.0) as u32;
    (depth16 << 16) | (idx & 0xFFFF)
}

/// Same as [`cull_pack_opt`] but returns `(depth_key_u32, idx_u32)` instead of
/// a packed `u64`. The GPU radix sort path wants the two arrays split.
/// Division-free importance cull. The original test is:
///   `max(world_radius * focal / (-z) * safety, floor) * opacity >= threshold`
/// Rearranged into two branch tests — no division, no `max`:
///   `floor * opacity >= threshold`  (z-independent fast path for opaque splats)
///   OR  `world_radius * focal * safety * opacity >= threshold * (-z)`
#[allow(clippy::too_many_arguments)]
fn cull_split_opt(
    view_xyz: Vec3,
    cull_proxy: [f32; 2],
    focal_x: f32,
    gpu_radius_floor_px: f32,
    importance_cull: f32,
    frustum: (f32, f32),
    depth_min: f32,
    depth_inv_range: f32,
    idx: u32,
) -> Option<(u32, u32)> {
    let Vec3 {
        x: vx,
        y: vy,
        z: view_z,
    } = view_xyz;
    if view_z >= -0.01 {
        return None;
    }
    let [world_radius_max, opacity] = cull_proxy;
    let neg_vz = -view_z;
    let (proj00, proj11) = frustum;
    if (vx - world_radius_max) * proj00 > neg_vz
        || (vx + world_radius_max) * proj00 < -neg_vz
        || (vy - world_radius_max) * proj11 > neg_vz
        || (vy + world_radius_max) * proj11 < -neg_vz
    {
        return None;
    }
    if gpu_radius_floor_px * opacity < importance_cull {
        const OFF_AXIS_SAFETY: f32 = 1.75;
        if world_radius_max * focal_x * OFF_AXIS_SAFETY * opacity < importance_cull * neg_vz {
            return None;
        }
    }
    Some((
        normalized_depth_key(view_z, depth_min, depth_inv_range, idx),
        idx,
    ))
}

#[allow(clippy::too_many_arguments)]
fn cull_pack_opt(
    view_xyz: Vec3,
    cull_proxy: [f32; 2],
    focal_x: f32,
    gpu_radius_floor_px: f32,
    importance_cull: f32,
    frustum: (f32, f32),
    depth_min: f32,
    depth_inv_range: f32,
    idx: u32,
) -> Option<u64> {
    let Vec3 {
        x: vx,
        y: vy,
        z: view_z,
    } = view_xyz;
    if view_z >= -0.01 {
        return None;
    }
    let [world_radius_max, opacity] = cull_proxy;
    let neg_vz = -view_z;
    let (proj00, proj11) = frustum;
    if (vx - world_radius_max) * proj00 > neg_vz
        || (vx + world_radius_max) * proj00 < -neg_vz
        || (vy - world_radius_max) * proj11 > neg_vz
        || (vy + world_radius_max) * proj11 < -neg_vz
    {
        return None;
    }
    if gpu_radius_floor_px * opacity < importance_cull {
        const OFF_AXIS_SAFETY: f32 = 1.75;
        if world_radius_max * focal_x * OFF_AXIS_SAFETY * opacity < importance_cull * neg_vz {
            return None;
        }
    }
    let key = normalized_depth_key(view_z, depth_min, depth_inv_range, idx);
    Some(((key as u64) << 32) | (idx as u64))
}

const _: fn() = || {
    const fn assert_pod<T: Pod>() {}
    assert_pod::<Vec4>();
};

// Vec3 needs to be Pod for cast_slice on Vec<Vec3>; glam exposes this via its `bytemuck` feature.
const _: fn() = || {
    const fn assert_pod<T: Pod>() {}
    assert_pod::<Vec3>();
};

#[cfg(not(target_arch = "wasm32"))]
fn build_lod_pipelines(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> LodPipelines {
    let cluster_k = lod::read_env_k();
    let threshold_px = lod::read_env_threshold_px();
    let cull_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/gpu_cull_lod.wgsl"));
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpu_cull_lod.bind_group_layout"),
        entries: &[
            uniform(0),        // camera
            storage(1, true),  // gaussians
            storage(2, true),  // cull_proxy
            storage(3, false), // keys
            storage(4, false), // values
            storage(5, false), // indirect_args
            uniform(6),        // params (LodParams)
            storage(7, false), // sort_uniforms
            storage(8, false), // sort_dispatch_args
            storage(9, true),  // summaries
            storage(10, true), // member_table
        ],
    });
    let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gpu_cull_lod.pipeline_layout"),
        bind_group_layouts: &[Some(&cull_layout)],
        immediate_size: 0,
    });
    let mk_cull = |entry: &'static str, label: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&cull_pipeline_layout),
            module: &cull_shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let init_pipeline = mk_cull("init", "gpu_cull_lod.init");
    let cull_pipeline = mk_cull("cull_lod", "gpu_cull_lod.cull");
    let finalize_pipeline = mk_cull("finalize", "gpu_cull_lod.finalize");

    // Splats render pipeline (LOD variant). Same vertex/fragment shape as
    // the regular splats pipeline, but with one extra storage binding for
    // the summary super-splat buffer.
    let splats_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/splats_lod.wgsl"));
    let splats_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("splats_lod.bind_group_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let splats_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("splats_lod.pipeline_layout"),
        bind_group_layouts: &[Some(&splats_layout)],
        immediate_size: 0,
    });
    let splats_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splats_lod"),
        layout: Some(&splats_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &splats_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &splats_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: output_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        cache: None,
        multiview_mask: None,
    });

    LodPipelines {
        cull_layout,
        init_pipeline,
        cull_pipeline,
        finalize_pipeline,
        splats_layout,
        splats_pipeline,
        cluster_k,
        threshold_px,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn build_lod_stuff(
    device: &wgpu::Device,
    lod: &LodPipelines,
    gaussians: &Gaussians,
    ubo: &wgpu::Buffer,
    gbuf: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    sh_rest_buf: &wgpu::Buffer,
    cpu_cull_proxy: &[[f32; 2]],
    sort_stuff: &gaussamer_gpu_sort::SortBuffers,
    cull_stuff: &GpuCullStuff,
    num_splats: u32,
) -> LodStuff {
    let build = lod::build_clusters(gaussians, lod.cluster_k);
    let num_clusters = build.summaries.len() as u32;
    let summary_bytes = lod::cluster_summaries_bytes(&build);
    let table_bytes = lod::cluster_member_table_bytes(&build);
    log::info!(
        "lod: scene splats={num_splats} K={} clusters={num_clusters} \
         full={} short={} summary_mb={:.2} table_mb={:.2} threshold_px={}",
        lod.cluster_k,
        build.full_clusters,
        build.short_clusters,
        summary_bytes as f64 / (1024.0 * 1024.0),
        table_bytes as f64 / (1024.0 * 1024.0),
        lod.threshold_px,
    );

    let summary_gbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lod.summary_gbuf"),
        contents: bytemuck::cast_slice(&build.summaries),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let member_table_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lod.member_table"),
        contents: bytemuck::cast_slice(&build.member_table),
        usage: wgpu::BufferUsages::STORAGE,
    });
    // Reuse the GPU-cull cull_proxy by holding a separate copy here — the
    // cull-proxy buffer in GpuCullStuff is private. Cheap to duplicate; it's
    // a one-time upload.
    let cull_proxy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lod.cull_proxy"),
        contents: bytemuck::cast_slice(cpu_cull_proxy),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let params = lod::LodParams {
        num_clusters,
        cluster_k: lod.cluster_k,
        threshold_px: lod.threshold_px,
        num_splats,
        capacity: cull_stuff.capacity,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lod.params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // Independent indirect-args + sort-dispatch-args buffers for the LOD
    // path. We don't share with `cull_stuff` because we want the LOD path to
    // be a clean drop-in.
    let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lod.indirect_args"),
        size: 16,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let sort_dispatch_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lod.sort_dispatch_args"),
        size: 12,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let cull_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lod.cull_bind_group"),
        layout: &lod.cull_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pos_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cull_proxy_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sort_stuff.keys_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: indirect_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: sort_stuff.uniforms_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: sort_dispatch_args_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: summary_gbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: member_table_buf.as_entire_binding(),
            },
        ],
    });
    let splats_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lod.splats_bind_group"),
        layout: &lod.splats_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gbuf.as_entire_binding(),
            },
            // bind sort_buf at binding 2 — same as the regular splats pipeline.
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sort_stuff.values_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sh_rest_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: summary_gbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pos_buf.as_entire_binding(),
            },
        ],
    });
    LodStuff {
        _summary_gbuf: summary_gbuf,
        _member_table_buf: member_table_buf,
        _params_buf: params_buf,
        indirect_args_buf,
        sort_dispatch_args_buf,
        cull_bind_group,
        splats_bind_group,
        num_clusters,
    }
}

/// Flatten world positions to the split positions buffer layout: 3 contiguous
/// f32 per splat (12 B/splat), read in WGSL as `array<f32>` via `pos_at`.
/// The positions that [`Bbox::from_positions_robust`] would look at in the complete scene of
/// `capacity` splats, out of a part of it that starts at splat `offset`.
fn sample_for_bbox(
    positions: &[Vec3],
    offset: usize,
    capacity: usize,
) -> impl Iterator<Item = Vec3> {
    let step = Bbox::robust_sample_step(capacity);
    let first = offset.next_multiple_of(step) - offset;
    positions.iter().skip(first).step_by(step).copied()
}

fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn flatten_positions(positions: &[Vec3]) -> Vec<[f32; 3]> {
    positions.iter().map(|p| p.to_array()).collect()
}

#[cfg(test)]
mod tests {
    use gaussamer_types::{Gaussians, ShDegree};
    use glam::Vec3;

    use super::{Camera, Renderer, normalized_depth_key};

    const SIZE: (u32, u32) = (640, 360);

    fn render_needle(renderer: &Renderer, distance: f32, roll: f32) -> Vec<u8> {
        // The second splat is invisible, and there because a scene needs some depth.
        let needle = Gaussians::new(
            vec![10.0, -20.0],
            vec![Vec3::ZERO, Vec3::NEG_Z],
            vec![[1.0, 0.0, 0.0, 0.0]; 2],
            vec![Vec3::new(1.0, 0.002, 0.002).map(f32::ln); 2],
            vec![Vec3::ONE; 2],
            ShDegree::new(0),
            Vec::new(),
        );
        let camera = Camera::look_at(
            Vec3::new(0.0, 0.0, distance),
            Vec3::ZERO,
            Vec3::new(roll, 1.0, 0.0),
            1.0,
            SIZE.0 as f32 / SIZE.1 as f32,
            0.01,
            100.0,
        );
        let texture = renderer.make_output_texture(SIZE.0, SIZE.1);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let resources = renderer.build_splats_resources(&needle);
        renderer.render_splats_to_view(&view, &resources, &camera, SIZE);
        renderer.read_back_texture(SIZE.0, SIZE.1, &texture)
    }

    #[test]
    fn long_splats_stay_straight_when_almost_level() {
        let renderer = Renderer::new();
        for distance in (0..8).map(|i| 1.5 + 0.13 * i as f32) {
            let level = render_needle(&renderer, distance, 0.0);
            for roll in [1e-6, 1e-5] {
                let rolled = render_needle(&renderer, distance, roll);
                let max = level.iter().zip(&rolled).map(|(a, b)| a.abs_diff(*b)).max();
                assert!(max.unwrap() <= 3, "{distance} {roll} {max:?}");
            }
        }
    }

    #[test]
    fn depth_keys_order_splats_outside_the_robust_range() {
        let depths = [
            -1000.0, -100.0, -30.0, -20.5, -20.0, -19.5, -15.0, -10.5, -10.0, -9.5, -5.0, -0.01,
        ];
        let keys = depths.map(|z| normalized_depth_key(z, -20.0, 0.1, 0));
        assert!(keys.is_sorted_by(|a, b| a < b), "{keys:x?}");
    }
}
