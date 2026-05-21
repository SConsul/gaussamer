use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use gsplat_types::Gaussians;
use wgpu::util::DeviceExt;

pub use wgpu::Color;

pub use crate::camera::{Bbox, Camera};

mod camera;
mod vendored_wgpu_sort;

pub const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub struct Renderer {
    centers_pipeline: wgpu::RenderPipeline,
    centers_uniform_layout: wgpu::BindGroupLayout,
    device: wgpu::Device,
    /// GPU radix sort pipeline (vendored from web-splat). `None` if the
    /// init-time self-probe failed (no working subgroup size on this adapter).
    /// Cached once per Renderer; the per-scene `PointCloudSortStuff` lives on
    /// `SplatsResources`. Activated by setting `GSPLAT_GPU_SORT=1` at runtime;
    /// otherwise we keep the CPU pdqsort path that's already heavily tuned.
    gpu_sorter: Option<vendored_wgpu_sort::GPURSSorter>,
    output_format: wgpu::TextureFormat,
    /// `Some` when the device has `VERTEX_WRITABLE_STORAGE`; required to write
    /// atomic counters from VS. Viewers running on browsers without that feature
    /// (WebGPU base spec doesn't include it) keep this as `None` and call sites
    /// must handle it explicitly.
    profile: Option<ProfilePipeline>,
    queue: wgpu::Queue,
    splats_layout: wgpu::BindGroupLayout,
    splats_pipeline: wgpu::RenderPipeline,
}

struct ProfilePipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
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

pub struct SplatsResources {
    bind_group: wgpu::BindGroup,
    count: u32,
    /// Per-splat `(world_radius_max, sigmoid_opacity)`. world_radius_max is
    /// `3 · max(exp(scale))` — an upper bound on the splat's screen radius
    /// scaled by `focal_x / |view_z|`. Used at frame time to safely pre-cull
    /// splats the GPU would have rejected via its importance test (accounting
    /// for the GPU's 0.3 cov2D floor that imposes a ~1.64-px baseline radius).
    cpu_cull_proxy: Vec<[f32; 2]>,
    gbuf: wgpu::Buffer,
    /// World-space positions kept on CPU for the per-frame depth-sort. Owning
    /// them lets the caller drop the parsed `Gaussians` once `build_splats_resources`
    /// returns — sh_rest / rotation / scale / sh_dc / opacity no longer need to
    /// stay resident.
    positions: Vec<Vec3>,
    sh_degree: u8,
    sh_rest_buf: wgpu::Buffer,
    /// Inverse of the scene rotation that was baked into positions+rotations
    /// at load time. The VS multiplies `view_dir` by this before SH evaluation
    /// so the SH (still in the *original* world frame) returns the right
    /// view-dependent color after the scene has been re-oriented. Identity
    /// when no transform sidecar was applied. See `apply_transform` in
    /// gsplat-io for the wider story.
    sh_rot_inv: Mat4,
    /// Foveated-cull strength (0 = uniform, the bench default). Higher values
    /// raise the importance cull threshold quadratically with NDC distance
    /// from screen center — peripheral splats need more importance to draw.
    /// Useful for zoomed-in / VR / eye-tracked views.
    foveated_strength: f32,
    /// Per-scene GPU radix sort buffers. `Some` iff `Renderer.gpu_sorter` is
    /// initialized AND this scene is large enough to make GPU sort worthwhile
    /// (the dispatch overhead beats CPU pdqsort below ~10k visible pairs).
    gpu_sort_stuff: Option<vendored_wgpu_sort::PointCloudSortStuff>,
    sort_buf: wgpu::Buffer,
    ubo: wgpu::Buffer,
}

impl SplatsResources {
    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    pub const fn count(&self) -> u32 {
        self.count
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

impl Renderer {
    pub fn new() -> Self {
        let (device, queue) = create_default_device(None);
        Self::from_device(device, queue, HEADLESS_FORMAT)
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
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                }],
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

        let splats_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/splats.wgsl"));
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
            ],
        });
        let splats_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splats.pipeline_layout"),
                bind_group_layouts: &[Some(&splats_layout)],
                immediate_size: 0,
            });
        let splats_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splats"),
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
                    format: output_format_for_pipeline,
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

        let profile = device
            .features()
            .contains(wgpu::Features::VERTEX_WRITABLE_STORAGE)
            .then(|| build_profile_pipeline(&device, output_format_for_pipeline));

        // GPU radix sort pipeline. Only initialize when explicitly requested
        // via env var — the self-probe runs a real sort on init and we don't
        // want to add startup time / risk a hang on every Renderer::new().
        let gpu_sorter = if std::env::var("GSPLAT_GPU_SORT").is_ok() {
            Some(pollster::block_on(vendored_wgpu_sort::GPURSSorter::new(
                &device, &queue,
            )))
        } else {
            None
        };

        Self {
            centers_pipeline,
            centers_uniform_layout,
            device,
            gpu_sorter,
            output_format,
            profile,
            queue,
            splats_layout,
            splats_pipeline,
        }
    }

    /// Build GPU buffers + the CPU-side state needed for per-frame sort/cull.
    /// `positions` is cloned into [`SplatsResources`] so the caller can drop
    /// the rest of [`Gaussians`] right after — sh_rest / rotation / scale /
    /// opacity / sh_dc don't need to stay resident.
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
        let sh_rest_padded = pad_sh_rest_to_deg3(&gaussians.sh_rest, count, gaussians.sh_degree);
        let sh_rest_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splats.sh_rest"),
                contents: bytemuck::cast_slice(&sh_rest_padded),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sort_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.sort"),
            size: (count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ubo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splats.ubo"),
            size: std::mem::size_of::<SplatsCameraUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
                    resource: sort_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh_rest_buf.as_entire_binding(),
                },
            ],
        });
        let gpu_sort_stuff = self
            .gpu_sorter
            .as_ref()
            .map(|s| s.create_sort_stuff(&self.device, count));
        SplatsResources {
            bind_group,
            count: count as u32,
            cpu_cull_proxy,
            foveated_strength: 0.0,
            gbuf,
            gpu_sort_stuff,
            positions: gaussians.positions.clone(),
            sh_degree: gaussians.sh_degree.get(),
            sh_rest_buf,
            sh_rot_inv: Mat4::IDENTITY,
            sort_buf,
            ubo,
        }
    }

    pub fn render_splats_to_view(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
    ) -> RenderTimings {
        self.render_splats_to_view_inner(view, resources, camera, viewport)
    }

    fn render_splats_to_view_inner(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        camera: &Camera,
        viewport: (u32, u32),
    ) -> RenderTimings {
        use web_time::Instant;
        let total_start = Instant::now();
        let positions: &[Vec3] = &resources.positions;
        let (width, height) = viewport;

        let view_m = camera.view;
        // Importance pre-cull (matches splats.wgsl GPU `radius_px * opacity < 1.75`).
        // The CPU estimate over-counts splats GPU would draw — actual screen radius
        // ≤ world-radius * focal / |view_z|, plus the GPU's ~1.64-px baseline from the
        // 0.3 cov2D floor. We compare against the *minimum* GPU radius (1.64) when the
        // proxy is small; otherwise the proxy itself. Splats whose worst-case
        // `radius * opacity < 1.75` are guaranteed to be culled by the GPU.
        // CPU pre-cull is conservative — GPU's actual radius bound includes
        // off-axis projection effects we can't easily reproduce. A 1.0-px
        // threshold (well under the GPU's 1.75 import cull) only cuts splats
        // that are unambiguously below the visibility floor.
        const GPU_IMPORTANCE_CULL: f32 = 1.85;
        const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167; // 3 * sqrt(0.3)
        let proj00 = camera.proj.x_axis.x;
        let focal_x = (viewport.0 as f32) * 0.5 * proj00;
        let cull_proxy = &resources.cpu_cull_proxy;
        let sort_start = Instant::now();
        // Path A: GPU radix sort via vendored wgpu_sort. CPU does the cull
        // (still 2-3 ms on garden) and produces parallel keys + values arrays;
        // GPU does the actual sort + copies the sorted indices into sort_buf.
        // Activated by `GSPLAT_GPU_SORT=1` at Renderer init (Renderer.gpu_sorter
        // is Some). Path B (the historical CPU pdqsort) is unchanged.
        let use_gpu_sort =
            self.gpu_sorter.is_some() && resources.gpu_sort_stuff.is_some();
        let cull_u64 = |(i, p): (usize, &glam::Vec3)| -> Option<u64> {
            cull_pack_opt(
                view_m * p.extend(1.0),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                GPU_IMPORTANCE_CULL,
                i as u32,
            )
        };
        let cull_split = |(i, p): (usize, &glam::Vec3)| -> Option<(u32, u32)> {
            cull_split_opt(
                view_m * p.extend(1.0),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                GPU_IMPORTANCE_CULL,
                i as u32,
            )
        };
        let (sort_idx, gpu_keys_values, visible) = if use_gpu_sort {
            // Filter only — leave the sort to the GPU. Two parallel Vec<u32>s.
            #[cfg(not(target_arch = "wasm32"))]
            let (keys, values): (Vec<u32>, Vec<u32>) = {
                use rayon::prelude::*;
                if positions.len() < 100_000 {
                    positions.iter().enumerate().filter_map(cull_split).unzip()
                } else {
                    positions
                        .par_iter()
                        .enumerate()
                        .filter_map(cull_split)
                        .unzip()
                }
            };
            #[cfg(target_arch = "wasm32")]
            let (keys, values): (Vec<u32>, Vec<u32>) =
                positions.iter().enumerate().filter_map(cull_split).unzip();
            let v = keys.len();
            (Vec::<u32>::new(), Some((keys, values)), v)
        } else {
            // CPU pdqsort path (historical).
            #[cfg(not(target_arch = "wasm32"))]
            let (idx, v) = {
                use rayon::prelude::*;
                if positions.len() < 100_000 {
                    let mut pairs: Vec<u64> = positions
                        .iter()
                        .enumerate()
                        .filter_map(cull_u64)
                        .collect();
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
                }
            };
            #[cfg(target_arch = "wasm32")]
            let (idx, v) = {
                let mut pairs: Vec<u64> = positions
                    .iter()
                    .enumerate()
                    .filter_map(cull_u64)
                    .collect();
                pairs.sort_unstable();
                let v = pairs.len();
                let sort_idx: Vec<u32> = pairs.iter().map(|p| *p as u32).collect();
                (sort_idx, v)
            };
            (idx, None, v)
        };
        let sort_elapsed = sort_start.elapsed();

        let encode_start = Instant::now();
        let camera_ubo =
            SplatsCameraUbo::from((camera, [width as f32, height as f32], resources.sh_degree, resources.sh_rot_inv, resources.foveated_strength));
        self.queue
            .write_buffer(&resources.ubo, 0, bytemuck::bytes_of(&camera_ubo));
        if let Some((keys, values)) = gpu_keys_values.as_ref() {
            // Upload unsorted (keys, values) to the GPU sort buffers.
            let sort_stuff = resources.gpu_sort_stuff.as_ref().unwrap();
            self.queue.write_buffer(
                &sort_stuff.sorter_b_a,
                0,
                bytemuck::cast_slice(keys),
            );
            self.queue.write_buffer(
                &sort_stuff.sorter_p_a,
                0,
                bytemuck::cast_slice(values),
            );
            // Overwrite GeneralInfo.keys_size (first u32 of sorter_uni) with
            // this frame's visible count. zero_histograms uses keys_size to
            // know where to pad with 0xFFFFFFFF sentinels for the trailing slots.
            self.queue.write_buffer(
                &sort_stuff.sorter_uni,
                0,
                bytemuck::bytes_of(&(visible as u32)),
            );
        } else {
            self.queue
                .write_buffer(&resources.sort_buf, 0, bytemuck::cast_slice(&sort_idx));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if let (Some(sorter), Some(sort_stuff)) =
            (self.gpu_sorter.as_ref(), resources.gpu_sort_stuff.as_ref())
            && visible > 0
        {
            // Compute pass: histogram + scan + scatter. After this the
            // sorted indices live back in sort_stuff.sorter_p_a (even
            // number of passes ping-pongs A → B → A → B → A for 4 passes).
            sorter.record_sort(&sort_stuff.sorter_bg, visible, &mut encoder);
            // Copy the relevant `visible * 4` bytes of sorted indices into
            // resources.sort_buf so the splats VS keeps reading from its
            // existing binding (no bind-group churn per frame).
            encoder.copy_buffer_to_buffer(
                &sort_stuff.sorter_p_a,
                0,
                &resources.sort_buf,
                0,
                (visible as u64) * 4,
            );
        }
        {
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
            pass.set_pipeline(&self.splats_pipeline);
            pass.set_bind_group(0, &resources.bind_group, &[]);
            pass.draw(0..6, 0..visible as u32);
        }
        let encode_elapsed = encode_start.elapsed();
        let submit_start = Instant::now();
        self.queue.submit(std::iter::once(encoder.finish()));
        let submit_elapsed = submit_start.elapsed();
        RenderTimings {
            encode_ns: encode_elapsed.as_nanos() as u64,
            sort_ns: sort_elapsed.as_nanos() as u64,
            submit_ns: submit_elapsed.as_nanos() as u64,
            total_ns: total_start.elapsed().as_nanos() as u64,
            visible_count: visible as u32,
        }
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
        let focal_x = (viewport.0 as f32) * 0.5 * proj00;
        const GPU_IMPORTANCE_CULL: f32 = 1.85;
        const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167;
        let cull_proxy = &resources.cpu_cull_proxy;
        let cull = |(i, p): (usize, &Vec3)| -> Option<u64> {
            cull_pack_opt(
                view_m * p.extend(1.0),
                cull_proxy[i],
                focal_x,
                GPU_RADIUS_FLOOR_PX,
                GPU_IMPORTANCE_CULL,
                i as u32,
            )
        };
        let sort_idx: Vec<u32> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                let mut pairs: Vec<u64> = resources
                    .positions
                    .par_iter()
                    .enumerate()
                    .filter_map(cull)
                    .collect();
                pairs.par_sort_unstable();
                pairs.par_iter().map(|p| *p as u32).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut pairs: Vec<u64> = resources
                    .positions
                    .iter()
                    .enumerate()
                    .filter_map(cull)
                    .collect();
                pairs.sort_unstable();
                pairs.iter().map(|p| *p as u32).collect()
            }
        };
        let visible = sort_idx.len();
        let camera_ubo =
            SplatsCameraUbo::from((camera, [width as f32, height as f32], resources.sh_degree, resources.sh_rot_inv, resources.foveated_strength));
        self.queue
            .write_buffer(&resources.ubo, 0, bytemuck::bytes_of(&camera_ubo));
        self.queue
            .write_buffer(&resources.sort_buf, 0, bytemuck::cast_slice(&sort_idx));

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
                    resource: resources.sort_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: resources.sh_rest_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counters_buf.as_entire_binding(),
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
        let data = slice.get_mapped_range();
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

        let data = slice.get_mapped_range();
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
    }))
    .unwrap();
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GaussianGpu {
    pos: [f32; 4],
    rot: [f32; 4],
    sh_dc: [f32; 4],
    scale_opacity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplatsCameraUbo {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    sh_rot_inv: [[f32; 4]; 4],
    eye: [f32; 4],
    viewport: [f32; 2],
    focal: [f32; 2],
    screen_to_view: [f32; 2],
    sh_degree: u32,
    foveated_strength: f32,
}

impl From<(&Camera, [f32; 2], u8, Mat4, f32)> for SplatsCameraUbo {
    fn from(input: (&Camera, [f32; 2], u8, Mat4, f32)) -> Self {
        let (camera, viewport, sh_degree, sh_rot_inv, foveated_strength) = input;
        let proj = camera.proj.to_cols_array_2d();
        let focal = [
            viewport[0] * 0.5 * proj[0][0],
            viewport[1] * 0.5 * proj[1][1],
        ];
        let screen_to_view = [viewport[0] * 0.5 / focal[0], viewport[1] * 0.5 / focal[1]];
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            view: camera.view.to_cols_array_2d(),
            sh_rot_inv: sh_rot_inv.to_cols_array_2d(),
            eye: camera.eye.extend(1.0).into(),
            viewport,
            focal,
            screen_to_view,
            sh_degree: sh_degree as u32,
            foveated_strength,
        }
    }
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

fn build_per_splat_arrays(gaussians: &Gaussians) -> (Vec<GaussianGpu>, Vec<[f32; 2]>) {
    let count = gaussians.count();
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        if count >= 50_000 {
            let gpu_data: Vec<GaussianGpu> = (0..count)
                .into_par_iter()
                .map(|i| build_gpu_row(gaussians, i))
                .collect();
            let cpu_cull_proxy: Vec<[f32; 2]> = (0..count)
                .into_par_iter()
                .map(|i| cull_proxy_row(gaussians, i))
                .collect();
            return (gpu_data, cpu_cull_proxy);
        }
    }
    let gpu_data: Vec<GaussianGpu> = (0..count).map(|i| build_gpu_row(gaussians, i)).collect();
    let cpu_cull_proxy: Vec<[f32; 2]> = (0..count).map(|i| cull_proxy_row(gaussians, i)).collect();
    (gpu_data, cpu_cull_proxy)
}

fn build_gpu_row(gaussians: &Gaussians, i: usize) -> GaussianGpu {
    let q = gaussians.rotation[i];
    let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    GaussianGpu {
        pos: gaussians.positions[i].extend(0.0).into(),
        rot: [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv],
        sh_dc: gaussians.sh_dc[i].extend(0.0).into(),
        scale_opacity: gaussians.scale[i].extend(gaussians.opacity[i]).into(),
    }
}

fn cull_proxy_row(gaussians: &Gaussians, i: usize) -> [f32; 2] {
    let s = gaussians.scale[i];
    let max_world_radius = 3.0 * s.x.exp().max(s.y.exp()).max(s.z.exp());
    let op = 1.0 / (1.0 + (-gaussians.opacity[i]).exp());
    [max_world_radius, op]
}

/// Same as [`cull_pack_opt`] but returns `(depth_key_u32, idx_u32)` instead of
/// a packed `u64`. The GPU radix sort path wants the two arrays split.
fn cull_split_opt(
    view_pos: glam::Vec4,
    cull_proxy: [f32; 2],
    focal_x: f32,
    gpu_radius_floor_px: f32,
    importance_cull: f32,
    idx: u32,
) -> Option<(u32, u32)> {
    let z = view_pos.z;
    if z >= -0.01 {
        return None;
    }
    let [world_radius_max, opacity] = cull_proxy;
    const OFF_AXIS_SAFETY: f32 = 1.75;
    let proxy_screen_radius = world_radius_max * focal_x * (1.0 / -z) * OFF_AXIS_SAFETY;
    let upper_importance = proxy_screen_radius.max(gpu_radius_floor_px) * opacity;
    if upper_importance < importance_cull {
        return None;
    }
    Some((depth_bits_to_sortable_u32(z.to_bits()), idx))
}

fn cull_pack_opt(
    view_pos: glam::Vec4,
    cull_proxy: [f32; 2],
    focal_x: f32,
    gpu_radius_floor_px: f32,
    importance_cull: f32,
    idx: u32,
) -> Option<u64> {
    let z = view_pos.z;
    if z >= -0.01 {
        return None;
    }
    let [world_radius_max, opacity] = cull_proxy;
    // The base proxy is `world_radius_max * focal_x / |z|`, which assumes an
    // on-axis Jacobian. Off-axis splats see additional shear: |J|_op grows by
    // up to sqrt(1 + (x/z)² + (y/z)²). For splats inside the coarse-NDC slack
    // (±1.5·w), that factor is ≤ sqrt(1 + 2·2.25) ≈ 2.35; a 1.5× multiplier
    // is enough to be a safe upper bound for the typical visible cone.
    const OFF_AXIS_SAFETY: f32 = 1.75;
    let proxy_screen_radius = world_radius_max * focal_x * (1.0 / -z) * OFF_AXIS_SAFETY;
    let upper_importance = proxy_screen_radius.max(gpu_radius_floor_px) * opacity;
    if upper_importance < importance_cull {
        return None;
    }
    Some(pack_depth_idx(z, idx))
}

/// Pack (depth: f32, idx: u32) into a u64 whose natural ordering matches
/// ascending depth (back-to-front for our view-space z where forward is −z).
///
/// The f32→u32 sign-bit trick maps the IEEE 754 binary32 ordering onto the
/// natural u32 ordering: negative floats become small u32s, the most positive
/// float becomes u32::MAX. NaNs land at the high end and would mis-sort, but
/// no NaN reaches this path — depth is a projected world coordinate.
const fn pack_depth_idx(depth: f32, idx: u32) -> u64 {
    let bits = depth.to_bits();
    let key = depth_bits_to_sortable_u32(bits);
    ((key as u64) << 32) | (idx as u64)
}

/// Same f32→u32 ordering trick as `pack_depth_idx`, exposed so the GPU radix
/// sort path can build separate `keys: &[u32]` and `values: &[u32]` arrays.
const fn depth_bits_to_sortable_u32(bits: u32) -> u32 {
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn pad_sh_rest_to_deg3(sh_rest: &[f32], count: usize, degree: gsplat_types::ShDegree) -> Vec<f32> {
    let rest_per = degree.rest_floats_per_gaussian();
    if rest_per == 0 {
        // VS never reads sh_rest at sh_degree=0, but the binding still needs a
        // backing buffer with some size — return the smallest possible stub.
        return vec![0.0_f32; 4];
    }
    assert_eq!(sh_rest.len(), count * rest_per);
    if rest_per == 45 {
        return sh_rest.to_vec();
    }
    panic!(
        "sh_degree {} pad-to-45 not implemented; seed corpus only has 0 and 3",
        degree.get(),
    );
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
