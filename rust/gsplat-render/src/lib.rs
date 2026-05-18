use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use gsplat_types::Gaussians;
use wgpu::util::DeviceExt;

pub use wgpu::Color;

pub use crate::camera::{Bbox, Camera};

mod camera;

pub const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub struct Renderer {
    centers_pipeline: wgpu::RenderPipeline,
    centers_uniform_layout: wgpu::BindGroupLayout,
    device: wgpu::Device,
    output_format: wgpu::TextureFormat,
    queue: wgpu::Queue,
    splats_layout: wgpu::BindGroupLayout,
    splats_pipeline: wgpu::RenderPipeline,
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
    sh_degree: u8,
    sort_buf: wgpu::Buffer,
    ubo: wgpu::Buffer,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderTimings {
    pub encode_ns: u64,
    pub sort_ns: u64,
    pub submit_ns: u64,
    pub total_ns: u64,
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

        Self {
            centers_pipeline,
            centers_uniform_layout,
            device,
            output_format,
            queue,
            splats_layout,
            splats_pipeline,
        }
    }

    pub fn build_splats_resources(&self, gaussians: &Gaussians) -> SplatsResources {
        let count = gaussians.count();
        let gpu_data: Vec<GaussianGpu> = (0..count)
            .map(|i| {
                let q = gaussians.rotation[i];
                let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                GaussianGpu {
                    pos: gaussians.positions[i].extend(0.0).into(),
                    rot: [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv],
                    sh_dc: gaussians.sh_dc[i].extend(0.0).into(),
                    scale_opacity: gaussians.scale[i].extend(gaussians.opacity[i]).into(),
                }
            })
            .collect();
        let cpu_cull_proxy: Vec<[f32; 2]> = (0..count)
            .map(|i| {
                let s = gaussians.scale[i];
                let max_world_radius = 3.0 * s.x.exp().max(s.y.exp()).max(s.z.exp());
                let op = 1.0 / (1.0 + (-gaussians.opacity[i]).exp());
                [max_world_radius, op]
            })
            .collect();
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
        SplatsResources {
            bind_group,
            count: count as u32,
            cpu_cull_proxy,
            sh_degree: gaussians.sh_degree.get(),
            sort_buf,
            ubo,
        }
    }

    pub fn render_splats_to_view(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        positions: &[glam::Vec3],
        camera: &Camera,
        viewport: (u32, u32),
    ) -> RenderTimings {
        self.render_splats_to_view_inner(view, resources, positions, camera, viewport)
    }

    fn render_splats_to_view_inner(
        &self,
        view: &wgpu::TextureView,
        resources: &SplatsResources,
        positions: &[glam::Vec3],
        camera: &Camera,
        viewport: (u32, u32),
    ) -> RenderTimings {
        use web_time::Instant;
        let total_start = Instant::now();
        assert_eq!(positions.len() as u32, resources.count);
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
        const GPU_IMPORTANCE_CULL: f32 = 1.0;
        const GPU_RADIUS_FLOOR_PX: f32 = 1.643_167; // 3 * sqrt(0.3)
        let proj00 = camera.proj.x_axis.x;
        let focal_x = (viewport.0 as f32) * 0.5 * proj00;
        let cull_proxy = &resources.cpu_cull_proxy;
        let sort_start = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let (sort_idx, visible) = {
            use rayon::prelude::*;
            if positions.len() < 100_000 {
                let mut pairs: Vec<u64> = positions
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        cull_pack(
                            view_m * p.extend(1.0),
                            cull_proxy[i],
                            focal_x,
                            GPU_RADIUS_FLOOR_PX,
                            GPU_IMPORTANCE_CULL,
                            i as u32,
                        )
                    })
                    .collect();
                pairs.sort_unstable();
                let v = pairs.partition_point(|&p| p < CULL_SENTINEL);
                let sort_idx: Vec<u32> = pairs[..v].iter().map(|p| *p as u32).collect();
                (sort_idx, v)
            } else {
                let mut pairs: Vec<u64> = positions
                    .par_iter()
                    .enumerate()
                    .map(|(i, p)| {
                        cull_pack(
                            view_m * p.extend(1.0),
                            cull_proxy[i],
                            focal_x,
                            GPU_RADIUS_FLOOR_PX,
                            GPU_IMPORTANCE_CULL,
                            i as u32,
                        )
                    })
                    .collect();
                pairs.par_sort_unstable();
                let v = pairs.partition_point(|&p| p < CULL_SENTINEL);
                let sort_idx: Vec<u32> = pairs[..v].par_iter().map(|p| *p as u32).collect();
                (sort_idx, v)
            }
        };
        #[cfg(target_arch = "wasm32")]
        let (sort_idx, visible) = {
            let mut pairs: Vec<u64> = positions
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    cull_pack(
                        view_m * p.extend(1.0),
                        cull_proxy[i],
                        focal_x,
                        GPU_RADIUS_FLOOR_PX,
                        GPU_IMPORTANCE_CULL,
                        i as u32,
                    )
                })
                .collect();
            pairs.sort_unstable();
            let v = pairs.partition_point(|&p| p < CULL_SENTINEL);
            let sort_idx: Vec<u32> = pairs[..v].iter().map(|p| *p as u32).collect();
            (sort_idx, v)
        };
        let sort_elapsed = sort_start.elapsed();

        let encode_start = Instant::now();
        let camera_ubo =
            SplatsCameraUbo::from((camera, [width as f32, height as f32], resources.sh_degree));
        self.queue
            .write_buffer(&resources.ubo, 0, bytemuck::bytes_of(&camera_ubo));
        self.queue
            .write_buffer(&resources.sort_buf, 0, bytemuck::cast_slice(&sort_idx));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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
        }
    }

    pub fn render_splats(
        &self,
        gaussians: &Gaussians,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let resources = self.build_splats_resources(gaussians);
        let texture = self.make_output_texture(width, height);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_splats_to_view(
            &view,
            &resources,
            &gaussians.positions,
            camera,
            (width, height),
        );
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
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::empty(),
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
    eye: [f32; 4],
    viewport: [f32; 2],
    focal: [f32; 2],
    screen_to_view: [f32; 2],
    sh_degree: u32,
    _pad: u32,
}

impl From<(&Camera, [f32; 2], u8)> for SplatsCameraUbo {
    fn from(input: (&Camera, [f32; 2], u8)) -> Self {
        let (camera, viewport, sh_degree) = input;
        let proj = camera.proj.to_cols_array_2d();
        let focal = [
            viewport[0] * 0.5 * proj[0][0],
            viewport[1] * 0.5 * proj[1][1],
        ];
        let screen_to_view = [viewport[0] * 0.5 / focal[0], viewport[1] * 0.5 / focal[1]];
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            view: camera.view.to_cols_array_2d(),
            eye: camera.eye.extend(1.0).into(),
            viewport,
            focal,
            screen_to_view,
            sh_degree: sh_degree as u32,
            _pad: 0,
        }
    }
}

/// Sort key parked at the end of the array for splats the CPU pre-cull rejects.
/// Larger than any sortable encoding of finite negative depth (the only depths
/// surviving splats produce), so ascending sort leaves them at the tail and
/// <code>partition_point</code> recovers the visible-count boundary.
const CULL_SENTINEL: u64 = (0xFF80_0000u64) << 32;

fn cull_pack(
    view_pos: glam::Vec4,
    cull_proxy: [f32; 2],
    focal_x: f32,
    gpu_radius_floor_px: f32,
    importance_cull: f32,
    idx: u32,
) -> u64 {
    let z = view_pos.z;
    if z >= -0.01 {
        return CULL_SENTINEL;
    }
    let [world_radius_max, opacity] = cull_proxy;
    let proxy_screen_radius = world_radius_max * focal_x * (1.0 / -z);
    // GPU's actual radius_px ≥ max(true_screen_radius, gpu_radius_floor_px).
    // True ≤ proxy. Upper bound on GPU's radius_px is max(proxy, gpu_radius_floor_px).
    let upper_importance = proxy_screen_radius.max(gpu_radius_floor_px) * opacity;
    if upper_importance < importance_cull {
        return CULL_SENTINEL;
    }
    pack_depth_idx(z, idx)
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
    let key = if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    };
    ((key as u64) << 32) | (idx as u64)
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
