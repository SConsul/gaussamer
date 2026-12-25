//! Occlusion culling between the GPU frustum cull and the sort.
//!
//! A quarter-resolution pass accumulates transmittance per depth slice; splats
//! wholly behind the slice where every pixel they touch turns opaque are dropped.

use std::cell::RefCell;

use crate::GpuCull;

const DEPTH_BINS: u32 = 4096;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OCCLUDER_SCALE: u32 = 4;
const WORKGROUP: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Applies the vertex shader's rejects before the sort, with no occlusion test.
    Exact,
    Occlude,
}

/// `GSPLAT_OCCLUSION=1` occludes, `exact` only applies the exact rejects; unset disables both.
pub(crate) fn requested() -> Option<Mode> {
    match std::env::var("GSPLAT_OCCLUSION").as_deref() {
        Ok("1") => Some(Mode::Occlude),
        Ok("exact") => Some(Mode::Exact),
        Ok("0") | Err(std::env::VarError::NotPresent) => None,
        other @ (Ok(_) | Err(std::env::VarError::NotUnicode(_))) => {
            panic!("GSPLAT_OCCLUSION: {other:?}")
        }
    }
}

pub(crate) struct Occlusion {
    coarse_tiles: wgpu::ComputePipeline,
    compute_layout: wgpu::BindGroupLayout,
    draw: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    fine_tiles: wgpu::ComputePipeline,
    mode: Mode,
    occlude: wgpu::ComputePipeline,
    reject: wgpu::ComputePipeline,
    reset: wgpu::ComputePipeline,
    slice_bins: wgpu::ComputePipeline,
    target_layout: wgpu::BindGroupLayout,
}

/// Where the frustum cull writes, in place of the sort's inputs.
pub(crate) struct Candidates {
    pub(crate) args: wgpu::Buffer,
    bins: wgpu::Buffer,
    counters: wgpu::Buffer,
    pub(crate) keys: wgpu::Buffer,
    occluders: wgpu::Buffer,
    survivors: wgpu::Buffer,
    pub(crate) values: wgpu::Buffer,
}

/// Scene and sort buffers the passes read from and write to.
pub(crate) struct SceneBuffers<'a> {
    pub(crate) camera: &'a wgpu::Buffer,
    pub(crate) draw_args: &'a wgpu::Buffer,
    pub(crate) gaussians: &'a wgpu::Buffer,
    pub(crate) keys: &'a wgpu::Buffer,
    pub(crate) positions: &'a wgpu::Buffer,
    pub(crate) values: &'a wgpu::Buffer,
}

struct Target {
    compute: wgpu::BindGroup,
    size: (u32, u32),
    textures: wgpu::BindGroup,
    views: [wgpu::TextureView; 2],
}

pub(crate) struct OcclusionStuff {
    camera: wgpu::Buffer,
    pub(crate) candidates: Candidates,
    /// Frustum-cull bind group that writes to `candidates`.
    pub(crate) cull: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    draw_args: wgpu::Buffer,
    gaussians: wgpu::Buffer,
    keys: wgpu::Buffer,
    positions: wgpu::Buffer,
    target: RefCell<Option<Target>>,
    values: wgpu::Buffer,
}

impl Candidates {
    pub(crate) fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let storage = |label, words: u32, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(words) * 4,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let none = wgpu::BufferUsages::empty();
        Self {
            args: storage("occlusion.args", 4, none),
            bins: storage("occlusion.bins", DEPTH_BINS, none),
            counters: storage("occlusion.counters", 5, wgpu::BufferUsages::INDIRECT),
            keys: storage("occlusion.keys", capacity, none),
            occluders: storage("occlusion.occluders", capacity * 6, none),
            survivors: storage("occlusion.survivors", capacity * 4, none),
            values: storage("occlusion.values", capacity, none),
        }
    }
}

fn storage_layout(
    device: &wgpu::Device,
    visibility: wgpu::ShaderStages,
    read_only: &[bool],
) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let entries = std::iter::once(entry(0, wgpu::BufferBindingType::Uniform))
        .chain((1..).zip(read_only).map(|(binding, &read_only)| {
            entry(binding, wgpu::BufferBindingType::Storage { read_only })
        }))
        .collect::<Vec<_>>();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("occlusion"),
        entries: &entries,
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries = (0..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("occlusion"),
        layout,
        entries: &entries,
    })
}

impl Occlusion {
    pub(crate) fn new(device: &wgpu::Device, mode: Mode) -> Self {
        let module = |source: &str| {
            let common = include_str!("shaders/occlusion_common.wgsl");
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("occlusion"),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{source}").into()),
            })
        };
        let compute_layout = storage_layout(
            device,
            wgpu::ShaderStages::COMPUTE,
            &[
                true, true, true, true, true, false, false, false, false, false, false, false,
                false,
            ],
        );
        let draw_layout = storage_layout(device, wgpu::ShaderStages::VERTEX, &[true; 2]);
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let target_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion.target"),
            entries: &[texture(0), texture(1)],
        });
        let pipeline_layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("occlusion"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let compute_pipeline_layout =
            pipeline_layout(&[Some(&compute_layout), Some(&target_layout)]);
        let compute_module = module(include_str!("shaders/occlusion.wgsl"));
        let test_occlusion = f64::from(u8::from(mode == Mode::Occlude));
        let compute = |entry, constants: &[(&str, f64)]| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&compute_pipeline_layout),
                module: &compute_module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let draw_module = module(include_str!("shaders/occluders.wgsl"));
        let multiply = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::OneMinusSrc,
            operation: wgpu::BlendOperation::Add,
        };
        let color_target = Some(wgpu::ColorTargetState {
            format: FORMAT,
            blend: Some(wgpu::BlendState {
                color: multiply,
                alpha: wgpu::BlendComponent {
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    ..multiply
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occlusion.occluders"),
            layout: Some(&pipeline_layout(&[Some(&draw_layout)])),
            vertex: wgpu::VertexState {
                module: &draw_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &draw_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[color_target.clone(), color_target],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            coarse_tiles: compute("coarse_tiles", &[]),
            fine_tiles: compute("fine_tiles", &[]),
            occlude: compute("occlude", &[]),
            reject: compute("reject", &[("TEST_OCCLUSION", test_occlusion)]),
            reset: compute("reset", &[]),
            slice_bins: compute("slice_bins", &[]),
            compute_layout,
            draw,
            draw_layout,
            mode,
            target_layout,
        }
    }

    pub(crate) fn build_stuff(
        &self,
        device: &wgpu::Device,
        candidates: Candidates,
        cull: wgpu::BindGroup,
        scene: &SceneBuffers,
    ) -> OcclusionStuff {
        let SceneBuffers {
            camera,
            draw_args,
            gaussians,
            keys,
            positions,
            values,
        } = *scene;
        let draw = bind(
            device,
            &self.draw_layout,
            &[camera, &candidates.occluders, &candidates.bins],
        );
        OcclusionStuff {
            camera: camera.clone(),
            candidates,
            cull,
            draw,
            draw_args: draw_args.clone(),
            gaussians: gaussians.clone(),
            keys: keys.clone(),
            positions: positions.clone(),
            target: RefCell::new(None),
            values: values.clone(),
        }
    }

    fn build_target(
        &self,
        device: &wgpu::Device,
        stuff: &OcclusionStuff,
        size: (u32, u32),
    ) -> Target {
        let views = [0, 1].map(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("occlusion.transmittance"),
                    size: wgpu::Extent3d {
                        width: size.0.div_ceil(OCCLUDER_SCALE),
                        height: size.1.div_ceil(OCCLUDER_SCALE),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let fine = (size.0.div_ceil(8), size.1.div_ceil(8));
        let tiles = fine.0 * fine.1 + fine.0.div_ceil(8) * fine.1.div_ceil(8);
        let opaque_slice = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion.opaque_slice"),
            size: u64::from(tiles) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let Candidates {
            args,
            bins,
            counters,
            keys,
            occluders,
            survivors,
            values,
        } = &stuff.candidates;
        let compute = bind(
            device,
            &self.compute_layout,
            &[
                &stuff.camera,
                &stuff.gaussians,
                &stuff.positions,
                keys,
                values,
                args,
                bins,
                &opaque_slice,
                &stuff.keys,
                &stuff.values,
                &stuff.draw_args,
                survivors,
                occluders,
                counters,
            ],
        );
        let textures = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion.target"),
            layout: &self.target_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
            ],
        });
        Target {
            compute,
            size,
            textures,
            views,
        }
    }

    /// Frustum-culls into the candidate list, then compacts the survivors into the sort's inputs.
    pub(crate) fn record(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        stuff: &OcclusionStuff,
        cull: &GpuCull,
        num_splats: u32,
        size: (u32, u32),
    ) {
        let mut target = stuff.target.borrow_mut();
        if target.as_ref().is_none_or(|t| t.size != size) {
            *target = Some(self.build_target(device, stuff, size));
        }
        let target = target.as_ref().unwrap();
        let groups = num_splats.div_ceil(WORKGROUP);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &target.compute, &[]);
            pass.set_bind_group(1, &target.textures, &[]);
            pass.set_pipeline(&self.reset);
            pass.dispatch_workgroups(DEPTH_BINS / WORKGROUP, 1, 1);
            pass.set_bind_group(0, &stuff.cull, &[]);
            pass.set_pipeline(&cull.init_pipeline);
            // Resets the draw arguments; the leading sentinel keys are overwritten.
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&cull.cull_pipeline);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_bind_group(0, &target.compute, &[]);
            pass.set_bind_group(1, &target.textures, &[]);
            pass.set_pipeline(&self.reject);
            pass.dispatch_workgroups(groups, 1, 1);
            if self.mode == Mode::Occlude {
                pass.set_pipeline(&self.slice_bins);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        if self.mode == Mode::Exact {
            return;
        }
        {
            let attachment = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion.occluders"),
                color_attachments: &[attachment(&target.views[0]), attachment(&target.views[1])],
                ..Default::default()
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &stuff.draw, &[]);
            pass.draw_indirect(&stuff.candidates.counters, 0);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_bind_group(0, &target.compute, &[]);
        pass.set_bind_group(1, &target.textures, &[]);
        pass.set_pipeline(&self.fine_tiles);
        pass.dispatch_workgroups(size.0.div_ceil(64), size.1.div_ceil(64), 1);
        pass.set_pipeline(&self.coarse_tiles);
        pass.dispatch_workgroups(size.0.div_ceil(512), size.1.div_ceil(512), 1);
        pass.set_pipeline(&self.occlude);
        pass.dispatch_workgroups(groups, 1, 1);
    }
}
