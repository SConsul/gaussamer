#![doc = include_str!("../README.md")]
//!
//! # Algorithm
//!
//! Up-to-4-pass 8-bit LSD radix sort for `(u32 key, u32 value)` pairs, designed
//! for gaussian-splat depth sort. The pass count (chosen per `SortBuffers` via
//! [`GpuRadixSort::create_buffers`]) sets how many low key bytes are ordered: 4
//! sorts the full 32-bit key, fewer passes order only the low bytes.
//!
//! Native wgpu radix sorts in the wild (notably web-splat's `wgpu_sort`) rely
//! on a decoupled-lookback prefix scan inside the scatter pass — concurrent
//! workgroups spin on `atomicLoad` waiting for prior workgroups to publish
//! their partition sum. That requires inter-workgroup forward-progress, which
//! Vulkan / D3D12 usually provide but Apple Metal does not, so those sorts
//! deadlock on M-series hardware. This implementation uses dispatch
//! boundaries as the only synchronization between phases, with no subgroup
//! ops and no atomic-spinloops, so it runs everywhere wgpu does.
//!
//! See `shaders/radix_sort.wgsl` for the per-phase algorithm.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Keys per workgroup; also the granularity of `SortBuffers::capacity`.
/// Synced with `BLOCK_KEYS` in the WGSL.
pub const BLOCK_KEYS: u32 = 2048;

/// Workgroup (shared) storage the `scatter` pass declares, in bytes: three
/// `BLOCK_KEYS`-sized u32 arrays (keys/values/bit_scan) plus the per-thread and
/// per-bin scratch. Exceeds WebGPU's default 16 KiB `maxComputeWorkgroupStorageSize`,
/// so a wasm device must request at least this much or the scatter pipeline is
/// invalid. Callers gate the GPU-sort path on the adapter offering it.
pub const SCATTER_WORKGROUP_STORAGE_BYTES: u32 = 3 * BLOCK_KEYS * 4 + 3 * 256 * 4 + 16;

/// GPU-timestamp span across a whole [`GpuRadixSort::record_sort_indirect`]
/// call: `begin_index` is written at the start of the first pass, `end_index`
/// at the end of the last pass. The query set is owned by the caller.
pub struct SortTimestamps<'a> {
    pub query_set: &'a wgpu::QuerySet,
    pub begin_index: u32,
    pub end_index: u32,
}

const BIN_COUNT: u32 = 256;
const NUM_PASSES: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    num_keys: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

pub struct GpuRadixSort {
    histogram_pipelines: [wgpu::ComputePipeline; NUM_PASSES as usize],
    block_scan_pipeline: wgpu::ComputePipeline,
    bin_scan_pipeline: wgpu::ComputePipeline,
    scatter_pipelines: [wgpu::ComputePipeline; NUM_PASSES as usize],
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Per-scene GPU buffers + bind groups needed to sort up to `capacity` keys.
/// `keys_a` and `values_a` are the entry+exit buffers: callers upload the
/// unsorted (keys, values) into them, call `record_sort`, and the sorted
/// output lands back in the same buffers. An even `num_passes` keeps the
/// ping-pong count even so the result naturally lands in the A buffers; an
/// odd `num_passes` finishes in the B buffers, and `record_sort` copies B→A.
pub struct SortBuffers {
    pub keys_a: wgpu::Buffer,
    pub values_a: wgpu::Buffer,
    capacity: u32,
    /// Radix passes to run = low key bytes to order (1..=[`NUM_PASSES`]). 4
    /// sorts the full 32-bit key; fewer passes order only the low bytes,
    /// trading key precision for a cheaper sort.
    num_passes: u32,
    // keys_b/values_b are the ping-pong scratch: referenced by the bind groups
    // and, for an odd `num_passes`, the B→A copy target-source. The remaining
    // buffers are bind-group-only; kept owned so they stay live.
    keys_b: wgpu::Buffer,
    values_b: wgpu::Buffer,
    _block_hist: wgpu::Buffer,
    _bin_totals: wgpu::Buffer,
    _bin_offsets: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    bind_group_a2b: wgpu::BindGroup,
    bind_group_b2a: wgpu::BindGroup,
}

impl SortBuffers {
    /// Max keys the buffers can hold. Always a multiple of [`BLOCK_KEYS`].
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The (num_keys, num_blocks) uniforms read by the sort shaders. Exposed
    /// so an external compute pass (e.g. GPU cull) can write the per-frame
    /// values directly via a storage binding instead of going through
    /// `queue.write_buffer`. See [`Uniforms`] for the layout.
    pub const fn uniforms_buffer(&self) -> &wgpu::Buffer {
        &self.uniforms
    }
}

/// On-GPU layout of the sort uniforms. External writers (e.g. GPU cull)
/// should match this exactly. `num_blocks` must equal
/// `ceil(num_keys / BLOCK_KEYS)`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct UniformsLayout {
    pub num_keys: u32,
    pub num_blocks: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl GpuRadixSort {
    pub fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = build_bind_group_layout(device);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussamer-gpu-sort pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussamer-gpu-sort radix"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/radix_sort.wgsl").into()),
        });

        // `constants` must be empty for entry points that don't reference
        // SHIFT (block_scan, bin_scan): Safari 26's WebGPU rejects a
        // pipeline whose override constants aren't used by its entry point
        // ("Compute library failed creation"), which invalidates every
        // command buffer touching the sort and blanks the whole frame.
        let make_pipeline = |entry: &'static str, shift: Option<u32>| {
            let label = match shift {
                Some(shift) => format!("{entry}@shift{shift}"),
                None => entry.to_string(),
            };
            let constants: &[(&str, f64)] = match shift {
                Some(shift) => &[("SHIFT", shift as f64)],
                None => &[],
            };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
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

        let histogram_pipelines = [
            make_pipeline("histogram", Some(0)),
            make_pipeline("histogram", Some(8)),
            make_pipeline("histogram", Some(16)),
            make_pipeline("histogram", Some(24)),
        ];
        let scatter_pipelines = [
            make_pipeline("scatter", Some(0)),
            make_pipeline("scatter", Some(8)),
            make_pipeline("scatter", Some(16)),
            make_pipeline("scatter", Some(24)),
        ];
        let block_scan_pipeline = make_pipeline("block_scan", None);
        let bin_scan_pipeline = make_pipeline("bin_scan", None);

        Self {
            histogram_pipelines,
            block_scan_pipeline,
            bin_scan_pipeline,
            scatter_pipelines,
            bind_group_layout,
        }
    }

    /// Allocate buffers + bind groups sized for up to `num_keys` keys, sorting
    /// the low `num_passes` bytes of each key. The actual storage rounds up to
    /// the next multiple of [`BLOCK_KEYS`].
    pub fn create_buffers(
        &self,
        device: &wgpu::Device,
        num_keys: u32,
        num_passes: u32,
    ) -> SortBuffers {
        assert!((1..=NUM_PASSES).contains(&num_passes));
        let num_blocks = num_keys.div_ceil(BLOCK_KEYS).max(1);
        let capacity = num_blocks * BLOCK_KEYS;

        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let mk = |label: &str, len_u32: u32, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (len_u32 as u64) * 4,
                usage,
                mapped_at_creation: false,
            })
        };

        let keys_a = mk("gaussamer-gpu-sort keys_a", capacity, storage_usage);
        let keys_b = mk("gaussamer-gpu-sort keys_b", capacity, storage_usage);
        let values_a = mk("gaussamer-gpu-sort values_a", capacity, storage_usage);
        let values_b = mk("gaussamer-gpu-sort values_b", capacity, storage_usage);
        let block_hist = mk(
            "gaussamer-gpu-sort block_hist",
            num_blocks * BIN_COUNT,
            wgpu::BufferUsages::STORAGE,
        );
        let bin_totals = mk(
            "gaussamer-gpu-sort bin_totals",
            BIN_COUNT,
            wgpu::BufferUsages::STORAGE,
        );
        let bin_offsets = mk(
            "gaussamer-gpu-sort bin_offsets",
            BIN_COUNT,
            wgpu::BufferUsages::STORAGE,
        );

        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaussamer-gpu-sort uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                num_keys,
                num_blocks,
                _pad0: 0,
                _pad1: 0,
            }),
            // STORAGE (not UNIFORM) so the cull pass can write into it. The
            // sort shader reads it via `var<storage, read>`.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let make_bg = |label: &str,
                       keys_in: &wgpu::Buffer,
                       keys_out: &wgpu::Buffer,
                       values_in: &wgpu::Buffer,
                       values_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: keys_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: keys_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: values_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: values_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: block_hist.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: bin_totals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: bin_offsets.as_entire_binding(),
                    },
                ],
            })
        };

        let bind_group_a2b = make_bg(
            "gaussamer-gpu-sort bg a2b",
            &keys_a,
            &keys_b,
            &values_a,
            &values_b,
        );
        let bind_group_b2a = make_bg(
            "gaussamer-gpu-sort bg b2a",
            &keys_b,
            &keys_a,
            &values_b,
            &values_a,
        );

        SortBuffers {
            keys_a,
            values_a,
            capacity,
            num_passes,
            keys_b,
            values_b,
            _block_hist: block_hist,
            _bin_totals: bin_totals,
            _bin_offsets: bin_offsets,
            uniforms,
            bind_group_a2b,
            bind_group_b2a,
        }
    }

    /// Record the sort over `buffers.num_passes` LSD passes. Caller must upload
    /// unsorted `keys` / `values` into `buffers.keys_a` / `buffers.values_a`
    /// (via `queue.write_buffer`) before calling — and submit the encoder
    /// afterwards. After submit, sorted output lives back in `keys_a` /
    /// `values_a` (an odd pass count lands in B, so a B→A copy is appended).
    pub fn record_sort(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        buffers: &SortBuffers,
        num_keys: u32,
    ) {
        assert!(
            num_keys <= buffers.capacity,
            "num_keys {} > buffer capacity {}",
            num_keys,
            buffers.capacity
        );
        let num_blocks = num_keys.div_ceil(BLOCK_KEYS).max(1);
        queue.write_buffer(
            &buffers.uniforms,
            0,
            bytemuck::bytes_of(&Uniforms {
                num_keys,
                num_blocks,
                _pad0: 0,
                _pad1: 0,
            }),
        );

        for pass in 0..buffers.num_passes as usize {
            let bg = if pass % 2 == 0 {
                &buffers.bind_group_a2b
            } else {
                &buffers.bind_group_b2a
            };

            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussamer-gpu-sort pass"),
                timestamp_writes: None,
            });
            cp.set_bind_group(0, bg, &[]);

            cp.set_pipeline(&self.histogram_pipelines[pass]);
            cp.dispatch_workgroups(num_blocks, 1, 1);

            cp.set_pipeline(&self.block_scan_pipeline);
            cp.dispatch_workgroups(BIN_COUNT, 1, 1);

            cp.set_pipeline(&self.bin_scan_pipeline);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.scatter_pipelines[pass]);
            cp.dispatch_workgroups(num_blocks, 1, 1);
        }
        self.record_odd_pass_fixup(encoder, buffers);
    }

    /// After an odd number of passes the sorted result sits in the B buffers;
    /// copy it back to the A (entry+exit) buffers so callers always read A.
    /// No-op for an even pass count.
    fn record_odd_pass_fixup(&self, encoder: &mut wgpu::CommandEncoder, buffers: &SortBuffers) {
        if buffers.num_passes.is_multiple_of(2) {
            return;
        }
        let bytes = (buffers.capacity as u64) * 4;
        encoder.copy_buffer_to_buffer(&buffers.keys_b, 0, &buffers.keys_a, 0, bytes);
        encoder.copy_buffer_to_buffer(&buffers.values_b, 0, &buffers.values_a, 0, bytes);
    }

    /// Record the sort over `buffers.num_passes` passes with the per-pass
    /// workgroup count taken from a
    /// GPU buffer instead of a CPU-known constant. Used by the GPU cull path:
    /// the cull pass writes the actual visible count into `buffers.uniforms`
    /// and the dispatch dimensions `[num_blocks, 1, 1]` into
    /// `dispatch_buf @ dispatch_offset`. The sort then runs over exactly the
    /// visible range instead of the full buffer capacity.
    ///
    /// `dispatch_buf` must have `BufferUsages::INDIRECT | STORAGE` and hold
    /// three contiguous `u32`s `(workgroups_x, workgroups_y, workgroups_z)`
    /// at `dispatch_offset`. `workgroups_x` is the `num_blocks` shared by the
    /// histogram and scatter passes; `y` and `z` must be 1.
    pub fn record_sort_indirect(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &SortBuffers,
        dispatch_buf: &wgpu::Buffer,
        dispatch_offset: u64,
        timestamps: Option<SortTimestamps<'_>>,
    ) {
        let num_passes = buffers.num_passes as usize;
        for pass in 0..num_passes {
            let bg = if pass % 2 == 0 {
                &buffers.bind_group_a2b
            } else {
                &buffers.bind_group_b2a
            };

            let timestamp_writes = timestamps
                .as_ref()
                .filter(|_| pass == 0 || pass == num_passes - 1)
                .map(|ts| wgpu::ComputePassTimestampWrites {
                    query_set: ts.query_set,
                    beginning_of_pass_write_index: (pass == 0).then_some(ts.begin_index),
                    end_of_pass_write_index: (pass == num_passes - 1).then_some(ts.end_index),
                });
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussamer-gpu-sort pass (indirect)"),
                timestamp_writes,
            });
            cp.set_bind_group(0, bg, &[]);

            cp.set_pipeline(&self.histogram_pipelines[pass]);
            cp.dispatch_workgroups_indirect(dispatch_buf, dispatch_offset);

            cp.set_pipeline(&self.block_scan_pipeline);
            cp.dispatch_workgroups(BIN_COUNT, 1, 1);

            cp.set_pipeline(&self.bin_scan_pipeline);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.scatter_pipelines[pass]);
            cp.dispatch_workgroups_indirect(dispatch_buf, dispatch_offset);
        }
        self.record_odd_pass_fixup(encoder, buffers);
    }
}

fn build_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussamer-gpu-sort bind group layout"),
        entries: &[
            // Uniforms is read-only storage (not uniform) so external compute
            // passes — e.g. the renderer's GPU cull — can write num_keys /
            // num_blocks on the GPU timeline; `record_sort_indirect` then
            // reads them via indirect-dispatched histogram + scatter.
            storage(0, true),  // uniforms
            storage(1, true),  // keys_in
            storage(2, false), // keys_out
            storage(3, true),  // values_in
            storage(4, false), // values_out
            storage(5, false), // block_hist
            storage(6, false), // bin_totals
            storage(7, false), // bin_offsets
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .unwrap();
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .unwrap()
    }

    fn read_back(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        len: u32,
    ) -> Vec<u32> {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (len as u64) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &readback, 0, (len as u64) * 4);
        let idx = queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().unwrap();
        let out: Vec<u32> = bytemuck::cast_slice(&bytes).to_vec();
        drop(bytes);
        readback.unmap();
        out
    }

    fn run_sort(keys: &[u32], values: &[u32]) -> (Vec<u32>, Vec<u32>) {
        run_sort_passes(keys, values, NUM_PASSES)
    }

    fn run_sort_passes(keys: &[u32], values: &[u32], num_passes: u32) -> (Vec<u32>, Vec<u32>) {
        assert_eq!(keys.len(), values.len());
        let (device, queue) = make_device();
        let sorter = GpuRadixSort::new(&device);
        let bufs = sorter.create_buffers(&device, keys.len() as u32, num_passes);

        queue.write_buffer(&bufs.keys_a, 0, bytemuck::cast_slice(keys));
        queue.write_buffer(&bufs.values_a, 0, bytemuck::cast_slice(values));

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        sorter.record_sort(&mut enc, &queue, &bufs, keys.len() as u32);
        let idx = queue.submit([enc.finish()]);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            })
            .unwrap();

        let out_keys = read_back(&device, &queue, &bufs.keys_a, keys.len() as u32);
        let out_values = read_back(&device, &queue, &bufs.values_a, keys.len() as u32);
        (out_keys, out_values)
    }

    #[test]
    fn sort_reverse_small() {
        let n: u32 = 100;
        let keys: Vec<u32> = (0..n).rev().collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort(&keys, &values);
        let expected_keys: Vec<u32> = (0..n).collect();
        let expected_values: Vec<u32> = (0..n).rev().collect();
        assert_eq!(out_keys, expected_keys);
        assert_eq!(out_values, expected_values);
    }

    #[test]
    fn sort_reverse_block_boundary() {
        // Cross the BLOCK_KEYS=2048 boundary and a partial trailing block.
        let n: u32 = 5000;
        let keys: Vec<u32> = (0..n).rev().collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort(&keys, &values);
        let expected_keys: Vec<u32> = (0..n).collect();
        let expected_values: Vec<u32> = (0..n).rev().collect();
        assert_eq!(out_keys, expected_keys);
        assert_eq!(out_values, expected_values);
    }

    #[test]
    fn sort_random_with_dupes() {
        // Stable-sort check: repeated keys must keep their relative order.
        let raw = [5u32, 1, 5, 3, 1, 9, 5, 0, 3, 1];
        let keys: Vec<u32> = raw.to_vec();
        let values: Vec<u32> = (0..raw.len() as u32).collect();
        let (out_keys, out_values) = run_sort(&keys, &values);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    #[test]
    fn sort_large_realistic_size() {
        // Matches a small splat scene size — exercises many blocks and tests
        // that the per-bin block-scan handles non-trivial num_blocks.
        let n: u32 = 50_000;
        let mut rng_state: u32 = 0xC0FFEE_u32;
        let mut next = || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            rng_state
        };
        let keys: Vec<u32> = (0..n).map(|_| next()).collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort(&keys, &values);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    #[test]
    fn sort_many_blocks_chunked_block_scan() {
        // 6M keys ≈ 3000 blocks, well above the 256-element chunk size used
        // inside block_scan — exercises the multi-chunk running-offset path.
        let n: u32 = 6_000_000;
        let mut rng_state: u32 = 0xDEADBEEF_u32;
        let mut next = || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            rng_state
        };
        let keys: Vec<u32> = (0..n).map(|_| next()).collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort(&keys, &values);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    // ---- 16-bit / 2-pass mode. Only the low 16 bits of each key are ordered,
    // so all test keys stay within [0, 0xFFFF] and the reference is a *stable*
    // sort by the 16-bit key. 2 passes keep the ping-pong even → output in A.
    // Exercises the sub-32-bit `num_passes` parameterization.

    #[test]
    fn sort_reverse_small_16bit() {
        let n: u32 = 100;
        let keys: Vec<u32> = (0..n).rev().collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 2);
        let expected_keys: Vec<u32> = (0..n).collect();
        let expected_values: Vec<u32> = (0..n).rev().collect();
        assert_eq!(out_keys, expected_keys);
        assert_eq!(out_values, expected_values);
    }

    #[test]
    fn sort_reverse_block_boundary_16bit() {
        // n=5000 crosses the BLOCK_KEYS=2048 boundary; keys < 0xFFFF.
        let n: u32 = 5000;
        let keys: Vec<u32> = (0..n).rev().collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 2);
        let expected_keys: Vec<u32> = (0..n).collect();
        let expected_values: Vec<u32> = (0..n).rev().collect();
        assert_eq!(out_keys, expected_keys);
        assert_eq!(out_values, expected_values);
    }

    #[test]
    fn sort_random_with_dupes_16bit() {
        // Stability: equal 16-bit keys keep their input order.
        let raw = [5u32, 1, 5, 3, 1, 9, 5, 0, 3, 1];
        let keys: Vec<u32> = raw.to_vec();
        let values: Vec<u32> = (0..raw.len() as u32).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 2);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    #[test]
    fn sort_large_realistic_size_16bit() {
        // 50k keys masked to 16 bits → heavy tie density; stability must hold.
        let n: u32 = 50_000;
        let mut rng_state: u32 = 0xC0FFEE_u32;
        let mut next = || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            rng_state
        };
        let keys: Vec<u32> = (0..n).map(|_| next() & 0xFFFF).collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 2);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    #[test]
    fn sort_large_realistic_size_24bit_3pass() {
        // Odd pass count: result lands in B and record_sort copies it to A.
        // Keys masked to 24 bits → 3 passes order them exactly.
        let n: u32 = 50_000;
        let mut rng_state: u32 = 0x1234_5678_u32;
        let mut next = || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            rng_state
        };
        let keys: Vec<u32> = (0..n).map(|_| next() & 0xFF_FFFF).collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 3);

        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }

    // ---- Packed depth+index / 4-pass mode: the renderer's depth-sort key is
    // `(depth16 << 16) | (idx & 0xFFFF)`, sorted over all 4 passes. Heavy
    // depth16 collisions (many splats clamp to the same end bucket) are broken
    // by the index in the low bits, giving a *total* order over the 32-bit key.
    // The point of the fix: the result must not depend on input order (the GPU
    // cull path fills the input in a per-frame `atomicAdd` race), so feeding a
    // scrambled input must still land in the unique total order.

    #[test]
    fn sort_packed_depth_index_4pass() {
        let n: u32 = 50_000;
        let mut rng_state: u32 = 0x5EED_1234_u32;
        let mut next = || {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            rng_state
        };
        // Collapse depth into 4 buckets so most keys tie on depth16 — mirrors
        // sutro's background splats piling into the clamp end bucket.
        let keys: Vec<u32> = (0..n)
            .map(|idx| ((next() % 4) << 16) | (idx & 0xFFFF))
            .collect();
        let values: Vec<u32> = (0..n).collect();
        let (out_keys, out_values) = run_sort_passes(&keys, &values, 4);

        // Total order over the full 32-bit key: input order is irrelevant, so
        // an unstable reference sort must match exactly.
        let mut paired: Vec<(u32, u32)> =
            keys.iter().copied().zip(values.iter().copied()).collect();
        paired.sort_unstable_by_key(|&(k, _)| k);
        let (exp_keys, exp_values): (Vec<u32>, Vec<u32>) = paired.into_iter().unzip();

        assert_eq!(out_keys, exp_keys);
        assert_eq!(out_values, exp_values);
    }
}
