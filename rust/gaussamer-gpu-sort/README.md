# gaussamer-gpu-sort

[![crates.io](https://img.shields.io/crates/v/gaussamer-gpu-sort.svg)](https://crates.io/crates/gaussamer-gpu-sort)
[![docs.rs](https://img.shields.io/docsrs/gaussamer-gpu-sort)](https://docs.rs/gaussamer-gpu-sort)

A radix sort for `(u32 key, u32 value)` pairs on [wgpu](https://wgpu.rs), made for depth-sorting gaussian splats.

It needs no subgroup operations and never spins on atomics. Sorts that do can deadlock on Apple GPUs, which don't guarantee that workgroups make progress independently.

```rust,no_run
use gaussamer_gpu_sort::GpuRadixSort;

fn sort(device: &wgpu::Device, queue: &wgpu::Queue, keys: &[u32], values: &[u32]) {
    let count = keys.len() as u32;
    let sorter = GpuRadixSort::new(device);
    let buffers = sorter.create_buffers(device, count, 4); // 4 passes sort all 32 bits

    queue.write_buffer(&buffers.keys_a, 0, bytemuck::cast_slice(keys));
    queue.write_buffer(&buffers.values_a, 0, bytemuck::cast_slice(values));

    let mut encoder = device.create_command_encoder(&Default::default());
    sorter.record_sort(&mut encoder, queue, &buffers, count);
    queue.submit([encoder.finish()]);
    // The sorted pairs are now in `keys_a` and `values_a`.
}
```

- Fewer passes sort only the low bytes, which is faster for short keys
- `record_sort_indirect` takes its size from the GPU, for use after a culling pass
- In the browser, request `SCATTER_WORKGROUP_STORAGE_BYTES` of workgroup storage, which is above WebGPU's default limit

Part of [Gaussamer](https://github.com/SConsul/gaussamer), a gaussian splat viewer and renderer.

## License

MIT or Apache-2.0, at your option.
