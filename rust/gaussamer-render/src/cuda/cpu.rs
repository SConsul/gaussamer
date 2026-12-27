//! Runs the kernels on the CPU, one block per task, to test them without an NVIDIA GPU.

use std::cell::UnsafeCell;

use bytemuck::Pod;
use rayon::prelude::*;

use super::device::Kernel;
use super::params::Params;

pub(super) struct Memory<T>(Box<[UnsafeCell<T>]>);

// SAFETY: only `launch` writes concurrently, under the kernels' own synchronization.
unsafe impl<T: Send> Send for Memory<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Memory<T> {}

impl<T: Pod> Memory<T> {
    pub(super) fn new(data: &[T]) -> Self {
        Self(data.iter().map(|&value| UnsafeCell::new(value)).collect())
    }

    pub(super) fn read(&self, len: usize) -> Vec<T> {
        // SAFETY: `launch` is synchronous, so nothing is writing.
        self.0[..len]
            .iter()
            .map(|cell| unsafe { *cell.get() })
            .collect()
    }

    pub(super) fn zero(&mut self) {
        for cell in &mut self.0 {
            *cell.get_mut() = T::zeroed();
        }
    }
}

impl<T> Memory<T> {
    pub(super) fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

type Block = unsafe extern "C" fn(&Params, u32);

unsafe extern "C" {
    fn count_pairs(params: &Params, block: u32);
    fn cull(params: &Params, block: u32);
    fn emit_pairs(params: &Params, block: u32);
    fn find_tile_ranges(params: &Params, block: u32);
    fn project(params: &Params, block: u32);
    fn radix_count(params: &Params, block: u32);
    fn radix_scatter(params: &Params, block: u32);
    fn raster(params: &Params, block: u32);
    fn scan_apply(params: &Params, block: u32);
    fn scan_reduce(params: &Params, block: u32);
}

pub(super) fn launch(kernel: Kernel, blocks: u32, params: &Params) {
    let run: Block = match kernel {
        Kernel::CountPairs => count_pairs,
        Kernel::Cull => cull,
        Kernel::EmitPairs => emit_pairs,
        Kernel::FindTileRanges => find_tile_ranges,
        Kernel::Project => project,
        Kernel::RadixCount => radix_count,
        Kernel::RadixScatter => radix_scatter,
        Kernel::Raster => raster,
        Kernel::ScanApply => scan_apply,
        Kernel::ScanReduce => scan_reduce,
    };
    // SAFETY: the same contract as a CUDA launch.
    (0..blocks)
        .into_par_iter()
        .for_each(|block| unsafe { run(params, block) });
}
