use std::sync::Arc;

use bytemuck::Pod;
use cudarc::driver::result::memset_d8_async;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use strum::IntoEnumIterator;

#[cfg(feature = "cuda-cpu")]
use super::cpu;
use super::params::{Counters, Params, Splat};
use crate::packing::GaussianGpu;

pub(super) const BLOCK_THREADS: u32 = 256;

const PTX: &str = include_str!("kernels/kernels.ptx");

#[derive(Clone, Copy, Debug, strum::EnumIter, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(super) enum Kernel {
    CountPairs,
    EmitPairs,
    FindTileRanges,
    Project,
    RadixCount,
    RadixScatter,
    Raster,
    ScanApply,
    ScanReduce,
}

pub(super) enum Device {
    #[cfg(feature = "cuda-cpu")]
    Cpu,
    Cuda(CudaDevice),
}

pub(super) struct CudaDevice {
    kernels: Vec<CudaFunction>,
    stream: Arc<CudaStream>,
}

pub(super) enum Buffer<T> {
    #[cfg(feature = "cuda-cpu")]
    Cpu(cpu::Memory<T>),
    Cuda(CudaSlice<T>),
}

// SAFETY: plain `repr(C)` data.
unsafe impl DeviceRepr for Counters {}
// SAFETY: as above.
unsafe impl DeviceRepr for GaussianGpu {}
// SAFETY: as above.
unsafe impl DeviceRepr for Params {}
// SAFETY: as above.
unsafe impl DeviceRepr for Splat {}

impl Device {
    /// Opens the first CUDA device.
    pub(super) fn cuda() -> Self {
        let context = CudaContext::new(0).unwrap();
        let module = context.load_module(Ptx::from(PTX)).unwrap();
        let kernels = Kernel::iter()
            .map(|kernel| module.load_function(kernel.into()).unwrap())
            .collect();
        Self::Cuda(CudaDevice {
            kernels,
            stream: context.default_stream(),
        })
    }

    pub(super) fn name(&self) -> String {
        match self {
            #[cfg(feature = "cuda-cpu")]
            Self::Cpu => "CPU".into(),
            Self::Cuda(CudaDevice { kernels: _, stream }) => stream.context().name().unwrap(),
        }
    }

    /// Allocates zeroed memory for at least one element.
    pub(super) fn alloc<T: Pod + DeviceRepr>(&self, len: usize) -> Buffer<T> {
        self.upload(&vec![T::zeroed(); len.max(1)])
    }

    pub(super) fn upload<T: Pod + DeviceRepr>(&self, data: &[T]) -> Buffer<T> {
        match self {
            #[cfg(feature = "cuda-cpu")]
            Self::Cpu => Buffer::Cpu(cpu::Memory::new(data)),
            Self::Cuda(CudaDevice { kernels: _, stream }) => {
                let slice = stream.clone_htod(data).unwrap();
                stream.synchronize().unwrap();
                Buffer::Cuda(slice)
            }
        }
    }

    pub(super) fn zero<T: Pod + DeviceRepr>(&self, buffer: &mut Buffer<T>) {
        match (self, buffer) {
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cpu(memory)) => memory.zero(),
            (Self::Cuda(CudaDevice { kernels: _, stream }), Buffer::Cuda(slice)) => {
                let bytes = slice.num_bytes();
                let (address, _guard) = slice.device_ptr_mut(stream);
                // SAFETY: the range is one live allocation of plain data.
                unsafe {
                    memset_d8_async(address, 0, bytes, stream.cu_stream()).unwrap();
                }
            }
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cuda(_)) | (Self::Cuda(_), Buffer::Cpu(_)) => {
                unreachable!()
            }
        }
    }

    /// Waits for the kernels launched so far and copies out the first `len` elements.
    pub(super) fn read<T: Pod + DeviceRepr>(&self, buffer: &Buffer<T>, len: usize) -> Vec<T> {
        match (self, buffer) {
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cpu(memory)) => memory.read(len),
            (Self::Cuda(CudaDevice { kernels: _, stream }), Buffer::Cuda(slice)) => {
                let data = stream.clone_dtoh(&slice.slice(..len)).unwrap();
                stream.synchronize().unwrap();
                data
            }
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cuda(_)) | (Self::Cuda(_), Buffer::Cpu(_)) => {
                unreachable!()
            }
        }
    }

    pub(super) fn address<T>(&self, buffer: &Buffer<T>) -> u64 {
        match (self, buffer) {
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cpu(memory)) => memory.address(),
            (Self::Cuda(CudaDevice { kernels: _, stream }), Buffer::Cuda(slice)) => {
                slice.device_ptr(stream).0
            }
            #[cfg(feature = "cuda-cpu")]
            (Self::Cpu, Buffer::Cuda(_)) | (Self::Cuda(_), Buffer::Cpu(_)) => {
                unreachable!()
            }
        }
    }

    pub(super) fn launch(&self, kernel: Kernel, blocks: u32, params: &Params) {
        assert!(blocks > 0);
        match self {
            #[cfg(feature = "cuda-cpu")]
            Self::Cpu => cpu::launch(kernel, blocks, params),
            Self::Cuda(CudaDevice { kernels, stream }) => {
                let config = LaunchConfig {
                    block_dim: (BLOCK_THREADS, 1, 1),
                    grid_dim: (blocks, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: the kernels take one `Params` by value, and the renderer sizes
                // the buffers it points to for the counts it holds.
                unsafe {
                    stream
                        .launch_builder(&kernels[kernel as usize])
                        .arg(params)
                        .launch(config)
                        .unwrap();
                }
            }
        }
    }
}
