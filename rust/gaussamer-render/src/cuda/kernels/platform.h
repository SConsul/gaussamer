// Lets the kernels compile as CUDA and as plain C++, where tests run them on the CPU.
//
// Kernels are written as phases: EACH_THREAD runs its body once per thread of a
// block, and BARRIER separates phases. Values that outlive a phase go in SHARED
// arrays, or in PRIVATE variables read with OWN when each thread has its own.
// `continue` ends a thread's part in the phase.
#pragma once

typedef unsigned int u32;
typedef unsigned long long u64;

#define BLOCK_THREADS 256u

#ifdef __CUDACC__

#define FN static __device__ __forceinline__
#define SHARED __shared__
#define PRIVATE(type, name) type name
#define OWN(name) name
#define KERNEL(name) extern "C" __global__ void name(const Params p)
#define BLOCK_INDEX (blockIdx.x)
#define EACH_THREAD(t) for (u32 t = threadIdx.x, once_ = 1u; once_; once_ = 0u)
#define BARRIER() __syncthreads()

FN float bits_to_float(u32 bits) { return __uint_as_float(bits); }
FN u32 atomic_add(u32* at, u32 value) { return atomicAdd(at, value); }
FN u64 atomic_add(u64* at, u64 value) { return atomicAdd(at, value); }
FN u32 load_shared_word(const u32* at) { return *(const volatile u32*)at; }
FN void store_shared_word(u32* at, u32 value) { *(volatile u32*)at = value; }

#else

#include <math.h>
#include <string.h>

#define FN static inline
#define SHARED
#define PRIVATE(type, name) type name[BLOCK_THREADS]
#define OWN(name) name[t]
#define KERNEL(name) extern "C" void name(const Params& p, u32 block_)
#define BLOCK_INDEX (block_)
#define EACH_THREAD(t) for (u32 t = 0u; t < BLOCK_THREADS; ++t)
#define BARRIER() ((void)0)

FN float bits_to_float(u32 bits) {
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}
FN u32 atomic_add(u32* at, u32 value) { return __atomic_fetch_add(at, value, __ATOMIC_RELAXED); }
FN u64 atomic_add(u64* at, u64 value) { return __atomic_fetch_add(at, value, __ATOMIC_RELAXED); }
FN u32 load_shared_word(const u32* at) { return __atomic_load_n(at, __ATOMIC_RELAXED); }
FN void store_shared_word(u32* at, u32 value) { __atomic_store_n(at, value, __ATOMIC_RELAXED); }

#endif

FN u32 umin(u32 a, u32 b) { return a < b ? a : b; }
FN float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
