// CPU execution of MF-LBM-CUDA's own CUDA source, for the project's frozen reference (D09).
//
// The library's kernels use no shared memory, no __syncthreads, no atomics and no warp
// operations: every CUDA thread is independent. A launch is therefore executed exactly by
// running the kernel body once per (block, thread) index, which CPU_LAUNCH does. Device memory
// is host memory; copies are memcpy; __constant__ symbols are ordinary globals.
//
// Only the CUDA runtime symbols MF-LBM-CUDA uses at ad6073c are provided. Anything else fails
// to compile, by design.
#ifndef MF_CUDA_CPU_SHIM_H
#define MF_CUDA_CPU_SHIM_H

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdio>

#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline

struct uint3 { unsigned int x, y, z; };
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1) : x(a), y(b), z(c) {}
};

inline thread_local uint3 threadIdx{0, 0, 0};
inline thread_local uint3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim;
inline thread_local dim3 gridDim;

// Blocks are independent; they run in parallel on the host's threads (OpenMP), each block's
// threads in order. The result does not depend on that order (no thread reads what another
// thread of the same launch writes, as on the GPU).
#define CPU_LAUNCH(kernel, grid_, block_, ...)                                                   \
    do {                                                                                         \
        const dim3 mf_g_ = (grid_);                                                              \
        const dim3 mf_b_ = (block_);                                                             \
        const long long mf_nblocks_ = (long long)mf_g_.x * mf_g_.y * mf_g_.z;                    \
        _Pragma("omp parallel for schedule(static)")                                             \
        for (long long mf_bi_ = 0; mf_bi_ < mf_nblocks_; ++mf_bi_) {                             \
            gridDim = mf_g_;                                                                     \
            blockDim = mf_b_;                                                                    \
            blockIdx.x = (unsigned)(mf_bi_ % mf_g_.x);                                           \
            blockIdx.y = (unsigned)((mf_bi_ / mf_g_.x) % mf_g_.y);                               \
            blockIdx.z = (unsigned)(mf_bi_ / ((long long)mf_g_.x * mf_g_.y));                    \
            for (unsigned mf_tz_ = 0; mf_tz_ < mf_b_.z; ++mf_tz_)                                \
                for (unsigned mf_ty_ = 0; mf_ty_ < mf_b_.y; ++mf_ty_)                            \
                    for (unsigned mf_tx_ = 0; mf_tx_ < mf_b_.x; ++mf_tx_) {                      \
                        threadIdx.x = mf_tx_; threadIdx.y = mf_ty_; threadIdx.z = mf_tz_;        \
                        kernel(__VA_ARGS__);                                                     \
                    }                                                                            \
        }                                                                                        \
    } while (0)

typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1,
                      cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };

inline const char* cudaGetErrorString(cudaError_t) { return "cpu reference: no error"; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

template <class T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    *p = static_cast<T*>(std::calloc(n ? n : 1, 1));
    if (!*p) { std::fprintf(stderr, "cpu reference: out of memory (%zu bytes)\n", n); std::exit(2); }
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
template <class T>
inline cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n, size_t offset = 0,
                                      cudaMemcpyKind = cudaMemcpyHostToDevice) {
    std::memcpy(reinterpret_cast<char*>(&symbol) + offset, src, n);
    return cudaSuccess;
}

struct cudaDeviceProp {
    char name[256];
    int major, minor;
    size_t totalGlobalMem, sharedMemPerBlock, totalConstMem;
    int regsPerBlock, multiProcessorCount, clockRate, warpSize;
    int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3];
};
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::memset(p, 0, sizeof(*p));
    std::snprintf(p->name, sizeof(p->name), "CPU reference (no GPU)");
    p->warpSize = 1;
    return cudaSuccess;
}

#endif
