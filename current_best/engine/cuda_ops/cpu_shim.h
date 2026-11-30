// Runs geoloc_kernels.cu on a CPU, for tests only (tests/check_kernels.py): every thread of a block is a std::thread, __syncthreads is a
// barrier, and blocks run one after another, so __shared__ arrays can be plain statics. Slow: meant for small inputs. It checks the kernels'
// indexing, halos, reductions and float operations against the original torch code on a machine without CUDA; it says nothing about speed.
#pragma once
#include <barrier>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <thread>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct float2 {
    float x, y;
};
inline thread_local dim3 threadIdx;
inline dim3 blockIdx, blockDim, gridDim;
inline std::barrier<>* shim_barrier = nullptr;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
inline void __syncthreads() { shim_barrier->arrive_and_wait(); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
template <class T> inline T __ldg(const T* p) { return *p; }
typedef _Float16 __half;
inline float __half2float(__half h) { return (float)h; }

template <class F> void shim_launch(dim3 grid, dim3 block, F body) {
    gridDim = grid;
    blockDim = block;
    const unsigned nt = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                blockIdx = dim3(bx, by, bz);
                std::barrier<> bar(nt);
                shim_barrier = &bar;
                std::vector<std::thread> ts;
                ts.reserve(nt);
                for (unsigned t = 0; t < nt; ++t)
                    ts.emplace_back([&, t] {
                        threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
                        body();
                    });
                for (auto& th : ts) th.join();
            }
}

#define LAUNCH(kernel, grid, block, ...) shim_launch(grid, block, [&] { kernel(__VA_ARGS__); })
