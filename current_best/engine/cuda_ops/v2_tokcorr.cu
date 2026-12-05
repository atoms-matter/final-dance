#ifdef GEOLOC_SHIM
#include <cstring>
#include "cpu_shim.h"
static inline float v2t_h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
static inline unsigned v2t_f2u(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static inline float v2t_u2f(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
#else
__device__ __forceinline__ float v2t_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned v2t_f2u(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float v2t_u2f(unsigned u) { return __uint_as_float(u); }
#endif

#define KERNEL extern "C" __global__
typedef unsigned long long u64;

#ifndef NMAXC
#define NMAXC 2304
#endif
#ifndef MAXT
#define MAXT 512
#endif

__device__ __forceinline__ unsigned f2key(float f) {
    const unsigned u = v2t_f2u(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key2f(unsigned k) { return v2t_u2f((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

__device__ __forceinline__ int block_sum_i(int v, int* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const int r = red[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_sum_f(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

template <class LOAD>
__device__ __forceinline__ void rerank_body(const float* __restrict__ P, const float* __restrict__ m, LOAD Mat, const int* __restrict__ ys,
                                            const int* __restrict__ xs, float* __restrict__ out, int C, int n, int H, int W, int pad, float q,
                                            unsigned* keys, int* redi, float* redf) {
    const int spot = blockIdx.x, tid = threadIdx.x, bd = blockDim.x, nn = n * n;
    const int r0 = ys[spot] - pad, c0 = xs[spot] - pad;
    const u64 HW = (u64)H * W;
    int nvalid = 0;
    for (int p = tid; p < nn; p += bd) {
        unsigned key = 0;
        if (m[p] > 0.f) {
            ++nvalid;
            const int y = r0 + p / n, x = c0 + p % n;
            float s = 0.f;
            if (y >= 0 && y < H && x >= 0 && x < W) {
                const u64 mo = (u64)y * W + x;
                for (int c = 0; c < C; ++c) s = fmaf(__ldg(P + (u64)c * nn + p), Mat(c * HW + mo), s);
            }
            key = f2key(s);
        }
        keys[p] = key;
    }
    __syncthreads();
    nvalid = block_sum_i(nvalid, redi);
    if (nvalid == 0) {
        if (tid == 0) out[spot] = 0.f;
        return;
    }
    int k = (int)((double)q * (double)nvalid);
    if (k < 1) k = 1;
    if (k > nvalid) k = nvalid;

    unsigned T = 0;
    for (int b = 31; b >= 0; --b) {
        const unsigned cand = T | (1u << b);
        int cnt = 0;
        for (int p = tid; p < nn; p += bd) cnt += keys[p] >= cand;
        if (block_sum_i(cnt, redi) >= k) T = cand;
    }
    int above = 0;
    float sum = 0.f;
    for (int p = tid; p < nn; p += bd) {
        const unsigned key = keys[p];
        if (key > T) {
            ++above;
            sum += key2f(key);
        }
    }
    above = block_sum_i(above, redi);
    sum = block_sum_f(sum, redf);
    if (tid == 0) out[spot] = (sum + (float)(k - above) * key2f(T)) / (float)k;
}

struct LoadF32 {
    const float* M;
    __device__ __forceinline__ float operator()(u64 i) const { return __ldg(M + i); }
};
struct LoadF16 {
    const unsigned short* M;
    __device__ __forceinline__ float operator()(u64 i) const { return v2t_h2f(M[i]); }
};

KERNEL void rerank_robust_kernel(const float* P, const float* m, const float* M, const int* ys, const int* xs, float* out, int C, int n, int H,
                                 int W, int pad, float q) {
    __shared__ unsigned keys[NMAXC];
    __shared__ int redi[MAXT];
    __shared__ float redf[MAXT];
    LoadF32 L{M};
    rerank_body(P, m, L, ys, xs, out, C, n, H, W, pad, q, keys, redi, redf);
}
KERNEL void rerank_robust_kernel_f16(const float* P, const float* m, const unsigned short* M, const int* ys, const int* xs, float* out, int C,
                                     int n, int H, int W, int pad, float q) {
    __shared__ unsigned keys[NMAXC];
    __shared__ int redi[MAXT];
    __shared__ float redf[MAXT];
    LoadF16 L{M};
    rerank_body(P, m, L, ys, xs, out, C, n, H, W, pad, q, keys, redi, redf);
}
