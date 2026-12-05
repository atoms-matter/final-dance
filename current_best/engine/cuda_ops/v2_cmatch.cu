#ifdef GEOLOC_SHIM
#include <cmath>
#include <cstring>
#include "cpu_shim.h"
#define CM_NEG_INF (-INFINITY)
static inline float cm_h2f(unsigned short h) { _Float16 x; std::memcpy(&x, &h, 2); return (float)x; }
static inline unsigned cm_f2u(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static inline float cm_u2f(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
#else
#define CM_NEG_INF (-__int_as_float(0x7f800000))
__device__ __forceinline__ float cm_h2f(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ unsigned cm_f2u(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float cm_u2f(unsigned u) { return __uint_as_float(u); }
#endif

#define KERNEL extern "C" __global__
#define CM_T 256
typedef unsigned long long cm_u64;

__device__ __forceinline__ float cm_q16(float f) {
    const unsigned x = cm_f2u(f), sign = x & 0x80000000u;
    unsigned ax = x ^ sign;
    if (ax >= 0x477ff000u) return ax > 0x7f800000u ? f : cm_u2f(sign | 0x7f800000u);
    if (ax < 0x38800000u) {
        const float r = rintf(cm_u2f(ax) * 16777216.0f) * 5.9604644775390625e-8f;
        return cm_u2f(sign | cm_f2u(r));
    }
    ax += 0xfffu + ((ax >> 13) & 1u);
    return cm_u2f(sign | (ax & 0xffffe000u));
}

__device__ __forceinline__ float cm_s(const unsigned short* M, cm_u64 k, float invT) { return cm_q16(cm_h2f(M[k]) * invT); }
__device__ __forceinline__ float cm_s(const float* M, cm_u64 k, float invT) { return M[k] * invT; }

template <typename T> __device__ __forceinline__ void cm_row_stats_impl(const T* __restrict__ M, int C, float invT, float* __restrict__ rm,
                                                                        float* __restrict__ rs, float* __restrict__ rb) {
    __shared__ float red[CM_T];
    const int r = blockIdx.x, t = threadIdx.x;
    const cm_u64 o = (cm_u64)r * C;
    float m = CM_NEG_INF;
    for (int j = t; j < C; j += CM_T) m = fmaxf(m, cm_s(M, o + j, invT));
    red[t] = m;
    __syncthreads();
    for (int k = CM_T / 2; k > 0; k >>= 1) {
        if (t < k) red[t] = fmaxf(red[t], red[t + k]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float a = 0.0f;
    for (int j = t; j < C; j += CM_T) a += expf(cm_s(M, o + j, invT) - m);
    red[t] = a;
    __syncthreads();
    for (int k = CM_T / 2; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    if (t == 0) {
        rm[r] = m;
        rs[r] = red[0];
        rb[r] = m + logf(red[0]);
    }
}

template <typename T> __device__ __forceinline__ void cm_col_part_impl(const T* __restrict__ M, int L, int C, int per, float invT,
                                                                       float* __restrict__ pm, float* __restrict__ ps) {
    const int j = blockIdx.x * CM_T + threadIdx.x, ch = blockIdx.y;
    if (j >= C) return;
    const int i0 = ch * per, i1 = i0 + per < L ? i0 + per : L;
    float m = CM_NEG_INF, s = 0.0f;
    for (int i = i0; i < i1; ++i) {
        const float x = cm_s(M, (cm_u64)i * C + j, invT);
        if (x > m) {
            s = s * expf(m - x) + 1.0f;
            m = x;
        } else {
            s += expf(x - m);
        }
    }
    pm[(cm_u64)ch * C + j] = m;
    ps[(cm_u64)ch * C + j] = s;
}

KERNEL void cm_col_merge(const float* __restrict__ pm, const float* __restrict__ ps, int nch, int C, float* __restrict__ cm,
                         float* __restrict__ cs, float* __restrict__ cb) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < C; j += gridDim.x * blockDim.x) {
        float m = CM_NEG_INF;
        for (int c = 0; c < nch; ++c) m = fmaxf(m, pm[(cm_u64)c * C + j]);
        float s = 0.0f;
        for (int c = 0; c < nch; ++c) {
            const float pc = pm[(cm_u64)c * C + j];
            if (pc != CM_NEG_INF) s += ps[(cm_u64)c * C + j] * expf(pc - m);
        }
        cm[j] = m;
        cs[j] = s;
        cb[j] = m + logf(s);
    }
}

template <typename T> __device__ __forceinline__ void cm_row_arg_impl(const T* __restrict__ M, int C, float invT, const float* __restrict__ rm,
                                                                      const float* __restrict__ rs, const float* __restrict__ cm,
                                                                      const float* __restrict__ cs, const float* __restrict__ cb,
                                                                      float* __restrict__ best, int* __restrict__ arg) {
    __shared__ float rv[CM_T];
    __shared__ int ri[CM_T];
    const int r = blockIdx.x, t = threadIdx.x;
    const cm_u64 o = (cm_u64)r * C;
    float bv = CM_NEG_INF;
    int bi = C;
    for (int j = t; j < C; j += CM_T) {
        const float v = 2.0f * cm_s(M, o + j, invT) - cb[j];
        if (v > bv) {
            bv = v;
            bi = j;
        }
    }
    rv[t] = bv;
    ri[t] = bi;
    __syncthreads();
    for (int k = CM_T / 2; k > 0; k >>= 1) {
        if (t < k && (rv[t + k] > rv[t] || (rv[t + k] == rv[t] && ri[t + k] < ri[t]))) {
            rv[t] = rv[t + k];
            ri[t] = ri[t + k];
        }
        __syncthreads();
    }
    if (t == 0) {
        const int j = ri[0] < C ? ri[0] : 0;
        const float x = cm_s(M, o + j, invT);
        best[r] = (expf(x - rm[r]) / rs[r]) * (expf(x - cm[j]) / cs[j]);
        arg[r] = j;
    }
}

template <typename T> __device__ __forceinline__ void cm_col_arg_impl(const T* __restrict__ M, int L, int C, int per, float invT,
                                                                      const float* __restrict__ rb, float* __restrict__ pv, int* __restrict__ pi) {
    const int j = blockIdx.x * CM_T + threadIdx.x, ch = blockIdx.y;
    if (j >= C) return;
    const int i0 = ch * per, i1 = i0 + per < L ? i0 + per : L;
    float bv = CM_NEG_INF;
    int bi = L;
    for (int i = i0; i < i1; ++i) {
        const float v = 2.0f * cm_s(M, (cm_u64)i * C + j, invT) - rb[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    pv[(cm_u64)ch * C + j] = bv;
    pi[(cm_u64)ch * C + j] = bi;
}

KERNEL void cm_finalize(const float* __restrict__ best, const int* __restrict__ arg, const float* __restrict__ pv, const int* __restrict__ pi,
                        int nch, int L, int C, float thr, int bd, int h0, int w0, int h1, int w1, unsigned char* __restrict__ valid) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < L; i += gridDim.x * blockDim.x) {
        const int j = arg[i];
        float cv = CM_NEG_INF;
        int ci = L;
        for (int c = 0; c < nch; ++c) {
            const float v = pv[(cm_u64)c * C + j];
            if (v > cv) {
                cv = v;
                ci = pi[(cm_u64)c * C + j];
            }
        }
        bool ok = ci == i && best[i] > thr;
        if (bd > 0) {
            const int a = i / w0, b = i % w0, e = j / w1, f = j % w1;
            ok = ok && a >= bd && a < h0 - bd && b >= bd && b < w0 - bd && e >= bd && e < h1 - bd && f >= bd && f < w1 - bd;
        }
        valid[i] = ok ? 1 : 0;
    }
}

KERNEL void cm_row_stats_f16(const unsigned short* M, int C, float invT, float* rm, float* rs, float* rb) { cm_row_stats_impl(M, C, invT, rm, rs, rb); }
KERNEL void cm_row_stats_f32(const float* M, int C, float invT, float* rm, float* rs, float* rb) { cm_row_stats_impl(M, C, invT, rm, rs, rb); }
KERNEL void cm_col_part_f16(const unsigned short* M, int L, int C, int per, float invT, float* pm, float* ps) { cm_col_part_impl(M, L, C, per, invT, pm, ps); }
KERNEL void cm_col_part_f32(const float* M, int L, int C, int per, float invT, float* pm, float* ps) { cm_col_part_impl(M, L, C, per, invT, pm, ps); }
KERNEL void cm_row_arg_f16(const unsigned short* M, int C, float invT, const float* rm, const float* rs, const float* cm, const float* cs, const float* cb,
                           float* best, int* arg) { cm_row_arg_impl(M, C, invT, rm, rs, cm, cs, cb, best, arg); }
KERNEL void cm_row_arg_f32(const float* M, int C, float invT, const float* rm, const float* rs, const float* cm, const float* cs, const float* cb,
                           float* best, int* arg) { cm_row_arg_impl(M, C, invT, rm, rs, cm, cs, cb, best, arg); }
KERNEL void cm_col_arg_f16(const unsigned short* M, int L, int C, int per, float invT, const float* rb, float* pv, int* pi) { cm_col_arg_impl(M, L, C, per, invT, rb, pv, pi); }
KERNEL void cm_col_arg_f32(const float* M, int L, int C, int per, float invT, const float* rb, float* pv, int* pi) { cm_col_arg_impl(M, L, C, per, invT, rb, pv, pi); }
