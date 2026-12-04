// v2 LoFTR coarse matching (dual softmax + mutual nearest neighbour + border cut), cheaper than geoloc_kernels.cu's version.
//
// conf[i, j] = softmax_j(s)[i, j] * softmax_i(s)[i, j] = exp(2 s_ij - rb_i - cb_j), with rb_i = rm_i + log rs_i (row max and row sum of
// exp(s - rm)), cb_j = cm_j + log cs_j (the same per column). So for a row the j with the largest conf is the j with the largest
// 2 s_ij - cb_j, and for a column the i with the largest 2 s_ij - rb_i: the two arg-max passes need no exp and no division. conf itself
// is evaluated only for each row's winner, with the same expression as geoloc_kernels.cu (and so the original, up to summation order).
//
// What changes against geoloc_kernels.cu (fused_match v1), which recomputes conf with 2 expf + 2 IEEE divides per element in both arg-max
// passes and reads a transposed copy of sim:
//  - the /temperature pass over sim is done inside the kernels (s = half(raw * (1/T)), the very value torch's `sim / T` stores: torch
//    multiplies by the float reciprocal of a scalar divisor and rounds to half under autocast);
//  - no sim.t().contiguous() copy: column statistics and column arg-max are read row-major, one thread per column over a chunk of rows,
//    then the chunks are merged;
//  - mutual test by index (column j's arg-max is i), not by comparing two recomputed floats.
// Same matches as the original except on exact ties of conf (both take the first index) and where two candidates' conf differ only in
// the last float bits (the log-domain value can order them the other way).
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

// f rounded to the nearest float16 value (ties to even), returned as float: what storing a float result in a half tensor does
__device__ __forceinline__ float cm_q16(float f) {
    const unsigned x = cm_f2u(f), sign = x & 0x80000000u;
    unsigned ax = x ^ sign;
    if (ax >= 0x477ff000u) return ax > 0x7f800000u ? f : cm_u2f(sign | 0x7f800000u);       // NaN stays, >= 65520 -> inf
    if (ax < 0x38800000u) {                                                                  // below 2^-14: half subnormal, quantum 2^-24
        const float r = rintf(cm_u2f(ax) * 16777216.0f) * 5.9604644775390625e-8f;
        return cm_u2f(sign | cm_f2u(r));
    }
    ax += 0xfffu + ((ax >> 13) & 1u);
    return cm_u2f(sign | (ax & 0xffffe000u));
}

// s for raw value v: half matrix (autocast) -> half(v * invT); float matrix -> v * invT (torch: float multiply by the reciprocal)
__device__ __forceinline__ float cm_s(const unsigned short* M, cm_u64 k, float invT) { return cm_q16(cm_h2f(M[k]) * invT); }
__device__ __forceinline__ float cm_s(const float* M, cm_u64 k, float invT) { return M[k] * invT; }

// one block per row: rm, rs, and rb = rm + log rs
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

// grid (ceil(C / 256), nchunk): thread = one column over rows [chunk * per, min(L, (chunk + 1) * per)): partial max and sum of exp(s - max)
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

// per column: merge the chunk partials -> cm, cs, cb = cm + log cs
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

// one block per row: arg-max over j of 2 s - cb_j (first j on ties), and conf of that cell as geoloc_kernels.cu computes it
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

// grid (ceil(C / 256), nchunk): thread = one column over a chunk of rows: arg-max over i of 2 s - rb_i (first i on ties)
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

// per row i: j = arg[i]; column j's winner = the best chunk partial (earliest chunk on ties); valid when it is i, conf > thr and both
// cells are at least `bd` cells inside their grids (LoFTR's mask_border)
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
