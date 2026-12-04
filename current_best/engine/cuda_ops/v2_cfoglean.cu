// Multi-channel element-wise kernels for the lean CFOG ranker (coarse/rankers/cfog_lean_v2.py): the numerator sum over channels in one pass, all the
// channels' mask products in one pass, and the channel-ordered variance update in one pass. Same per-term expressions and channel order as
// geoloc_kernels.cu (cmul_conj_kernel, sub_sq_div_kernel). Complex arrays are interleaved (re, im) floats; P counts complex numbers per plane.
#ifdef GEOLOC_SHIM
#include "cpu_shim.h"
#endif
#define KERNEL extern "C" __global__
typedef unsigned long long u64;

// out (+)= sum_c F[c] * conj(Q[c]), channels in order; F, Q (C, P)
KERNEL void v2l_cmul_sum(float* __restrict__ out, const float* __restrict__ F, const float* __restrict__ Q, int P, int C, int acc) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (u64)P; i += (u64)gridDim.x * blockDim.x) {
        float re = 0.0f, im = 0.0f;
        if (acc) {
            re = out[2 * i];
            im = out[2 * i + 1];
        }
        for (int c = 0; c < C; ++c) {
            const u64 k = ((u64)c * P + i) * 2;
            const float ar = F[k], ai = F[k + 1], br = Q[k], bi = Q[k + 1];
            re = re + (ar * br + ai * bi);
            im = im + (ai * br - ar * bi);
        }
        out[2 * i] = re;
        out[2 * i + 1] = im;
    }
}

// out[c] = F[c] * conj(W), F, out (C, P), W (P)
KERNEL void v2l_prod_w(float* __restrict__ out, const float* __restrict__ F, const float* __restrict__ W, int P, int C) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (u64)P; i += (u64)gridDim.x * blockDim.x) {
        const float br = W[2 * i], bi = W[2 * i + 1];
        for (int c = 0; c < C; ++c) {
            const u64 k = ((u64)c * P + i) * 2;
            const float ar = F[k], ai = F[k + 1];
            out[k] = ar * br + ai * bi;
            out[k + 1] = ai * br - ar * bi;
        }
    }
}

// var -= t[c] ** 2 / nf for c in order; t (C, len) real
KERNEL void v2l_sqsub(float* __restrict__ var, const float* __restrict__ t, float nf, int len, int C) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (u64)len; i += (u64)gridDim.x * blockDim.x) {
        float v = var[i];
        for (int c = 0; c < C; ++c) {
            const float x = t[(u64)c * len + i];
            v = __fsub_rn(v, __fdiv_rn(__fmul_rn(x, x), nf));
        }
        var[i] = v;
    }
}
