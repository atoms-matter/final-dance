#ifdef GEOLOC_SHIM
#include <cmath>
#include "cpu_shim.h"
#endif

#define KERNEL extern "C" __global__
#define VZ_NSHIFT 25
#define VZ_NCH 9
#define VZ_T 256

__device__ __forceinline__ void vz_add(float& s, float& c, float x) {
    const float t = __fadd_rn(s, x);
    if (fabsf(s) >= fabsf(x)) c = __fadd_rn(c, __fadd_rn(__fsub_rn(s, t), x));
    else c = __fadd_rn(c, __fadd_rn(__fsub_rn(x, t), s));
    s = t;
}

__device__ __forceinline__ void vz_reduce3(float a, float b, float c, float* r0, float* r1, float* r2) {
    const int t = threadIdx.x;
    r0[t] = a; r1[t] = b; r2[t] = c;
    __syncthreads();
    for (int k = VZ_T / 2; k > 0; k >>= 1) {
        if (t < k) { r0[t] = __fadd_rn(r0[t], r0[t + k]); r1[t] = __fadd_rn(r1[t], r1[t + k]); r2[t] = __fadd_rn(r2[t], r2[t + k]); }
        __syncthreads();
    }
}

KERNEL void v2vz_ncc(const float* __restrict__ Fq, const float* __restrict__ Fc, const unsigned char* __restrict__ M, const int* __restrict__ desc,
                     const int* __restrict__ shifts, float* __restrict__ out, int* __restrict__ cnt) {
    __shared__ float r0[VZ_T];
    __shared__ float r1[VZ_T];
    __shared__ float r2[VZ_T];
    const int cand = blockIdx.y, c = blockIdx.x / VZ_NSHIFT, s = blockIdx.x % VZ_NSHIFT;
    const int h = desc[4 * cand], w = desc[4 * cand + 1];
    const size_t plane = (size_t)h * w;
    const float* fq = Fq + (size_t)desc[4 * cand + 2] + (size_t)c * plane;
    const float* fc = Fc + (size_t)desc[4 * cand + 2] + (size_t)c * plane;
    const unsigned char* m = M + (size_t)desc[4 * cand + 3];
    const int dx = shifts[2 * s], dy = shifts[2 * s + 1];
    const int ylo = dy < 0 ? -dy : 0, yhi = dy > 0 ? h - dy : h;
    const int xlo = dx < 0 ? -dx : 0, xhi = dx > 0 ? w - dx : w;
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;

    float sa = 0.0f, ca = 0.0f, sb = 0.0f, cb = 0.0f, n = 0.0f;
    for (int y = ylo + ty; y < yhi; y += VZ_T / 32) {
        const size_t ro = (size_t)y * w, rs = (size_t)(y + dy) * w + dx;
        for (int x = xlo + tx; x < xhi; x += 32) {
            if (m[ro + x]) {
                vz_add(sa, ca, fq[ro + x]);
                vz_add(sb, cb, fc[rs + x]);
                n += 1.0f;
            }
        }
    }
    vz_reduce3(__fadd_rn(sa, ca), __fadd_rn(sb, cb), n, r0, r1, r2);
    const float tot_n = r2[0];
    const float ma = tot_n > 0.0f ? __fdiv_rn(r0[0], tot_n) : 0.0f, mb = tot_n > 0.0f ? __fdiv_rn(r1[0], tot_n) : 0.0f;
    __syncthreads();
    float saa = 0.0f, caa = 0.0f, sbb = 0.0f, cbb = 0.0f, sab = 0.0f, cab = 0.0f;
    for (int y = ylo + ty; y < yhi; y += VZ_T / 32) {
        const size_t ro = (size_t)y * w, rs = (size_t)(y + dy) * w + dx;
        for (int x = xlo + tx; x < xhi; x += 32) {
            if (m[ro + x]) {
                const float a = __fsub_rn(fq[ro + x], ma), b = __fsub_rn(fc[rs + x], mb);
                vz_add(saa, caa, __fmul_rn(a, a));
                vz_add(sbb, cbb, __fmul_rn(b, b));
                vz_add(sab, cab, __fmul_rn(a, b));
            }
        }
    }
    vz_reduce3(__fadd_rn(saa, caa), __fadd_rn(sbb, cbb), __fadd_rn(sab, cab), r0, r1, r2);
    if (threadIdx.x == 0) {
        const float d = __fsqrt_rn(__fmul_rn(r0[0], r1[0]));
        out[((size_t)cand * VZ_NSHIFT + s) * VZ_NCH + c] = d > 0.0f ? __fdiv_rn(r2[0], d) : 0.0f;
        if (c == 0) cnt[cand * VZ_NSHIFT + s] = (int)tot_n;
    }
}
