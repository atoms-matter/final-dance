// Tiled (overlap-save) masked NCC for the CFOG / structural rankers (coarse/rankers/cfog_ncc_v2.py). Device code only; compiled by NVRTC on a
// GPU (cuda_ops/v2_cfogncc.py) or as C++ with cpu_shim.h for tests (cuda_ops/v2_cfogncc_shim.cpp), like geoloc_kernels.cu.
//
// One tile batch: v2n_gather (zero-padded copy of nb map tiles) -> batched rfft2 -> v2n_prod (numerator accumulation and both mask products
// for every channel, one pass) -> batched irfft2 -> v2n_finish (variance, clamp, divide, write the tile's valid outputs only).
// Complex arrays are interleaved (re, im) pairs; E = T * (T / 2 + 1) complex numbers per plane. Half-precision spectra are (re, im) pairs
// of fp16 bits (unsigned short): torch's complex32 viewed with view_as_real.
#ifdef GEOLOC_SHIM
#include <cstring>
#include "cpu_shim.h"
__device__ __forceinline__ float v2_h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
__device__ __forceinline__ unsigned short v2_f2h(float f) {
    _Float16 x = (_Float16)f;
    unsigned short h;
    std::memcpy(&h, &x, 2);
    return h;
}
#else
__device__ __forceinline__ float v2_h2f(unsigned short h) {      // no cuda_fp16.h under NVRTC
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short v2_f2h(float f) {      // round to nearest even
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
#endif

#define KERNEL extern "C" __global__
typedef unsigned long long u64;
typedef long long i64;

// out (nb, C + 1, T, T) float32: tile b of the channels (C, nh, nw) and of sq (nh, nw) whose top-left corner is org[2b], org[2b + 1];
// zero beyond the map.
KERNEL void v2n_gather_f32(float* __restrict__ out, const float* __restrict__ fm, const float* __restrict__ sq, const int* __restrict__ org,
                           int nh, int nw, int T, int C, int nb) {
    const u64 TT = (u64)T * T, total = (u64)nb * (C + 1) * TT;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const int x = (int)(i % T), y = (int)((i / T) % T);
        const u64 pc = i / TT;
        const int c = (int)(pc % (C + 1)), b = (int)(pc / (C + 1));
        const int r = org[2 * b] + y, q = org[2 * b + 1] + x;
        float v = 0.0f;
        if (r < nh && q < nw) v = c < C ? fm[((u64)c * nh + r) * nw + q] : sq[(u64)r * nw + q];
        out[i] = v;
    }
}

// out (nb, C, T, T) fp16 bits: (fm - mu[c]) * sm for the numerator path (the mean is removed because the query sums to zero under the mask,
// which leaves the numerator unchanged and keeps the DC term from overflowing fp16); zero beyond the map.
KERNEL void v2n_gather_f16(unsigned short* __restrict__ out, const float* __restrict__ fm, const float* __restrict__ mu, const int* __restrict__ org,
                           float sm, int nh, int nw, int T, int C, int nb) {
    const u64 TT = (u64)T * T, total = (u64)nb * C * TT;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const int x = (int)(i % T), y = (int)((i / T) % T);
        const u64 pc = i / TT;
        const int c = (int)(pc % C), b = (int)(pc / C);
        const int r = org[2 * b] + y, q = org[2 * b + 1] + x;
        float v = 0.0f;
        if (r < nh && q < nw) v = (fm[((u64)c * nh + r) * nw + q] - mu[c]) * sm;
        out[i] = v2_f2h(v);
    }
}

// Fm (nb, C + 1, E): the tile channels' spectra and, as plane C, the spectrum of the tile's sum of squares. Fq (C, E): the query channels'
// spectra, Fk (E): the mask's spectrum. out (nb, C + 2, E): plane 0 = sum_c Fm_c conj(Fq_c) (the numerator), plane 1 = Fsq conj(Fk),
// plane 2 + c = Fm_c conj(Fk). The order of the channel sum is masked_ncc's.
KERNEL void v2n_prod(float* __restrict__ out, const float* __restrict__ Fm, const float* __restrict__ Fq, const float* __restrict__ Fk, int E, int C,
                     int nb) {
    const u64 total = (u64)nb * E;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 b = i / E, e = i % E;
        const float kr = Fk[2 * e], ki = Fk[2 * e + 1];
        const float* fm = Fm + b * (C + 1) * E * 2;
        float* o = out + b * (C + 2) * E * 2;
        float accr = 0.0f, acci = 0.0f;
        for (int c = 0; c < C; ++c) {
            const u64 k = ((u64)c * E + e) * 2;
            const float ar = fm[k], ai = fm[k + 1], br = Fq[k], bi = Fq[k + 1];
            accr = accr + (ar * br + ai * bi);
            acci = acci + (ai * br - ar * bi);
            o[((u64)(c + 2) * E + e) * 2] = ar * kr + ai * ki;
            o[((u64)(c + 2) * E + e) * 2 + 1] = ai * kr - ar * ki;
        }
        o[2 * e] = accr;
        o[2 * e + 1] = acci;
        const u64 k = ((u64)C * E + e) * 2;
        const float sr = fm[k], si = fm[k + 1];
        o[((u64)E + e) * 2] = sr * kr + si * ki;
        o[((u64)E + e) * 2 + 1] = si * kr - sr * ki;
    }
}

// The variance products alone (tiled_mixed, whose numerator comes from the half-precision path): out (nb, C + 1, E), plane 0 = Fsq conj(Fk),
// plane 1 + c = Fm_c conj(Fk).
KERNEL void v2n_prod_var(float* __restrict__ out, const float* __restrict__ Fm, const float* __restrict__ Fk, int E, int C, int nb) {
    const u64 total = (u64)nb * E;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 b = i / E, e = i % E;
        const float kr = Fk[2 * e], ki = Fk[2 * e + 1];
        const float* fm = Fm + b * (C + 1) * E * 2;
        float* o = out + b * (C + 1) * E * 2;
        for (int c = 0; c <= C; ++c) {      // c == C is the sum of squares, written to plane 0
            const u64 k = ((u64)c * E + e) * 2;
            const float ar = fm[k], ai = fm[k + 1];
            const u64 p = c == C ? 0 : (u64)c + 1;
            o[(p * E + e) * 2] = ar * kr + ai * ki;
            o[(p * E + e) * 2 + 1] = ai * kr - ar * ki;
        }
    }
}

// Numerator in half precision: Fm (nb, C, E) and Fq (C, E) fp16 (re, im) pairs, accumulated in float32, times g, written as fp16 (nb, E).
KERNEL void v2n_prod_h(unsigned short* __restrict__ out, const unsigned short* __restrict__ Fm, const unsigned short* __restrict__ Fq, float g, int E,
                       int C, int nb) {
    const u64 total = (u64)nb * E;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 b = i / E, e = i % E;
        float accr = 0.0f, acci = 0.0f;
        for (int c = 0; c < C; ++c) {
            const u64 k = ((b * C + c) * E + e) * 2, kq = ((u64)c * E + e) * 2;
            const float ar = v2_h2f(Fm[k]), ai = v2_h2f(Fm[k + 1]), br = v2_h2f(Fq[kq]), bi = v2_h2f(Fq[kq + 1]);
            accr = accr + (ar * br + ai * bi);
            acci = acci + (ai * br - ar * bi);
        }
        out[2 * i] = v2_f2h(accr * g);
        out[2 * i + 1] = v2_f2h(acci * g);
    }
}

// Valid outputs of nb tiles. num: tile b's numerator plane at num + b * nS (T x T, float32), times nscale. vb: tile b's variance planes at
// vb + b * vS: plane 0 = S(sq), plane 1 + c = S(m_c) (masked local sums, T x T). out (Ho, Wo) at org + (y, x) for y < Bh, x < Bw, inside Ho x Wo:
//   var = S(sq) - sum_c S(m_c)^2 / nf   (channel by channel, as masked_ncc);  out = num / sqrt(max(var, 1e-6) * qsum).
KERNEL void v2n_finish(float* __restrict__ out, const float* __restrict__ num, i64 nS, const float* __restrict__ vb, i64 vS, const int* __restrict__ org,
                       float nscale, float nf, float qsum, int C, int T, int Bh, int Bw, int Ho, int Wo, int nb) {
    const u64 per = (u64)Bh * Bw, total = (u64)nb * per, TT = (u64)T * T;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const int b = (int)(i / per);
        const int y = (int)((i % per) / Bw), x = (int)(i % Bw);
        const int r = org[2 * b] + y, q = org[2 * b + 1] + x;
        if (r >= Ho || q >= Wo) continue;
        const u64 s = (u64)y * T + x;
        const float* v = vb + (u64)b * vS + s;
        float var = v[0];
        for (int c = 0; c < C; ++c) {
            const float t = v[(u64)(c + 1) * TT];
            var = __fsub_rn(var, __fdiv_rn(__fmul_rn(t, t), nf));
        }
        float nv = num[(u64)b * nS + s];
        if (nscale != 1.0f) nv = __fmul_rn(nv, nscale);
        out[(u64)r * Wo + q] = __fdiv_rn(nv, __fsqrt_rn(__fmul_rn(fmaxf(var, 1e-6f), qsum)));
    }
}
