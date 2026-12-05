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
__device__ __forceinline__ float v2_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short v2_f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
#endif

#define KERNEL extern "C" __global__
typedef unsigned long long u64;
typedef long long i64;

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

KERNEL void v2n_prod_var(float* __restrict__ out, const float* __restrict__ Fm, const float* __restrict__ Fk, int E, int C, int nb) {
    const u64 total = (u64)nb * E;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 b = i / E, e = i % E;
        const float kr = Fk[2 * e], ki = Fk[2 * e + 1];
        const float* fm = Fm + b * (C + 1) * E * 2;
        float* o = out + b * (C + 1) * E * 2;
        for (int c = 0; c <= C; ++c) {
            const u64 k = ((u64)c * E + e) * 2;
            const float ar = fm[k], ai = fm[k + 1];
            const u64 p = c == C ? 0 : (u64)c + 1;
            o[(p * E + e) * 2] = ar * kr + ai * ki;
            o[(p * E + e) * 2 + 1] = ai * kr - ar * ki;
        }
    }
}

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
