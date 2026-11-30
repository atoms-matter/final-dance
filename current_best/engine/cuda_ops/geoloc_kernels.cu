// Custom kernels for the CFOG and structural rankers (coarse/rankers/cfog.py) and for LoFTR's coarse matching (fine/fused_match.py).
//
// Why: on the Orin NX at 15 W these steps are limited by memory traffic, not arithmetic. The original torch code runs them as dozens of
// separate passes over map-sized arrays (a 2 m crop is about 5100 x 5100 pixels, 9 channels); here each chain is one or two passes.
//
// Device code only. On a GPU it is compiled at run time by NVRTC (cuda_ops/nvrtc.py), which ships inside the torch wheel, so no nvcc or
// host compiler is needed (Windows and Linux laptops, PARAM, the Jetson). For tests it compiles as C++ with cpu_shim.h, and
// tests/check_kernels.py runs it against the original torch code on a machine without CUDA. Every kernel takes only pointers, int and
// float, and the same Python launcher (cuda_ops/__init__.py) drives both builds.
#ifdef GEOLOC_SHIM
#include <cstring>
#include "cpu_shim.h"
#define NEG_INF (-INFINITY)
static inline float h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
#else
#define NEG_INF (-__int_as_float(0x7f800000))
__device__ __forceinline__ float h2f(unsigned short h) {      // fp16 bits -> float, exact (no cuda_fp16.h under NVRTC)
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
#endif

#define KERNEL extern "C" __global__
typedef unsigned long long u64;

#define CFOG_BINS 9
#define CFOG_R 4        // Gaussian radius of cfog(): round(4 sigma) with sigma 1
#define STRUCT_BINS 8
#ifndef TW
#define TW 32           // feature kernels: one TW x TH output tile per block, one thread per pixel (cuda_ops/__init__.py uses the same)
#endif
#ifndef TH
#define TH 16
#endif
#ifndef RT
#define RT 256          // coarse matching: threads per matrix row, a power of 2 (passed to the launcher as well)
#endif

// torch's "reflect" padding: index -1 -> 1, n -> n - 2 (the edge pixel is not repeated)
__device__ __forceinline__ int refl(int v, int n) {
    if (n <= 1) return 0;
    while (v < 0 || v >= n) v = v < 0 ? -v : 2 * (n - 1) - v;
    return v;
}

// 3 x 3 Sobel at a real pixel with reflected edges, as cfog.py's _conv(g, sobel) and _conv(g, sobel.T): exact for integer grey values,
// which both the map copy and the canvas are (uint8).
__device__ __forceinline__ void sobel_at(const float* __restrict__ g, int H, int W, int y, int x, float& gx, float& gy) {
    const u64 ym = (u64)refl(y - 1, H) * W, yc = (u64)y * W, yp = (u64)refl(y + 1, H) * W;
    const int xm = refl(x - 1, W), xp = refl(x + 1, W);
    const float a = __ldg(g + ym + xm), b = __ldg(g + ym + x), c = __ldg(g + ym + xp);
    const float d = __ldg(g + yc + xm), f = __ldg(g + yc + xp);
    const float p = __ldg(g + yp + xm), q = __ldg(g + yp + x), r = __ldg(g + yp + xp);
    gx = (c - a) + 2.0f * (f - d) + (r - p);
    gy = (p - a) + 2.0f * (q - b) + (r - c);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// CFOG: Sobel -> |gx cos t + gy sin t| for 9 directions -> Gaussian along x, then y (sigma 1, radius 4, reflected edges) -> circular
// (prev + cur + next) / 3 along the directions -> divide by (sqrt(sum of squares) + 1e-6). One kernel, gray in, 9 channels out.
// Same float operations as cfog() in the same order, except the order of the 9 terms of each Gaussian sum (conv2d's order is not known).
// With want_sq it also writes sq = sum of the 9 output channels squared, which map_fft() otherwise builds with 9 more passes.
// Shared-memory coordinates are "virtual" (the padded image): virtual (vy, vx) holds the value at the reflected real pixel, exactly as
// torch pads the intermediate image before each 1-D convolution.
// prm: cos[9], sin[9], gauss[9] (float32, on the device).
#define CW (TW + 2 * CFOG_R)
#define CH (TH + 2 * CFOG_R)
KERNEL void cfog_kernel(const float* __restrict__ g, int H, int W, float* __restrict__ out, float* __restrict__ sq, int want_sq,
                        const float* __restrict__ prm) {
    __shared__ float sgx[CH][CW];
    __shared__ float sgy[CH][CW];
    __shared__ float so[CH][CW];
    __shared__ float sh[CH][TW];
    __shared__ float sp[3 * CFOG_BINS];
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH, tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW + tx, nt = TW * TH;
    for (int i = tid; i < 3 * CFOG_BINS; i += nt) sp[i] = prm[i];
    for (int i = tid; i < CH * CW; i += nt) {
        const int vy = i / CW, vx = i % CW;
        float gx, gy;
        sobel_at(g, H, W, refl(y0 + vy - CFOG_R, H), refl(x0 + vx - CFOG_R, W), gx, gy);
        sgx[vy][vx] = gx;
        sgy[vy][vx] = gy;
    }
    __syncthreads();
    float v[CFOG_BINS];
#pragma unroll
    for (int c = 0; c < CFOG_BINS; ++c) {
        for (int i = tid; i < CH * CW; i += nt) {           // two products and a sum, each rounded, as torch does
            const int vy = i / CW, vx = i % CW;
            so[vy][vx] = fabsf(__fadd_rn(__fmul_rn(sgx[vy][vx], sp[c]), __fmul_rn(sgy[vy][vx], sp[CFOG_BINS + c])));
        }
        __syncthreads();
        for (int i = tid; i < CH * TW; i += nt) {           // Gaussian along x
            const int vy = i / TW, x = i % TW;
            float s = 0.0f;
            for (int j = 0; j < 2 * CFOG_R + 1; ++j) s = fmaf(sp[2 * CFOG_BINS + j], so[vy][x + j], s);
            sh[vy][x] = s;
        }
        __syncthreads();
        float s = 0.0f;                                     // Gaussian along y, kept in a register per channel
        for (int j = 0; j < 2 * CFOG_R + 1; ++j) s = fmaf(sp[2 * CFOG_BINS + j], sh[ty + j][tx], s);
        v[c] = s;
        __syncthreads();                                    // so and sh are rewritten for the next channel
    }
    const int y = y0 + ty, x = x0 + tx;
    if (y >= H || x >= W) return;
    float f[CFOG_BINS], n = 0.0f;
#pragma unroll
    for (int c = 0; c < CFOG_BINS; ++c) {
        f[c] = __fdiv_rn(__fadd_rn(__fadd_rn(v[(c + CFOG_BINS - 1) % CFOG_BINS], v[c]), v[(c + 1) % CFOG_BINS]), 3.0f);
        n = __fadd_rn(n, __fmul_rn(f[c], f[c]));
    }
    const float d = __fadd_rn(__fsqrt_rn(n), 1e-6f);
    const u64 hw = (u64)H * W, p = (u64)y * W + x;
    float s2 = 0.0f;
#pragma unroll
    for (int c = 0; c < CFOG_BINS; ++c) {
        const float o = __fdiv_rn(f[c], d);
        out[c * hw + p] = o;
        s2 = __fadd_rn(s2, __fmul_rn(o, o));
    }
    if (want_sq) sq[p] = s2;
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Structural: Sobel -> magnitude and direction (mod pi) -> mag * cos(2 (direction - pi b / 8)), negatives cut, for 8 directions ->
// [0.25 0.5 0.25] along x, then y (reflected edges). The per-channel mean / spread scaling stays in torch (a whole-image reduction).
// prm: th[8], k[3], pi.
#define SW (TW + 2)
#define SH (TH + 2)
KERNEL void struct_kernel(const float* __restrict__ g, int H, int W, float* __restrict__ out, const float* __restrict__ prm) {
    __shared__ float smag[SH][SW];
    __shared__ float sang[SH][SW];
    __shared__ float sx[SH][SW];
    __shared__ float sh[SH][TW];
    __shared__ float sp[STRUCT_BINS + 4];
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH, tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW + tx, nt = TW * TH;
    for (int i = tid; i < STRUCT_BINS + 4; i += nt) sp[i] = prm[i];
    __syncthreads();
    const float pi = sp[STRUCT_BINS + 3], k0 = sp[STRUCT_BINS], k1 = sp[STRUCT_BINS + 1], k2 = sp[STRUCT_BINS + 2];
    for (int i = tid; i < SH * SW; i += nt) {
        const int vy = i / SW, vx = i % SW;
        float gx, gy;
        sobel_at(g, H, W, refl(y0 + vy - 1, H), refl(x0 + vx - 1, W), gx, gy);
        smag[vy][vx] = hypotf(gx, gy);
        float m = fmodf(atan2f(gy, gx), pi);                // torch.remainder(a, pi): fmod, moved to the divisor's sign
        if (m != 0.0f && ((pi < 0.0f) != (m < 0.0f))) m = __fadd_rn(m, pi);
        sang[vy][vx] = m;
    }
    __syncthreads();
    const int y = y0 + ty, x = x0 + tx;
    const bool in = y < H && x < W;
    const u64 hw = (u64)H * W, p = in ? (u64)y * W + x : 0;
    for (int b = 0; b < STRUCT_BINS; ++b) {
        for (int i = tid; i < SH * SW; i += nt) {
            const int vy = i / SW, vx = i % SW;
            sx[vy][vx] = fmaxf(__fmul_rn(smag[vy][vx], cosf(__fmul_rn(2.0f, __fsub_rn(sang[vy][vx], sp[b])))), 0.0f);
        }
        __syncthreads();
        for (int i = tid; i < SH * TW; i += nt) {
            const int vy = i / TW, xx = i % TW;
            sh[vy][xx] = fmaf(k2, sx[vy][xx + 2], fmaf(k1, sx[vy][xx + 1], k0 * sx[vy][xx]));
        }
        __syncthreads();
        if (in) out[b * hw + p] = fmaf(k2, sh[ty + 2][tx], fmaf(k1, sh[ty + 1][tx], k0 * sh[ty][tx]));
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Masked NCC in the frequency domain (cfog.py masked_ncc): the products, the variance update and the final division, one pass each,
// instead of torch's separate multiply / conj / add / square / divide / subtract / clamp / sqrt passes. Complex arrays are interleaved
// (re, im) float pairs; n counts complex numbers.
KERNEL void cmul_conj_kernel(float* __restrict__ out, const float* __restrict__ a, const float* __restrict__ b, int n, int acc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const u64 k = 2 * (u64)i;
        const float ar = a[k], ai = a[k + 1], br = b[k], bi = b[k + 1];
        float re = ar * br + ai * bi, im = ai * br - ar * bi;      // a * conj(b)
        if (acc) {
            re = out[k] + re;
            im = out[k + 1] + im;
        }
        out[k] = re;
        out[k + 1] = im;
    }
}

KERNEL void sub_sq_div_kernel(float* __restrict__ var, const float* __restrict__ t, float n, int len) {    // var -= t ** 2 / n
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x)
        var[i] = __fsub_rn(var[i], __fdiv_rn(__fmul_rn(t[i], t[i]), n));
}

// out[y, x] = num / sqrt(max(var, 1e-6) * qsum) for the valid offsets only (Ho x Wo of the W-wide FFT plane)
KERNEL void ncc_finish_kernel(float* __restrict__ out, const float* __restrict__ num, const float* __restrict__ var, float qsum, int W, int Ho,
                              int Wo) {
    const int n = Ho * Wo;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const u64 s = (u64)(i / Wo) * W + (u64)(i % Wo);
        out[i] = __fdiv_rn(num[s], __fsqrt_rn(__fmul_rn(fmaxf(var[s], 1e-6f), qsum)));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// LoFTR coarse matching (dual softmax + mutual nearest + border cut) without writing the L x S confidence matrix.
// conf[i, j] = softmax over i (column j) * softmax over j (row i) = (exp(s - cm_j) / cs_j) * (exp(s - rm_i) / rs_i).
// Passes: row stats of sim, row stats of sim^T (= column stats), row max of conf over sim, row max of conf over sim^T (= column max), then
// one thread per row decides. Both conf passes evaluate the same expression on the same values (sim^T is an exact copy), so the mutual
// test "conf == row max == column max" compares identical floats, as the original does on its stored matrix.
__device__ __forceinline__ float ld(const float* p, u64 i) { return p[i]; }
__device__ __forceinline__ float ld(const unsigned short* p, u64 i) { return h2f(p[i]); }

template <typename T> __device__ __forceinline__ void row_stats_impl(const T* __restrict__ M, int C, float* __restrict__ mx, float* __restrict__ sm) {
    __shared__ float red[RT];
    const int r = blockIdx.x, t = threadIdx.x;
    const u64 o = (u64)r * C;
    float m = NEG_INF;
    for (int j = t; j < C; j += RT) m = fmaxf(m, ld(M, o + j));
    red[t] = m;
    __syncthreads();
    for (int s = RT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float a = 0.0f;
    for (int j = t; j < C; j += RT) a += expf(ld(M, o + j) - m);
    red[t] = a;
    __syncthreads();
    for (int s = RT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    if (t == 0) {
        mx[r] = m;
        sm[r] = red[0];
    }
}

template <typename T>
__device__ __forceinline__ void row_conf_max_impl(const T* __restrict__ M, int C, const float* __restrict__ own_m, const float* __restrict__ own_s,
                                                  const float* __restrict__ oth_m, const float* __restrict__ oth_s, float* __restrict__ best,
                                                  int* __restrict__ arg) {
    __shared__ float rv[RT];
    __shared__ int ri[RT];
    const int r = blockIdx.x, t = threadIdx.x;
    const u64 o = (u64)r * C;
    const float m0 = own_m[r], s0 = own_s[r];
    float bv = -1.0f;
    int bi = C;
    for (int j = t; j < C; j += RT) {                   // each thread sees its j in increasing order: ties keep the first
        const float x = ld(M, o + j);
        const float c = __fmul_rn(__fdiv_rn(expf(x - m0), s0), __fdiv_rn(expf(x - oth_m[j]), oth_s[j]));
        if (c > bv) {
            bv = c;
            bi = j;
        }
    }
    rv[t] = bv;
    ri[t] = bi;
    __syncthreads();
    for (int s = RT / 2; s > 0; s >>= 1) {
        if (t < s && (rv[t + s] > rv[t] || (rv[t + s] == rv[t] && ri[t + s] < ri[t]))) {
            rv[t] = rv[t + s];
            ri[t] = ri[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        best[r] = rv[0];
        arg[r] = ri[0];
    }
}

KERNEL void row_stats_f32(const float* __restrict__ M, int C, float* __restrict__ mx, float* __restrict__ sm) { row_stats_impl(M, C, mx, sm); }
KERNEL void row_stats_f16(const unsigned short* __restrict__ M, int C, float* __restrict__ mx, float* __restrict__ sm) { row_stats_impl(M, C, mx, sm); }
KERNEL void row_conf_max_f32(const float* __restrict__ M, int C, const float* om, const float* os, const float* pm, const float* ps, float* best,
                             int* arg) {
    row_conf_max_impl(M, C, om, os, pm, ps, best, arg);
}
KERNEL void row_conf_max_f16(const unsigned short* __restrict__ M, int C, const float* om, const float* os, const float* pm, const float* ps,
                             float* best, int* arg) {
    row_conf_max_impl(M, C, om, os, pm, ps, best, arg);
}

// row i matches its best column j when conf > thr, conf is also j's column maximum, and neither cell is within `border` of its grid edge
KERNEL void match_finalize_kernel(const float* __restrict__ rbest, const int* __restrict__ rarg, const float* __restrict__ cbest, int L, float thr,
                                  int bd, int h0, int w0, int h1, int w1, unsigned char* __restrict__ valid) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < L; i += gridDim.x * blockDim.x) {
        const int j = rarg[i];
        const float c = rbest[i];
        bool ok = c > thr && c == cbest[j];
        if (bd > 0) {
            const int a = i / w0, b = i % w0, e = j / w1, f = j % w1;
            ok = ok && a >= bd && a < h0 - bd && b >= bd && b < w0 - bd && e >= bd && e < h1 - bd && f >= bd && f < w1 - bd;
        }
        valid[i] = ok ? 1 : 0;
    }
}
