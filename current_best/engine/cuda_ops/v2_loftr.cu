// speed_v2 kernels for LoFTR's transformer parts (nadirx/loftr_v2.py, docs/speed_v2/loftr.md). Same conventions as geoloc_kernels.cu: extern "C"
// kernels taking only pointers / int / float, compiled by NVRTC on a GPU (cuda_ops/nvrtc.py) and with cpu_shim.h for the CPU tests.
//
// 1. Linear attention (LinearAttention.forward of LoFTR, phi = elu + 1), two kernels or one:
//      la_kv:    per (batch, head, split of the S tokens): KV = sum_s phi(K_s) (V_s / S)^T and Ksum = sum_s phi(K_s)   -> partial sums
//      la_q:     per (batch, head, block of queries): sums the partials, then out_l = (phi(Q_l) . KV) / (phi(Q_l) . Ksum + eps) * S
//      la_small: both in one kernel (one block per (batch, head)) for short sequences (the 25-token fine windows)
//    The reference divides V by S first ("prevent fp16 overflow") and multiplies the result by S: done the same way. Q / K / V are read with
//    their own row strides (so slices of one fused q|k|v or k|v projection work), phi is applied while loading, fp16 inputs are read as bits
//    and accumulated in fp32, the fp16 variant writes fp16.
// 2. Encoder layer element-wise parts: ln_cat (LayerNorm of the merged message + concat with x, written straight in the dtype the MLP's
//    first Linear reads) and ln_add (LayerNorm + residual add).
// 3. fine_match: FineMatching's centre-token similarity, softmax over the W x W heat map, spatial expectation and std, one block per match.
// 4. unfold_gather: FinePreprocess's F.unfold + index select without materialising the unfolded map.
#ifdef GEOLOC_SHIM
#include <cstring>
#include "cpu_shim.h"
static inline float v2_h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
static inline unsigned short v2_f2h(float f) {
    _Float16 x = (_Float16)f;
    unsigned short h;
    std::memcpy(&h, &x, 2);
    return h;
}
#define V2_NEG_INF (-INFINITY)
#else
#define V2_NEG_INF (-__int_as_float(0x7f800000))
__device__ __forceinline__ float v2_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short v2_f2h(float f) {         // round to nearest even, like torch's float -> half
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
#endif

#define KERNEL extern "C" __global__
typedef unsigned long long u64;

#ifndef AT
#define AT 256          // attention kernels: threads per block; a multiple of D, and D * D / AT <= 16 (D = 16 or 32)
#endif
#ifndef LT
#define LT 128          // LayerNorm kernels: threads per row, a power of 2
#endif
#ifndef FT
#define FT 256          // fine_match / unfold_gather: threads per block, a multiple of 8
#endif
#define TS 32           // tokens per shared-memory tile in the KV pass
#define MAXD 32
#define MAXC 256        // longest LayerNorm row / fine feature vector
#define MAXWW 64        // largest fine window (W * W)

__device__ __forceinline__ float ld(const float* p, u64 i) { return p[i]; }
__device__ __forceinline__ float ld(const unsigned short* p, u64 i) { return v2_h2f(p[i]); }
__device__ __forceinline__ void st(float* p, u64 i, float v) { p[i] = v; }
__device__ __forceinline__ void st(unsigned short* p, u64 i, float v) { p[i] = v2_f2h(v); }
__device__ __forceinline__ float phi(float x) { return (x > 0.0f ? x : expm1f(x)) + 1.0f; }     // elu(x) + 1, torch's elu: alpha * expm1(x)

// ---------------------------------------------------------------------------------------------------------------------------------------
// Linear attention
// K, V: [B, S, ldk or ldv elements per token]; head h starts at element h * D of a token. Accumulates tokens [s0, s1) into outKV (D * D, row d,
// column v) and outKs (D). All AT threads of the block take part and every thread must reach the barriers.
template <typename T>
__device__ void kv_phase(const T* __restrict__ K, const T* __restrict__ V, int ldk, int ldv, int S, int D, int h, int b, int s0, int s1, float* sK,
                         float* sV, float* outKV, float* outKs) {
    const int t = threadIdx.x, NO = (D * D) / AT;
    float acc[(MAXD * MAXD) / AT > 0 ? (MAXD * MAXD) / AT : 1];
    for (int k = 0; k < NO; ++k) acc[k] = 0.0f;
    float ks = 0.0f;
    const float Sf = (float)S;
    const u64 kb = (u64)b * S * ldk + (u64)h * D, vb = (u64)b * S * ldv + (u64)h * D;
    for (int s = s0; s < s1; s += TS) {
        const int n = (s1 - s) < TS ? (s1 - s) : TS;
        for (int i = t; i < n * D; i += AT) {
            const int j = i / D, c = i % D;
            sK[j * D + c] = phi(ld(K, kb + (u64)(s + j) * ldk + c));
            sV[j * D + c] = __fdiv_rn(ld(V, vb + (u64)(s + j) * ldv + c), Sf);
        }
        __syncthreads();
        for (int k = 0; k < NO; ++k) {
            const int idx = t + k * AT, d = idx / D, v = idx % D;
            float a = acc[k];
            for (int j = 0; j < n; ++j) a = fmaf(sK[j * D + d], sV[j * D + v], a);
            acc[k] = a;
        }
        if (t < D) {
            float a = ks;
            for (int j = 0; j < n; ++j) a += sK[j * D + t];
            ks = a;
        }
        __syncthreads();
    }
    for (int k = 0; k < NO; ++k) outKV[t + k * AT] = acc[k];
    if (t < D) outKs[t] = ks;
}

// queries [l0, l1) of batch b, head h against the summed sKV / sKs (shared); out is [B, L, H * D]
template <typename T>
__device__ void q_phase(const T* __restrict__ Q, int ldq, const float* sKV, const float* sKs, int L, int H, int D, int h, int b, int l0, int l1, float Sf,
                        float eps, T* __restrict__ out, float* sPhi) {
    const int t = threadIdx.x, qi = t / D, v = t % D, QT = AT / D;
    for (int l = l0; l < l1; l += QT) {
        const int ll = l + qi;
        sPhi[t] = ll < l1 ? phi(ld(Q, (u64)b * L * ldq + (u64)ll * ldq + (u64)h * D + v)) : 0.0f;
        __syncthreads();
        if (ll < l1) {
            float dz = 0.0f, a = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float p = sPhi[qi * D + d];
                dz = fmaf(p, sKs[d], dz);
                a = fmaf(p, sKV[d * D + v], a);
            }
            const float z = __fdiv_rn(1.0f, __fadd_rn(dz, eps));
            st(out, ((u64)b * L + ll) * (u64)(H * D) + (u64)h * D + v, __fmul_rn(__fmul_rn(a, z), Sf));
        }
        __syncthreads();
    }
}

// grid (NS, H, B), block AT. part: [B][H][NS][D * D + D] floats.
template <typename T>
__device__ void la_kv_impl(const T* K, const T* V, int ldk, int ldv, int S, int H, int D, int NS, float* part) {
    __shared__ float sK[TS * MAXD];
    __shared__ float sV[TS * MAXD];
    const int ns = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int chunk = (S + NS - 1) / NS, s0 = ns * chunk, e = s0 + chunk, s1 = e < S ? e : S;
    float* o = part + (((u64)b * H + h) * NS + ns) * (D * D + D);
    kv_phase(K, V, ldk, ldv, S, D, h, b, s0, s1, sK, sV, o, o + D * D);
}

// grid (ceil(L / QPB), H, B), block AT
template <typename T>
__device__ void la_q_impl(const T* Q, int ldq, const float* part, int L, int S, int H, int D, int NS, int QPB, float eps, T* out) {
    __shared__ float sKV[MAXD * MAXD];
    __shared__ float sKs[MAXD];
    __shared__ float sPhi[AT];
    const int h = blockIdx.y, b = blockIdx.z, t = threadIdx.x, P = D * D + D;
    const float* p = part + ((u64)b * H + h) * NS * P;
    for (int i = t; i < P; i += AT) {
        float s = 0.0f;
        for (int n = 0; n < NS; ++n) s += p[(u64)n * P + i];
        if (i < D * D) sKV[i] = s;
        else sKs[i - D * D] = s;
    }
    __syncthreads();
    const int l0 = blockIdx.x * QPB, e = l0 + QPB, l1 = e < L ? e : L;
    q_phase(Q, ldq, sKV, sKs, L, H, D, h, b, l0, l1, (float)S, eps, out, sPhi);
}

// grid (H, B), block AT: the whole attention for short sequences
template <typename T>
__device__ void la_small_impl(const T* Q, const T* K, const T* V, int ldq, int ldk, int ldv, int L, int S, int H, int D, float eps, T* out) {
    __shared__ float sK[TS * MAXD];
    __shared__ float sV[TS * MAXD];
    __shared__ float sKV[MAXD * MAXD];
    __shared__ float sKs[MAXD];
    __shared__ float sPhi[AT];
    const int h = blockIdx.x, b = blockIdx.y;
    kv_phase(K, V, ldk, ldv, S, D, h, b, 0, S, sK, sV, sKV, sKs);
    __syncthreads();
    q_phase(Q, ldq, sKV, sKs, L, H, D, h, b, 0, L, (float)S, eps, out, sPhi);
}

KERNEL void la_kv_f32(const float* K, const float* V, int ldk, int ldv, int S, int H, int D, int NS, float* part) {
    la_kv_impl(K, V, ldk, ldv, S, H, D, NS, part);
}
KERNEL void la_kv_f16(const unsigned short* K, const unsigned short* V, int ldk, int ldv, int S, int H, int D, int NS, float* part) {
    la_kv_impl(K, V, ldk, ldv, S, H, D, NS, part);
}
KERNEL void la_q_f32(const float* Q, int ldq, const float* part, int L, int S, int H, int D, int NS, int QPB, float eps, float* out) {
    la_q_impl(Q, ldq, part, L, S, H, D, NS, QPB, eps, out);
}
KERNEL void la_q_f16(const unsigned short* Q, int ldq, const float* part, int L, int S, int H, int D, int NS, int QPB, float eps, unsigned short* out) {
    la_q_impl(Q, ldq, part, L, S, H, D, NS, QPB, eps, out);
}
KERNEL void la_small_f32(const float* Q, const float* K, const float* V, int ldq, int ldk, int ldv, int L, int S, int H, int D, float eps, float* out) {
    la_small_impl(Q, K, V, ldq, ldk, ldv, L, S, H, D, eps, out);
}
KERNEL void la_small_f16(const unsigned short* Q, const unsigned short* K, const unsigned short* V, int ldq, int ldk, int ldv, int L, int S, int H, int D,
                         float eps, unsigned short* out) {
    la_small_impl(Q, K, V, ldq, ldk, ldv, L, S, H, D, eps, out);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// LayerNorm of one row per block (biased variance, (x - mean) * rstd * w + b, two passes over the row held in shared memory), then
//   ln_cat: out[r] = [x[r], y[r]] (2C values, dtype of the out pointer)     ln_add: out[r] = x[r] + y[r]  (float)
// msg is float or half bits; x is float.
template <typename TM>
__device__ __forceinline__ void ln_row(const TM* __restrict__ msg, const float* __restrict__ w, const float* __restrict__ bias, int C, float eps, float* row,
                                       float* red) {
    const int r = blockIdx.x, t = threadIdx.x;
    float s = 0.0f;
    for (int j = t; j < C; j += LT) {
        const float v = ld(msg, (u64)r * C + j);
        row[j] = v;
        s += v;
    }
    red[t] = s;
    __syncthreads();
    for (int k = LT / 2; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    const float mean = __fdiv_rn(red[0], (float)C);
    __syncthreads();
    float q = 0.0f;
    for (int j = t; j < C; j += LT) {
        const float d = row[j] - mean;
        q += d * d;
    }
    red[t] = q;
    __syncthreads();
    for (int k = LT / 2; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(red[0], (float)C), eps)));
    for (int j = t; j < C; j += LT) row[j] = (row[j] - mean) * rstd * w[j] + bias[j];
    __syncthreads();
}

template <typename TM, typename TO>
__device__ void ln_cat_impl(const float* x, const TM* msg, const float* w, const float* bias, int C, float eps, TO* out) {
    __shared__ float row[MAXC];
    __shared__ float red[LT];
    ln_row(msg, w, bias, C, eps, row, red);
    const int r = blockIdx.x;
    for (int j = threadIdx.x; j < C; j += LT) {
        st(out, (u64)r * 2 * C + j, x[(u64)r * C + j]);
        st(out, (u64)r * 2 * C + C + j, row[j]);
    }
}

template <typename TM>
__device__ void ln_add_impl(const float* x, const TM* msg, const float* w, const float* bias, int C, float eps, float* out) {
    __shared__ float row[MAXC];
    __shared__ float red[LT];
    ln_row(msg, w, bias, C, eps, row, red);
    const int r = blockIdx.x;
    for (int j = threadIdx.x; j < C; j += LT) out[(u64)r * C + j] = __fadd_rn(x[(u64)r * C + j], row[j]);
}

KERNEL void ln_cat_f32(const float* x, const float* msg, const float* w, const float* bias, int C, float eps, float* out) { ln_cat_impl(x, msg, w, bias, C, eps, out); }
KERNEL void ln_cat_f16(const float* x, const unsigned short* msg, const float* w, const float* bias, int C, float eps, unsigned short* out) {
    ln_cat_impl(x, msg, w, bias, C, eps, out);
}
KERNEL void ln_add_f32(const float* x, const float* msg, const float* w, const float* bias, int C, float eps, float* out) { ln_add_impl(x, msg, w, bias, C, eps, out); }
KERNEL void ln_add_f16(const float* x, const unsigned short* msg, const float* w, const float* bias, int C, float eps, float* out) {
    ln_add_impl(x, msg, w, bias, C, eps, out);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// FineMatching: f0, f1 (M, WW, C) float. sim_r = temp * f0[centre] . f1[r]; heat = softmax_r(sim); expec = (E[x], E[y], std_x + std_y) over the
// normalised grid linspace(-1, 1, W). One block per match, 8 threads per window cell for the dot products, thread 0 for the 25-element rest.
__device__ __forceinline__ float lin(int i, int W) {        // torch.linspace(-1, 1, W)[i] in float
    const float step = __fdiv_rn(2.0f, (float)(W - 1));
    return i < W / 2 ? -1.0f + step * i : 1.0f - step * (W - 1 - i);
}

KERNEL void fine_match_f32(const float* f0, const float* f1, int WW, int W, int C, float temp, float* expec) {
    __shared__ float sC[MAXC];
    __shared__ float part[MAXWW * 8];
    const int m = blockIdx.x, t = threadIdx.x;
    for (int j = t; j < C; j += FT) sC[j] = f0[((u64)m * WW + WW / 2) * C + j];
    __syncthreads();
    const int G = FT / 8, g = t / 8, l = t % 8, cl = C / 8;
    for (int r = g; r < WW; r += G) {
        const float* p = f1 + ((u64)m * WW + r) * C + l * cl;
        float a = 0.0f;
        for (int j = 0; j < cl; ++j) a = fmaf(p[j], sC[l * cl + j], a);
        part[r * 8 + l] = a;
    }
    __syncthreads();
    if (t == 0) {
        float s[MAXWW];
        float mx = V2_NEG_INF;
        for (int r = 0; r < WW; ++r) {
            float a = 0.0f;
            for (int k = 0; k < 8; ++k) a += part[r * 8 + k];
            s[r] = __fmul_rn(a, temp);
            mx = fmaxf(mx, s[r]);
        }
        float sum = 0.0f;
        for (int r = 0; r < WW; ++r) {
            s[r] = expf(s[r] - mx);
            sum += s[r];
        }
        float ex = 0.0f, ey = 0.0f, qx = 0.0f, qy = 0.0f;
        for (int r = 0; r < WW; ++r) {
            const float h = __fdiv_rn(s[r], sum), gx = lin(r % W, W), gy = lin(r / W, W);
            ex += gx * h;
            ey += gy * h;
            qx += gx * gx * h;
            qy += gy * gy * h;
        }
        const float vx = qx - ex * ex, vy = qy - ey * ey;
        expec[(u64)m * 3] = ex;
        expec[(u64)m * 3 + 1] = ey;
        expec[(u64)m * 3 + 2] = sqrtf(fmaxf(vx, 1e-10f)) + sqrtf(fmaxf(vy, 1e-10f));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// F.unfold(feat, (W, W), stride, padding W / 2) followed by selecting window ids[m]: out[m, ky * W + kx, c] = feat[c, ly * stride - pad + ky, lx *
// stride - pad + kx] (0 outside), with (ly, lx) = divmod(ids[m], Lw). feat is one image (C, Hf, Wf).
template <typename T>
__device__ void unfold_gather_impl(const T* feat, const int* ids, int C, int Hf, int Wf, int W, int stride, int pad, int Lw, T* out) {
    const int m = blockIdx.x, WW = W * W, l = ids[m], ly = l / Lw, lx = l % Lw;
    for (int idx = threadIdx.x; idx < WW * C; idx += FT) {
        const int ww = idx / C, c = idx % C, y = ly * stride - pad + ww / W, x = lx * stride - pad + ww % W;
        const float v = (y >= 0 && y < Hf && x >= 0 && x < Wf) ? ld(feat, ((u64)c * Hf + y) * Wf + x) : 0.0f;
        st(out, (u64)m * WW * C + idx, v);
    }
}
KERNEL void unfold_gather_f32(const float* feat, const int* ids, int C, int Hf, int Wf, int W, int stride, int pad, int Lw, float* out) {
    unfold_gather_impl(feat, ids, C, Hf, Wf, W, stride, pad, Lw, out);
}
KERNEL void unfold_gather_f16(const unsigned short* feat, const int* ids, int C, int Hf, int Wf, int W, int stride, int pad, int Lw, unsigned short* out) {
    unfold_gather_impl(feat, ids, C, Hf, Wf, W, stride, pad, Lw, out);
}
