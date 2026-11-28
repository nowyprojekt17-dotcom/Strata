// engine/src/inkling2/cuda/ink_rtx3090_dense.cuh - one-token (decode) kernel for the Q8_0 dense trunk matrices (FMT_Q8_0F), tuned on an RTX 3090
//
// k_ink_gemm_q8f<1> gives 16 rows to a warp and 2 warps to a CTA, so a 1,024-row matrix runs on 32 CTAs (32 of the 3090's 82 SMs) and streams its
// weights at ~200 GB/s; the 3,072-row ones reach ~480 GB/s. Here a CTA owns one 16-row tile and its 8 warps split the K blocks, then add their
// partial sums in shared memory: 64 CTAs x 8 warps for 1,024 rows. Same weight / activation layout and the same int32 block dots as
// k_ink_gemm_q8f; only the float order of the block sums differs (8 partial sums instead of one running sum), so a decode step no longer gives
// the same bits as the same token inside a prefill chunk. STRATA_INK_3090_DENSE=0 keeps k_ink_gemm_q8f<1>.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_kernels.cuh"

#include <cstdlib>

namespace strata::ink::rtx3090 {

inline bool dense_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INK_3090_DENSE"); return !(e && e[0] == '0'); }();
    return on;
}

// the attention projections grouped by input and format (ink_runner.cuh linear_grouped); STRATA_INK_3090_GROUP=0 keeps the old lists
inline bool group_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INK_3090_GROUP"); return !(e && e[0] == '0'); }();
    return on;
}

constexpr int kQ8fM1Warps = 8;
constexpr int kQ8fM1MaxK = 32 * kQ8fM1Warps * 12;   // 12 blocks per warp at most (MAXPER below)

__global__ void __launch_bounds__(32 * kQ8fM1Warps) k_ink_gemm_q8f_m1(InkMultiProj mp, const int8_t* __restrict__ xq, const float* __restrict__ xs, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KS = kQ8fM1Warps;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    __shared__ float s_part[KS][16];
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    if (!ink_resolve_multi_proj(mp, blockIdx.x * 16, Wp, Yp, Np, lrow)) return;   // uniform per CTA
    const int nKB = K >> 5;
    const int rt = lrow >> 4;
    const uint4* wq = reinterpret_cast<const uint4*>(Wp) + (size_t)rt * nKB * 32 + lane;
    const __half* ws = reinterpret_cast<const __half*>(Wp + (size_t)Np * K) + (size_t)rt * nKB * 16;
    const int per = (nKB + KS - 1) / KS;   // 9 for K = 2304, 12 for K = 3072
    const int kb0 = warp * per, n = min(nKB, kb0 + per) - kb0;
    // every load of the warp is issued before the first mma (a loop that loads and uses one block at a time waits for each in turn)
    constexpr int MAXPER = 12;
    uint4 a[MAXPER];
    uint2 bx[MAXPER];
    __half s0[MAXPER], s1[MAXPER];
    float sx[MAXPER];
#pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        if (i < n) {
            const int kb = kb0 + i;
            a[i] = __ldg(wq + (size_t)kb * 32);
            s0[i] = ws[kb * 16 + g];
            s1[i] = ws[kb * 16 + g + 8];
            bx[i] = (g == 0) ? *reinterpret_cast<const uint2*>(xq + ((size_t)kb * 32 + lane) * 8) : make_uint2(0u, 0u);   // B rows = tokens: only token 0 is real
            sx[i] = xs[(size_t)kb * 8];
        }
    }
    float a0 = 0.0f, a2 = 0.0f;   // rows g and g + 8 for token 0 (c[0] and c[2] of the lanes with t == 0)
#pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        if (i < n) {
            int32_t c[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(c, a[i].x, a[i].y, a[i].z, a[i].w, bx[i].x, bx[i].y);
            a0 = fmaf((float)c[0], __half2float(s0[i]) * sx[i], a0);
            a2 = fmaf((float)c[2], __half2float(s1[i]) * sx[i], a2);
        }
    }
    if (t == 0) { s_part[warp][g] = a0; s_part[warp][g + 8] = a2; }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        float v = s_part[0][lane];
#pragma unroll
        for (int w = 1; w < KS; ++w) v += s_part[w][lane];
        Yp[lrow + lane] = v;
    }
#else
    (void)mp; (void)xq; (void)xs; (void)K;
#endif
}

// One-token depth mix (k_ink_attn_res_mix for M = 1): k_ink_attn_res_mix runs one CTA of 256 threads that reads the S states twice and reduces in
// several rounds (9.4 us a call on an RTX 3090). Here 576 threads hold one float4 of every state in registers (D = 2304), all loads first, one
// reduction round for every norm and dot, the softmax by NQ threads, then the weighted sum from the registers and one more round for the output norms.
constexpr int kResMixThreads = kInkHidden / 4;   // 576

template <int NQ>
__global__ void __launch_bounds__(kResMixThreads) k_ink_attn_res_mix_m1(DepthStatePtrs states, const float* __restrict__ queries, float* __restrict__ out,
                                                                         const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2) {
    constexpr int D = kInkHidden, NWP = kResMixThreads / 32;   // 18 warps
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = states.count;
    __shared__ float s_red[NWP][8][1 + NQ];
    __shared__ float s_tot[8][1 + NQ];
    __shared__ float s_prob[NQ][8];
    __shared__ float s_red2[NWP][NQ];
    __shared__ float s_inv2[NQ];
    float4 xs[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) xs[s] = (s < S) ? reinterpret_cast<const float4*>(states.p[s])[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qv[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) qv[q] = reinterpret_cast<const float4*>(queries + (size_t)q * D)[tid];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < S) {
            const float4 v = xs[s];
            float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            ss = warp_sum(ss);
            if (lane == 0) s_red[warp][s][0] = ss;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float dq = v.x * qv[q].x + v.y * qv[q].y + v.z * qv[q].z + v.w * qv[q].w;
                dq = warp_sum(dq);
                if (lane == 0) s_red[warp][s][1 + q] = dq;
            }
        }
    }
    __syncthreads();
    if (tid < S * (1 + NQ)) {
        const int s = tid / (1 + NQ), c = tid % (1 + NQ);
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NWP; ++w) v += s_red[w][s][c];
        s_tot[s][c] = v;
    }
    __syncthreads();
    if (tid < NQ) {
        const int q = tid;
        const float inv_sqrt_d = rsqrtf((float)D);
        float sc[8], inv[8], mx = -1e30f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < S) {
                inv[s] = rsqrtf(s_tot[s][0] / (float)D + kInkRmsEps);
                sc[s] = s_tot[s][1 + q] * inv[s] * inv_sqrt_d;
                mx = fmaxf(mx, sc[s]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
        const float inv_s = 1.0f / sum;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) s_prob[q][s] = sc[s] * inv_s * inv[s];
    }
    __syncthreads();
    float4 o[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < S) {
                const float w = s_prob[q][s];
                ax = fmaf(w, xs[s].x, ax); ay = fmaf(w, xs[s].y, ay); az = fmaf(w, xs[s].z, az); aw = fmaf(w, xs[s].w, aw);
            }
        }
        o[q] = make_float4(ax, ay, az, aw);
        float ss = ax * ax + ay * ay + az * az + aw * aw;
        ss = warp_sum(ss);
        if (lane == 0) s_red2[warp][q] = ss;
    }
    const bool any_nw = nw0 || nw1 || nw2;
    if (any_nw) {
        __syncthreads();
        if (tid < NQ) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWP; ++w) v += s_red2[w][tid];
            s_inv2[tid] = rsqrtf(v / (float)D + kInkRmsEps);
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
        float4 v = o[q];
        if (nw) {
            const float inv = s_inv2[q];
            const float4 wv = reinterpret_cast<const float4*>(nw)[tid];
            v = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
        reinterpret_cast<float4*>(out + (size_t)q * D)[tid] = v;
    }
}

// true when it ran (one token, D = 2304, at most 8 states, 1 or 3 queries)
inline bool launch_attn_res_mix_m1(cudaStream_t st, const DepthStatePtrs& stp, const float* queries, float* out, int n_q, int M, int D,
                                   const float* nw0 = nullptr, const float* nw1 = nullptr, const float* nw2 = nullptr) {
    if (M != 1 || D != kInkHidden || stp.count > 8 || !dense_on()) return false;
    if (n_q == 1)      k_ink_attn_res_mix_m1<1><<<1, kResMixThreads, 0, st>>>(stp, queries, out, nw0, nw1, nw2);
    else if (n_q == 3) k_ink_attn_res_mix_m1<3><<<1, kResMixThreads, 0, st>>>(stp, queries, out, nw0, nw1, nw2);
    else return false;
    return true;
}

}  // namespace strata::ink::rtx3090
