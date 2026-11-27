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

}  // namespace strata::ink::rtx3090
