// engine/src/inkling2/cuda/ink_rtx3090_moe_dec.cuh - one-token (decode) kernels for the routed GGUF experts of a Q4_K_M file, tuned on an RTX 3090
//
// k_ink_moe_gu_gguf_dp4a<1> / k_ink_moe_dn_gguf_dp4a<1> give a row to a warp and every lane 8 values of a block per step (two 4-byte loads, a
// shuffle reduction per block). Measured in the engine at short context they stream the expert weights at ~330 GB/s (gate/up, Q4_K) and ~250 GB/s
// (down, Q5_0 / Q8_0) on a 936 GB/s card. Here:
//   gate/up (Q4_K): a warp owns two outputs (4 rows = 36 super-blocks); a lane takes 16 bytes of a super-block's nibbles per task (32 values of two
//     sub-blocks), 9 tasks per lane with no idle lane and one reduction per row at the end;
//   down (Q5_0, Q8_0): a warp owns 8 rows (288 blocks of 32 values), one block per lane per task, 9 tasks per lane.
// The activation (one token's Q8_1 blocks) is staged once per block in shared memory. Same Q8_1 activations and dp4a products as the old kernels,
// so the result differs only by the float summation order. STRATA_INK_3090_MOE_DEC=0 keeps the old kernels.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include <cstdlib>

// included by ink_moe_cuda.cuh inside namespace strata::ink, after the expert kernels whose types it uses
namespace rtx3090 {

inline bool moe_dec_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INK_3090_MOE_DEC"); return !(e && e[0] == '0'); }();
    return on;
}

__device__ __forceinline__ uint4 ld128_any(const uint8_t* p, bool aligned) {
    if (aligned) return __ldg(reinterpret_cast<const uint4*>(p));
    return make_uint4(ld32_u(p), ld32_u(p + 4), ld32_u(p + 8), ld32_u(p + 12));
}

// Q5_0: 4 high bits (bit i -> byte i, bit 4) as a byte mask
__device__ __forceinline__ uint32_t q50_spread(uint32_t x) { return ((x & 1u) << 4) | ((x & 2u) << 11) | ((x & 4u) << 18) | ((x & 8u) << 25); }

// one token: h[slot, f] = situ(gate_f . x, up_f . x) for the Q4_K gate/up rows of the active experts
__global__ void __launch_bounds__(128) k_ink_moe_gu_q4k_dec(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ xq_g32,   // [tokens, 72]
    float* __restrict__ h_out) {               // [pairs, 1152]
    constexpr int NBX = kInkHidden / 32;      // 72 activation blocks
    constexpr int NSB = kInkHidden / 256;     // 9 super-blocks per row
    constexpr int RB = NSB * 144;             // 1296 bytes per row
    __shared__ __align__(16) InkQ8_1_G32 s_x[NBX];
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.gu_code != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (hdr->gu_type != 12u) return;
    const uint8_t* base = body + sizeof(InkGgufExpertHeader);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int f0 = (blockIdx.x * 4 + warp) * 2;          // this warp's two outputs: f0, f0 + 1
    const int beg = tb.off[e], cnt = tb.cnt[e];
    // rows q: 0 gate f0, 1 up f0, 2 gate f0+1, 3 up f0+1 (an address, not a pointer table: a table indexed by a lane value lives in local memory)
    const bool aligned = ((reinterpret_cast<uintptr_t>(base) | (uintptr_t)RB) & 15u) == 0;
    const int l8 = lane & 7, j = l8 >> 1, half = l8 & 1;  // the lane's 16 bytes: 64-value chunk j, bytes 16 * half ..
    for (int k = 0; k < cnt; ++k) {
        const int tok = tb.tok_idx[beg + k];
        __syncthreads();
        for (int i = threadIdx.x; i < NBX * 5; i += 128)   // 40-byte blocks as 8-byte words
            reinterpret_cast<uint2*>(s_x)[i] = reinterpret_cast<const uint2*>(xq_g32 + (size_t)tok * NBX)[i];
        __syncthreads();
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int S = it * 4 + (lane >> 3);           // 0..35: row S / 9, super-block S % 9
            const int q = S / NSB, sb = S - q * NSB;
            const uint8_t* blk = base + ((size_t)((q & 1) * kInkInter + f0 + (q >> 1)) * RB + (size_t)sb * 144);
            const uint4 nb = ld128_any(blk + 16 + 32 * j + 16 * half, aligned);
            const uint4 hd = ld128_any(blk, aligned);      // d, dmin and the 12 scale bytes in one load
            const float d = __half2float(__ushort_as_half((unsigned short)(hd.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)(hd.x >> 16)));
            const uint32_t sw[3] = {hd.y, hd.z, hd.w};     // scale bytes 0..11
            auto scb = [&](int i) -> uint32_t { return (sw[i >> 2] >> (8 * (i & 3))) & 0xFFu; };
            const int s0 = 2 * j, s1 = 2 * j + 1;          // the two sub-blocks: low and high nibbles
            float d0, m0, d1, m1;
            if (j < 2) {
                d0 = (float)(scb(s0) & 63); m0 = (float)(scb(s0 + 4) & 63);
                d1 = (float)(scb(s1) & 63); m1 = (float)(scb(s1 + 4) & 63);
            } else {
                d0 = (float)((scb(s0 + 4) & 0xF) | ((scb(s0 - 4) >> 6) << 4)); m0 = (float)((scb(s0 + 4) >> 4) | ((scb(s0) >> 6) << 4));
                d1 = (float)((scb(s1 + 4) & 0xF) | ((scb(s1 - 4) >> 6) << 4)); m1 = (float)((scb(s1 + 4) >> 4) | ((scb(s1) >> 6) << 4));
            }
            const InkQ8_1_G32& x0 = s_x[sb * 8 + s0];
            const InkQ8_1_G32& x1 = s_x[sb * 8 + s1];
            // the 40-byte Q8_1 blocks are 8-aligned only: 8-byte loads
            const uint2 a0 = *reinterpret_cast<const uint2*>(x0.qs + 16 * half), a1 = *reinterpret_cast<const uint2*>(x0.qs + 16 * half + 8);
            const uint2 b0 = *reinterpret_cast<const uint2*>(x1.qs + 16 * half), b1 = *reinterpret_cast<const uint2*>(x1.qs + 16 * half + 8);
            const uint32_t w[4] = {nb.x, nb.y, nb.z, nb.w};
            int il = 0, ih = 0;
            il = dp4a_i8(w[0] & 0x0F0F0F0Fu, a0.x, il); il = dp4a_i8(w[1] & 0x0F0F0F0Fu, a0.y, il);
            il = dp4a_i8(w[2] & 0x0F0F0F0Fu, a1.x, il); il = dp4a_i8(w[3] & 0x0F0F0F0Fu, a1.y, il);
            ih = dp4a_i8((w[0] >> 4) & 0x0F0F0F0Fu, b0.x, ih); ih = dp4a_i8((w[1] >> 4) & 0x0F0F0F0Fu, b0.y, ih);
            ih = dp4a_i8((w[2] >> 4) & 0x0F0F0F0Fu, b1.x, ih); ih = dp4a_i8((w[3] >> 4) & 0x0F0F0F0Fu, b1.y, ih);
            float v = d * (d0 * x0.d * (float)il + d1 * x1.d * (float)ih);
            if (half == 0) v -= dmin * (m0 * x0.s + m1 * x1.s);   // the -dmin * m term once per sub-block, with its whole sum
            acc[0] += (q == 0) ? v : 0.0f;
            acc[1] += (q == 1) ? v : 0.0f;
            acc[2] += (q == 2) ? v : 0.0f;
            acc[3] += (q == 3) ? v : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
        if (lane == 0) {
            float* h = h_out + (size_t)(beg + k) * kInkInter;
            h[f0] = situ_f32(acc[0] * hdr->gate_scale, acc[1] * hdr->up_scale);
            h[f0 + 1] = situ_f32(acc[2] * hdr->gate_scale, acc[3] * hdr->up_scale);
        }
    }
}

// one token: y[pair, r] = (down_r . h) * dn_scale * topk_w for the Q5_0 (DT = 6) or Q8_0 (DT = 8) down rows of the active experts
template <int DT>
__global__ void __launch_bounds__(128) k_ink_moe_dn_q5q8_dec(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ hq_g32,   // [pairs, 36]
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {              // [pairs, 2304]
    constexpr int NBH = kInkInter / 32;       // 36 blocks per row
    constexpr int BB = DT == 8 ? 34 : 22;
    constexpr int RB = NBH * BB;
    __shared__ __align__(16) InkQ8_1_G32 s_h[NBH];
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.dn_code != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (hdr->dn_type != (uint32_t)DT) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 8;          // this warp's 8 rows
    const uint8_t* rbase = body + ex.dn_off + (size_t)r0 * RB;
    const int beg = tb.off[e], cnt = tb.cnt[e];
    for (int k = 0; k < cnt; ++k) {
        const int row_i = beg + k;
        __syncthreads();
        for (int i = threadIdx.x; i < NBH * 5; i += 128)
            reinterpret_cast<uint2*>(s_h)[i] = reinterpret_cast<const uint2*>(hq_g32 + (size_t)row_i * NBH)[i];
        __syncthreads();
        float acc[8] = {};
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int t = it * 32 + lane;                  // 0..287: row t / 36, block t % 36 (the 8 rows are contiguous)
            const int q = t / NBH, b = t - q * NBH;
            const uint8_t* blk = rbase + (size_t)t * BB;
            // the block as aligned 4-byte words: BB is 2 mod 4, so blk is 4-aligned or 2 off; w[i] = bytes 4i-off .. of blk
            constexpr int NW = (BB + 2 + 3) / 4;
            const uintptr_t ba = reinterpret_cast<uintptr_t>(blk);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(ba & ~(uintptr_t)3);
            const bool off2 = (ba & 3u) != 0;
            uint32_t w[NW];
#pragma unroll
            for (int i = 0; i < NW; ++i) w[i] = __ldg(wp + i);
            // the 4 bytes at byte o of blk (o even, a compile-time value): every index is constant, only the choice depends on off2
            // (the last word may read up to 2 bytes past the block: inside the 4 KiB-aligned expert slot)
            auto wd = [&](int o) -> uint32_t {
                const uint32_t lo = w[o >> 2], hi = w[(o >> 2) + 1], mid = __funnelshift_r(lo, hi, 16);
                return (o & 2) ? (off2 ? hi : mid) : (off2 ? mid : lo);
            };
            const float d = __half2float(__ushort_as_half((unsigned short)(wd(0) & 0xFFFFu)));
            const InkQ8_1_G32& xb = s_h[b];
            const uint2 x0 = *reinterpret_cast<const uint2*>(xb.qs), x1 = *reinterpret_cast<const uint2*>(xb.qs + 8);
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + 16), x3 = *reinterpret_cast<const uint2*>(xb.qs + 24);
            const uint32_t xs[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
            int is = 0;
            if constexpr (DT == 8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) is = dp4a_i8(wd(2 + 4 * i), xs[i], is);
            } else {
                const uint32_t qh = wd(2);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qw = wd(6 + 4 * i);
                    const uint32_t lo = __vsub4((qw & 0x0F0F0F0Fu) | q50_spread((qh >> (4 * i)) & 0xFu), 0x10101010u);
                    const uint32_t hi = __vsub4(((qw >> 4) & 0x0F0F0F0Fu) | q50_spread((qh >> (16 + 4 * i)) & 0xFu), 0x10101010u);
                    is = dp4a_i8(lo, xs[i], is);
                    is = dp4a_i8(hi, xs[4 + i], is);
                }
            }
            const float v = d * xb.d * (float)is;
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] += (q == r) ? v : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = warp_sum(acc[r]);
        if (lane < 8) {
            float v = acc[0];
#pragma unroll
            for (int r = 1; r < 8; ++r) v = (lane == r) ? acc[r] : v;
            const int pair = tb.pairs[row_i];
            y_pair[(size_t)pair * kInkHidden + r0 + lane] = v * hdr->dn_scale * topk_w[pair];
        }
    }
}

inline void launch_moe_gu_dec(cudaStream_t st, int max_act, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb, const InkQ8_1_G32* xq, float* h) {
    k_ink_moe_gu_q4k_dec<<<dim3(kInkInter / 8, max_act), 128, 0, st>>>(s4, ex, tb, xq, h);
}
inline void launch_moe_dn_dec(cudaStream_t st, uint32_t dt, int max_act, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb, const InkQ8_1_G32* hq,
                              const float* tw, float* y) {
    if (dt == 8) k_ink_moe_dn_q5q8_dec<8><<<dim3(kInkHidden / 32, max_act), 128, 0, st>>>(s4, ex, tb, hq, tw, y);
    else         k_ink_moe_dn_q5q8_dec<6><<<dim3(kInkHidden / 32, max_act), 128, 0, st>>>(s4, ex, tb, hq, tw, y);
}

}  // namespace rtx3090
