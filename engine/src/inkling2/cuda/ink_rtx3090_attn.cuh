// engine/src/inkling2/cuda/ink_rtx3090_attn.cuh - split-K decode attention for int8-K KV caches (K8V4, K8V8) on sm_80+, tuned on an RTX 3090
//
// k_ink_flash_gqa_splitk gives each key to a warp and reduces its three dot products with shuffles, so a warp waits on one 200-byte
// load at a time: at 32K context it reads the K/V cache at ~140 GB/s on an RTX 3090 (15% of the card). Here a block takes 128 keys at
// once, one key per thread: the thread loads its whole K row (8 x 16 bytes), computes the three GQA heads' scores from Q in shared
// memory with dp4a (Q split into two int8 parts) and no shuffles, the block runs the online softmax per tile, and the V tile goes
// through shared memory so that each thread then owns one of the 128 channels. Same partial layout (part_m / part_l / part_o, n_splits)
// and split boundaries as the old kernel, so k_ink_flash_gqa_merge is unchanged; the runner gives one decode row of a global visit
// 128 splits instead of 32. Not bit-identical to the old kernel; ink_rtx3090_attn_test checks the difference (2.7e-4 of the RMS).
// Measured alone on an RTX 3090, one global visit at 120K keys (K8V4): 0.93 ms old, 0.43 ms new.
//
// Runs for mode 0 (one slot, plain decode or a linear verify window), K8V4 or K8V8 KV resident in VRAM. Everything else keeps the old
// kernels. STRATA_INK_3090_ATTN=0 turns it off; =1 turns it on for any sm_80+ card (default: on for sm_86).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_attn.cuh"

#include <cstdlib>

namespace strata::ink::rtx3090 {

constexpr int kAttnTile = 128;   // keys per tile = threads per block (256 was measured slower: fewer blocks per SM)

inline bool attn_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_INK_3090_ATTN");
        if (e && *e) return e[0] != '0';
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major == 8 && minor == 6;
    }();
    return on;
}

// the KV layouts this kernel reads: int8 K with one scale per (position, head), V as int8 or packed 4-bit, all in VRAM
inline bool attn_fits(const InkKvVisitDesc& kv) { return (kv.kv_fmt == 2 || kv.kv_fmt == 3) && kv.host_cap == 0; }

template <bool V4>
__global__ void __launch_bounds__(kAttnTile) k_ink_attn_decode_k8(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    constexpr int D = kInkHeadDim;
    constexpr int VB = V4 ? D / 2 : D;    // bytes of one V row
    const int kh = blockIdx.x, sp = blockIdx.y, m = blockIdx.z;
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = q_pos[m];
    const int h0 = 3 * kh;
    constexpr float kScale = 0.08838834764831845f;

    __shared__ __align__(16) float s_q[3][D];
    __shared__ __align__(16) uint8_t s_v[kAttnTile][VB];
    __shared__ float s_p[3][kAttnTile];
    constexpr int NW = kAttnTile / 32, NG = kAttnTile / D;   // warps, channel groups
    __shared__ float s_red[3][NW];
    __shared__ float s_o[NG > 1 ? NG - 1 : 1][3][D];
    // Q as two int8 parts per head, q ~ s * (hi + lo / 254): the K dot products then run on dp4a (I2F is quarter rate on sm_86) and Q keeps
    // about 15 bits (|error| <= s / 508 per channel, s = max|q| / 127), finer than the FP16 Q of the prefill kernels
    __shared__ __align__(16) int8_t s_qh[3][D], s_ql[3][D];
    __shared__ float s_qs[3];
    for (int i = tid; i < 3 * D; i += kAttnTile) s_q[i / D][i % D] = q[((size_t)m * kInkHeads + h0 + i / D) * D + i % D];
    __syncthreads();
    if (warp < 3) {
        const float4 v = *reinterpret_cast<const float4*>(&s_q[warp][4 * lane]);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if (lane == 0) s_qs[warp] = a > 0.0f ? a / 127.0f : 1.0f;
    }
    __syncthreads();
    for (int i = tid; i < 3 * D; i += kAttnTile) {
        const int r = i / D, c = i % D;
        const float x = s_q[r][c] / s_qs[r];
        const float hi = fminf(fmaxf(rintf(x), -127.0f), 127.0f);
        s_qh[r][c] = (int8_t)hi;
        s_ql[r][c] = (int8_t)fminf(fmaxf(rintf((x - hi) * 254.0f), -127.0f), 127.0f);
    }

    // the same split of the keys as k_ink_flash_gqa_splitk
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end = qp + 1;
    const int k_len = max(0, k_end - k_start);
    const int per_sp = (k_len + n_splits - 1) / n_splits;
    const int s_beg = k_start + sp * per_sp;
    const int s_end = min(k_end, s_beg + per_sp);
    const float* rt[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) rt[r] = rel_table + ((size_t)m * kInkHeads + h0 + r) * (kInkRelExtent + 1);

    // running softmax state: m is the same in every thread, l and the channel accumulator are this thread's share
    float mr[3], lr[3] = {0.0f, 0.0f, 0.0f}, acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        mr[r] = (sp == 0) ? sinks[(size_t)m * kInkHeads + h0 + r] : -1e30f;
        if (sp == 0 && tid == 0) lr[r] = 1.0f;   // the sink counts once, in split 0
    }
    __syncthreads();

    const size_t slot_base = (size_t)slot0 * kv.cap_pos;
    // the K / V rows of the next tile are loaded while the current one is computed (two tiles of loads in flight per thread)
    uint4 kw[8], vw[VB / 16];
    float skn = 0.0f, svn = 0.0f;
    auto load_tile = [&](int kt) {
        const int kp = kt + tid;
        if (kp < s_end && (kv.is_swa || kp < kv.cap_pos)) {
            const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
            const size_t hb = (slot_base + p_idx) * kInkKVHeads + kh;
            const uint4* kr = reinterpret_cast<const uint4*>(kv.k_f8 + hb * D);
            const uint4* vr = reinterpret_cast<const uint4*>(kv.v_f8 + hb * VB);
#pragma unroll
            for (int i = 0; i < 8; ++i) kw[i] = __ldg(kr + i);
#pragma unroll
            for (int i = 0; i < VB / 16; ++i) vw[i] = __ldg(vr + i);
            skn = __ldg(kv.k_sc + hb);
            svn = __ldg(kv.v_sc + hb);
        }
    };
    if (s_beg < s_end) load_tile(s_beg);
    for (int kt = s_beg; kt < s_end; kt += kAttnTile) {
        const int kp = kt + tid;
        const bool valid = kp < s_end && (kv.is_swa || kp < kv.cap_pos);
        uint4 kc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kc[i] = kw[i];
        const float sk = skn, sv = valid ? svn : 0.0f;
        if (valid) {   // V goes to shared memory now, so its registers are free for the next tile
            uint4* dst = reinterpret_cast<uint4*>(&s_v[tid][0]);
#pragma unroll
            for (int i = 0; i < VB / 16; ++i) dst[i] = vw[i];
        }
        if (kt + kAttnTile < s_end) load_tile(kt + kAttnTile);
        float sc[3] = {-1e30f, -1e30f, -1e30f};
        if (valid) {
            int h[3] = {0, 0, 0}, l[3] = {0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int w[4] = {(int)kc[i].x, (int)kc[i].y, (int)kc[i].z, (int)kc[i].w};
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int4 qh = *reinterpret_cast<const int4*>(&s_qh[r][16 * i]);
                    const int4 ql = *reinterpret_cast<const int4*>(&s_ql[r][16 * i]);
                    h[r] = __dp4a(w[0], qh.x, h[r]); h[r] = __dp4a(w[1], qh.y, h[r]); h[r] = __dp4a(w[2], qh.z, h[r]); h[r] = __dp4a(w[3], qh.w, h[r]);
                    l[r] = __dp4a(w[0], ql.x, l[r]); l[r] = __dp4a(w[1], ql.y, l[r]); l[r] = __dp4a(w[2], ql.z, l[r]); l[r] = __dp4a(w[3], ql.w, l[r]);
                }
            }
            const float d0 = s_qs[0] * ((float)h[0] + (float)l[0] * (1.0f / 254.0f));
            const float d1 = s_qs[1] * ((float)h[1] + (float)l[1] * (1.0f / 254.0f));
            const float d2 = s_qs[2] * ((float)h[2] + (float)l[2] * (1.0f / 254.0f));
            const int dist = min(max(qp - kp, 0), kInkRelExtent);
            sc[0] = d0 * sk * kScale + rt[0][dist];
            sc[1] = d1 * sk * kScale + rt[1][dist];
            sc[2] = d2 * sk * kScale + rt[2][dist];
        }
        // tile maximum per head
        float tm[3];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            float v = sc[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) s_red[r][warp] = v;
        }
        __syncthreads();
        float alpha[3];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            tm[r] = s_red[r][0];
#pragma unroll
            for (int w = 1; w < NW; ++w) tm[r] = fmaxf(tm[r], s_red[r][w]);
            const float mn = fmaxf(mr[r], tm[r]);
            alpha[r] = __expf(mr[r] - mn);
            const float p = valid ? __expf(sc[r] - mn) : 0.0f;
            lr[r] = lr[r] * alpha[r] + p;
            s_p[r][tid] = p * sv;   // the V scale folded into the weight
            mr[r] = mn;
        }
        __syncthreads();
        // P x V: thread tid owns channel ch for the keys of its group (group g: keys g*128 ..)
        const int ch = tid % D, grp = tid / D;
        const int j0 = grp * D, j1 = min(j0 + D, s_end - kt);
        float a0 = acc[0] * alpha[0], a1 = acc[1] * alpha[1], a2 = acc[2] * alpha[2];
        for (int j = j0; j < j1; ++j) {
            float v;
            // 2^23 + n as a float bit pattern, minus the offset: exact, and no I2F
            if constexpr (V4) v = __int_as_float(0x4B000000 | ((s_v[j][ch >> 1] >> (4 * (ch & 1))) & 0xF)) - 8388616.0f;
            else              v = __int_as_float(0x4B000000 | (s_v[j][ch] ^ 0x80)) - 8388736.0f;
            a0 = fmaf(s_p[0][j], v, a0);
            a1 = fmaf(s_p[1][j], v, a1);
            a2 = fmaf(s_p[2][j], v, a2);
        }
        acc[0] = a0; acc[1] = a1; acc[2] = a2;
        __syncthreads();
    }
    // block sum of l, then write this split's partials
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        float v = lr[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[r][warp] = v;
    }
    const int ch = tid % D, grp = tid / D;
    if (grp > 0)
#pragma unroll
        for (int r = 0; r < 3; ++r) s_o[grp - 1][r][ch] = acc[r];
    __syncthreads();
    if (grp == 0) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const size_t idx = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (tid == 0) {
                float l = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) l += s_red[r][w];
                part_m[idx] = mr[r];
                part_l[idx] = l;
            }
            float o = acc[r];
#pragma unroll
            for (int g = 1; g < NG; ++g) o += s_o[g - 1][r][ch];
            part_o[idx * D + ch] = o;
        }
    }
}

// merge of up to 128 splits (k_ink_flash_gqa_merge walks the splits one by one twice: 6.7 us a call at 128 splits). Thread s weighs split s, then
// thread d adds the 128 partial outputs of channel d with independent loads. Grid (24 heads, M), 128 threads.
__global__ void __launch_bounds__(128) k_ink_attn_merge128(const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
                                                           const float* __restrict__ gate_attn, float* __restrict__ out, int M, int n_splits) {
    constexpr int D = kInkHeadDim;
    const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (h >= kInkHeads || m >= M) return;
    __shared__ float s_w[128];
    __shared__ float s_r[4];
    const size_t base = ((size_t)m * kInkHeads + h) * n_splits;
    const bool live = tid < n_splits && part_l[base + tid] > 0.0f;
    const float ms = live ? part_m[base + tid] : -1e30f;
    float v = ms;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) s_r[warp] = v;
    __syncthreads();
    const float mg = fmaxf(fmaxf(s_r[0], s_r[1]), fmaxf(s_r[2], s_r[3]));
    const float w = live ? __expf(ms - mg) : 0.0f;
    float lw = live ? part_l[base + tid] * w : 0.0f;
    s_w[tid] = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xffffffffu, lw, o);
    __syncthreads();
    if (lane == 0) s_r[warp] = lw;
    __syncthreads();
    const float lt = (s_r[0] + s_r[1]) + (s_r[2] + s_r[3]);
    float acc = 0.0f;
#pragma unroll 8
    for (int sp = 0; sp < n_splits; ++sp) acc = fmaf(part_o[(base + sp) * D + tid], s_w[sp], acc);
    float val = acc / lt;
    const size_t ob = ((size_t)m * kInkHeads + h) * D + tid;
    if (gate_attn) val *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = val;
}

inline void launch_attn_decode(cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv,
                               int slot0, const int32_t* q_pos, float* pm, float* pl, float* po, int M, int n_splits) {
    const dim3 grid(kInkKVHeads, n_splits, M);
    if (kv.kv_fmt == 3) k_ink_attn_decode_k8<true><<<grid, kAttnTile, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, pm, pl, po, M, n_splits);
    else                k_ink_attn_decode_k8<false><<<grid, kAttnTile, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, pm, pl, po, M, n_splits);
}

}  // namespace strata::ink::rtx3090
