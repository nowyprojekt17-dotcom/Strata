// engine/src/inkling2/cuda/ink_rtx3090_attn_test.cu - rtx3090::k_ink_attn_decode_k8 against k_ink_flash_gqa_splitk (+ the same merge), and their timing.
//
// Build: nvcc -O3 -std=c++20 --expt-relaxed-constexpr -arch=sm_86 -I engine/src/inkling2/cuda -I engine/include ink_rtx3090_attn_test.cu -o ink_rtx3090_attn_test
// Exit code 0: every merged output agrees within 2e-3 of the RMS (the new kernel splits Q into two int8 parts and sums in another order).
#include "ink_attn.cuh"
#include "ink_cuda.cuh"
#include "ink_rtx3090_attn.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::ink;

static __device__ __forceinline__ uint32_t mix32(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((x ^ (x >> 31)) >> 16);
}
static __device__ __forceinline__ float rnd(uint64_t i, uint64_t seed) { return ((mix32(i * 2654435761ull + seed) & 0xFFFFFF) * (1.0f / 16777216.0f)) - 0.5f; }
__global__ void k_fill_u8(uint8_t* p, size_t n, uint64_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint8_t)(mix32(i + seed * 77) & 0xFF);
}
__global__ void k_fill_f32(float* p, size_t n, uint64_t seed, float amp, float off) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = rnd(i, seed) * amp + off;
}

struct Bufs {
    InkKvVisitDesc kv{};
    float *q = nullptr, *rel = nullptr, *sinks = nullptr, *gate = nullptr;
    int32_t* pos = nullptr;
    float *pm[2] = {}, *pl[2] = {}, *po[2] = {}, *out[2] = {};
};

static void run_old(Bufs& b, int M, int n_sp) {
    k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, n_sp, M), 128>>>(b.q, b.rel, b.sinks, b.kv, nullptr, 0, b.pos, nullptr, nullptr, nullptr, nullptr, 0,
                                                               b.pm[0], b.pl[0], b.po[0], M, n_sp);
}
static void run_new(Bufs& b, int M, int n_sp) { rtx3090::launch_attn_decode(0, b.q, b.rel, b.sinks, b.kv, 0, b.pos, b.pm[1], b.pl[1], b.po[1], M, n_sp); }

static double g_worst = 0, tol = 2e-3;
static int run_case(Bufs& b, int M, int qp0, int n_sp, uint64_t seed) {
    std::vector<int32_t> pos(M);
    for (int i = 0; i < M; ++i) pos[i] = qp0 + i;
    cudaMemcpy(b.pos, pos.data(), M * 4, cudaMemcpyHostToDevice);
    k_fill_f32<<<256, 256>>>(b.q, (size_t)M * kInkHeads * kInkHeadDim, seed * 3 + 1, 3.0f, 0.0f);
    k_fill_f32<<<256, 256>>>(b.rel, (size_t)M * kInkHeads * (kInkRelExtent + 1), seed * 3 + 2, 2.0f, 0.0f);
    k_fill_f32<<<4, 256>>>(b.sinks, (size_t)M * kInkHeads, seed * 3 + 3, 4.0f, 0.0f);
    k_fill_f32<<<16, 256>>>(b.gate, (size_t)M * kInkHeads * kInkHeadDim, seed * 7, 2.0f, 0.0f);
    run_old(b, M, n_sp);
    run_new(b, M, n_sp);
    k_ink_flash_gqa_merge<<<dim3(kInkHeads, M), 128>>>(b.pm[0], b.pl[0], b.po[0], b.gate, b.out[0], M, n_sp);
    rtx3090::k_ink_attn_merge128<<<dim3(kInkHeads, M), 128>>>(b.pm[1], b.pl[1], b.po[1], b.gate, b.out[1], M, n_sp);   // the merge the runner pairs with the new kernel
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::printf("CUDA error %s\n", cudaGetErrorString(e)); return 1000; }
    const size_t n = (size_t)M * kInkHeads * kInkHeadDim;
    std::vector<float> a(n), c(n);
    cudaMemcpy(a.data(), b.out[0], n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.data(), b.out[1], n * 4, cudaMemcpyDeviceToHost);
    double ss = 0, worst = 0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        ss += (double)a[i] * a[i];
        worst = std::max(worst, std::fabs((double)a[i] - c[i]));
        finite = finite && std::isfinite(c[i]);
    }
    const double rel = worst / (std::sqrt(ss / n) + 1e-30);
    g_worst = std::max(g_worst, rel);
    const bool ok = finite && rel < tol;
    if (!ok) std::printf("  [fmt=%d swa=%d M=%d qp=%d n_sp=%d] max |new - old| %.3g = %.3g of the RMS%s -> FAIL\n", b.kv.kv_fmt, b.kv.is_swa, M, qp0, n_sp, worst, rel,
                         finite ? "" : " (non-finite)");
    return ok ? 0 : 1;
}

static float time_one(Bufs& b, bool fresh, int M, int n_sp, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int w = 0; w < 3; ++w) fresh ? run_new(b, M, n_sp) : run_old(b, M, n_sp);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fresh ? run_new(b, M, n_sp) : run_old(b, M, n_sp);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const int cap = 131072, MAXM = 4, N_SP = 32;
    std::printf("GPU %s sm_%d%d, KV cap %d positions\n", prop.name, prop.major, prop.minor, cap);
    Bufs b;
    const size_t kv_elems = (size_t)cap * kInkKVHeads * kInkHeadDim;
    uint8_t *k8, *v8; float *ksc, *vsc;
    cudaMalloc(&k8, kv_elems); cudaMalloc(&v8, kv_elems);
    cudaMalloc(&ksc, (size_t)cap * kInkKVHeads * 4); cudaMalloc(&vsc, (size_t)cap * kInkKVHeads * 4);
    k_fill_u8<<<1024, 256>>>(k8, kv_elems, 13);
    k_fill_u8<<<1024, 256>>>(v8, kv_elems, 14);
    k_fill_f32<<<256, 256>>>(ksc, (size_t)cap * kInkKVHeads, 15, 0.02f, 0.03f);
    k_fill_f32<<<256, 256>>>(vsc, (size_t)cap * kInkKVHeads, 16, 0.02f, 0.03f);
    cudaMalloc(&b.q, (size_t)MAXM * kInkHeads * kInkHeadDim * 4);
    cudaMalloc(&b.rel, (size_t)MAXM * kInkHeads * (kInkRelExtent + 1) * 4);
    cudaMalloc(&b.sinks, (size_t)MAXM * kInkHeads * 4);
    cudaMalloc(&b.gate, (size_t)MAXM * kInkHeads * kInkHeadDim * 4);
    cudaMalloc(&b.pos, MAXM * 4);
    const size_t np = (size_t)MAXM * kInkHeads * N_SP;
    for (int i = 0; i < 2; ++i) {
        cudaMalloc(&b.pm[i], np * 4); cudaMalloc(&b.pl[i], np * 4); cudaMalloc(&b.po[i], np * 128 * 4);
        cudaMalloc(&b.out[i], (size_t)MAXM * kInkHeads * kInkHeadDim * 4);
    }
    int bad = 0, n = 0;
    for (int fmt : {3, 2}) {
        for (int swa : {0, 1}) {
            b.kv = InkKvVisitDesc{};
            b.kv.k_f8 = k8; b.kv.v_f8 = v8; b.kv.k_sc = ksc; b.kv.v_sc = vsc;
            b.kv.cap_pos = swa ? 2048 : cap; b.kv.dev_cap = b.kv.cap_pos; b.kv.is_swa = swa != 0; b.kv.kv_fmt = (uint8_t)fmt;
            for (int M : {1, 2, 4})
                for (int qp : {0, 1, 127, 128, 1000, 4097, 33333, 100003, cap - 8}) {
                    for (int n_sp : {8, 16, 32}) { bad += run_case(b, M, qp, n_sp, 1000 + qp % 97 + M); ++n; }
                    if (bad >= 1000) return 2;
                }
        }
    }
    std::printf("RESULT: %d cases, %d outside %.0e of the RMS (worst %.2e) -> %s\n", n, bad, tol, g_worst, bad ? "FAIL" : "ALL AGREE");
    // timing: one global visit, one decode row, K8V4 (the Studio default) and K8V8
    for (int fmt : {3, 2}) {
        b.kv = InkKvVisitDesc{};
        b.kv.k_f8 = k8; b.kv.v_f8 = v8; b.kv.k_sc = ksc; b.kv.v_sc = vsc;
        b.kv.cap_pos = cap; b.kv.dev_cap = cap; b.kv.kv_fmt = (uint8_t)fmt;
        for (int qp : {8192, 32768, 120000}) {
            int32_t p = qp;
            cudaMemcpy(b.pos, &p, 4, cudaMemcpyHostToDevice);
            const float to = time_one(b, false, 1, N_SP, 20);
            const double bytes = (double)(qp + 1) * kInkKVHeads * (kInkHeadDim + (fmt == 3 ? 64 : 128) + 8);
            std::printf("timing fmt=%d one global visit at %6d keys: old %.3f ms (%.0f GB/s)", fmt, qp, to, bytes / to / 1e6);
            for (int nsp : {32, 64, 128}) {   // the buffers hold MAXM * N_SP splits for one row
                const float tn = time_one(b, true, 1, nsp, 20);
                std::printf(" | new n_sp=%d %.3f ms (%.0f GB/s, x%.2f)", nsp, tn, bytes / tn / 1e6, to / tn);
            }
            std::printf("\n");
        }
    }
    return bad ? 1 : 0;
}
